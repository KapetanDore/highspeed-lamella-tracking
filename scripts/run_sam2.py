"""SAM 2.1 video segmentation of front edge (label 1) and face (label 2).

Clicks of one object on a frame are passed as negative clicks to the other object.
Propagates forward and backward from the prompted frames.
Frames are resized to 1024x1024 lazily, one at a time (LazyFrames), instead of
SAM 2's default of preloading the whole session (~5 GB).
`--pause` sleeps after each frame so the GPU has idle gaps for other apps (the Ghostty
terminal renders on the same GPU and lags otherwise).
Output: analysis/<session>/<out> (default sam2_labels.npz) with `labels` (T, H, W) uint8.

Usage: .venv/bin/python scripts/run_sam2.py CCW_snap1 [first last] [--model tiny|small]
       [--pause 0.3] [--out sam2_labels.npz]
"""

import argparse
import json
import sys
import time

from common import (  # before torch
    MODELS,
    MemoryGuard,
    analysis_dir,
    load_frame_range,
    load_prompts,
    torch_device,
)

import numpy as np
import sam2.sam2_video_predictor as sam2_video
import torch
from PIL import Image
from sam2.build_sam import build_sam2_video_predictor

MODEL_FILES = {  # name -> (config inside the sam2 package, checkpoint)
    "tiny": ("configs/sam2.1/sam2.1_hiera_t.yaml", MODELS / "sam2.1_hiera_tiny.pt"),
    "small": ("configs/sam2.1/sam2.1_hiera_s.yaml", MODELS / "sam2.1_hiera_small.pt"),
}
OBJECTS = {1: "edge", 2: "face"}  # SAM 2 object id -> prompt layer name
# ImageNet mean and std per RGB channel, shaped (3, 1, 1) to broadcast over an image.
IMG_MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
IMG_STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


class LazyFrames:
    """Sequence of SAM 2 input tensors, built only when a frame is accessed.

    Takes a uint8 (T, H, W) stack. Same preprocessing as
    sam2.utils.misc._load_img_as_tensor followed by the normalisation.
    """

    def __init__(self, frames: np.ndarray, image_size: int):
        self.frames = frames
        self.image_size = image_size

    def __len__(self):
        """Return the number of frames."""
        return len(self.frames)

    def __getitem__(self, index):
        """Return frame `index` as a normalised float tensor (3, image_size, image_size)."""
        size = (self.image_size, self.image_size)
        image = Image.fromarray(self.frames[index]).convert("RGB").resize(size)
        pixels = np.array(image) / 255.0
        # permute: (H, W, 3) -> (3, H, W), the channel order torch expects
        tensor = torch.from_numpy(pixels).permute(2, 0, 1).float()
        return (tensor - IMG_MEAN) / IMG_STD


def collect_clicks(prompts: dict, first: int, last: int) -> dict:
    """Group the edge and face clicks in frames first..last by frame and object.

    Returns {frame index relative to `first`: {object id: [(x, y), ...]}}.
    """
    clicks = {}
    for obj_id, name in OBJECTS.items():
        for t, x, y in prompts.get(name, []):
            if first <= t <= last:
                frame_clicks = clicks.setdefault(t - first, {})
                frame_clicks.setdefault(obj_id, []).append((x, y))
    return clicks


def click_points_and_labels(frame_clicks: dict, obj_id: int):
    """Return SAM 2 points and labels for one object on one frame.

    Its own clicks are positive (label 1); clicks of the other objects are negative (label 0).
    """
    positive = frame_clicks.get(obj_id, [])
    negative = []
    for other_id, points in frame_clicks.items():
        if other_id != obj_id:
            negative.extend(points)
    points = np.array(positive + negative, dtype=np.float32)
    labels = np.array([1] * len(positive) + [0] * len(negative), dtype=np.int32)
    return points, labels


def logits_to_labels(logits: np.ndarray, obj_ids, height: int, width: int) -> np.ndarray:
    """Turn SAM 2 logits (n_obj, H, W) into one label image (H, W) uint8.

    A pixel gets the id of the object with the highest logit, or 0 when no logit is above 0.
    """
    best_object = logits.argmax(axis=0)  # index into obj_ids per pixel
    foreground = logits.max(axis=0) > 0
    id_array = np.array(obj_ids, dtype=np.uint8)
    labels = np.zeros((height, width), dtype=np.uint8)
    labels[foreground] = id_array[best_object[foreground]]
    return labels


def main(session: str, first: int | None = None, last: int | None = None,
         model: str = "tiny", pause: float = 0.3, out: str = "sam2_labels.npz"):
    """Segment frames first..last of `session` and save the labels to analysis/<session>/<out>."""
    out_dir = analysis_dir(session)
    prompts = load_prompts(session)
    frames, first, last = load_frame_range(session, first, last)

    clicks = collect_clicks(prompts, first, last)
    if not clicks:
        sys.exit(f"no edge/face clicks in frames {first}-{last}")

    config, checkpoint = MODEL_FILES[model]
    predictor = build_sam2_video_predictor(config, str(checkpoint), device=torch_device())
    height, width = frames.shape[1:]

    def load_lazy_frames(**kwargs):
        """Replacement for SAM 2's frame loader: returns (frames, height, width) without preloading."""
        return LazyFrames(frames, predictor.image_size), height, width

    # init_state normally preloads every frame; replace its loader with the lazy one.
    sam2_video.load_video_frames = load_lazy_frames

    start = time.time()
    with MemoryGuard(), torch.inference_mode():  # inference_mode: no gradients, less memory
        state = predictor.init_state(video_path="", offload_video_to_cpu=True)
        for t in sorted(clicks):
            frame_clicks = clicks[t]
            for obj_id in OBJECTS:
                if not frame_clicks.get(obj_id, []):
                    continue
                points, labels = click_points_and_labels(frame_clicks, obj_id)
                predictor.add_new_points_or_box(
                    state, frame_idx=t, obj_id=obj_id, points=points, labels=labels
                )

        result = np.zeros((len(frames), height, width), dtype=np.uint8)
        for reverse in (False, True):
            for t, obj_ids, logits in predictor.propagate_in_video(state, reverse=reverse):
                logits = logits[:, 0].float().cpu().numpy()  # (n_obj, 1, H, W) -> (n_obj, H, W)
                result[t] = logits_to_labels(logits, obj_ids, height, width)
                time.sleep(pause)

    np.savez_compressed(out_dir / out, labels=result, first_frame=first,
                        objects=json.dumps(OBJECTS), model=model)
    edge_pixels = (result == 1).sum(axis=(1, 2))  # edge pixels per frame
    print(f"{model}, pause {pause} s: {len(frames)} frames in {time.time() - start:.0f} s -> {out}; "
          f"edge pixels per frame min/median/max = "
          f"{edge_pixels.min()}/{int(np.median(edge_pixels))}/{edge_pixels.max()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("session")
    parser.add_argument("range", nargs="*", type=int, help="first last frame")
    parser.add_argument("--model", choices=MODEL_FILES, default="tiny")
    parser.add_argument("--pause", type=float, default=0.3, help="seconds of GPU idle per frame")
    parser.add_argument("--out", default="sam2_labels.npz")
    args = parser.parse_args()

    first = None
    last = None
    if len(args.range) > 0:
        first = args.range[0]
    if len(args.range) > 1:
        last = args.range[1]
    main(args.session, first, last, model=args.model, pause=args.pause, out=args.out)
