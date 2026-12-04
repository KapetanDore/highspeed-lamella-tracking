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
from collections import defaultdict

from common import MODELS, MemoryGuard, analysis_dir, load_jpgs  # before torch

import numpy as np
import sam2.sam2_video_predictor as sam2_video
import torch
from PIL import Image
from sam2.build_sam import build_sam2_video_predictor

MODEL_FILES = {  # name -> (config inside the sam2 package, checkpoint)
    "tiny": ("configs/sam2.1/sam2.1_hiera_t.yaml", MODELS / "sam2.1_hiera_tiny.pt"),
    "small": ("configs/sam2.1/sam2.1_hiera_s.yaml", MODELS / "sam2.1_hiera_small.pt"),
}
OBJECTS = {1: "edge", 2: "face"}
IMG_MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
IMG_STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


class LazyFrames:
    """Sequence of SAM 2 input tensors built on access from a uint8 (T, H, W) stack.

    Same preprocessing as sam2.utils.misc._load_img_as_tensor + normalisation.
    """

    def __init__(self, frames: np.ndarray, image_size: int):
        self.frames, self.image_size = frames, image_size

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        size = (self.image_size, self.image_size)
        img = np.array(Image.fromarray(self.frames[i]).convert("RGB").resize(size)) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1).float()
        return (img - IMG_MEAN) / IMG_STD


def device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def main(session: str, first: int | None = None, last: int | None = None,
         model: str = "tiny", pause: float = 0.3, out: str = "sam2_labels.npz"):
    out_dir = analysis_dir(session)
    prompts = json.loads((out_dir / "prompts.json").read_text())
    frames = load_jpgs(session)
    first = 0 if first is None else first
    last = len(frames) - 1 if last is None else last
    frames = frames[first : last + 1]

    clicks = defaultdict(lambda: defaultdict(list))  # frame -> obj_id -> [(x, y)]
    for obj_id, name in OBJECTS.items():
        for t, x, y in prompts.get(name, []):
            if first <= t <= last:
                clicks[t - first][obj_id].append((x, y))
    if not clicks:
        sys.exit(f"no edge/face clicks in frames {first}-{last}")

    config, checkpoint = MODEL_FILES[model]
    predictor = build_sam2_video_predictor(config, str(checkpoint), device=device())
    h, w = frames.shape[1:]
    # init_state normally preloads every frame; hand it the lazy sequence instead
    sam2_video.load_video_frames = lambda **kwargs: (LazyFrames(frames, predictor.image_size), h, w)

    start = time.time()
    with MemoryGuard(), torch.inference_mode():
        state = predictor.init_state(video_path="", offload_video_to_cpu=True)
        for t, per_obj in sorted(clicks.items()):
            for obj_id in OBJECTS:
                pos = per_obj.get(obj_id, [])
                if not pos:
                    continue
                neg = [p for other, pts in per_obj.items() if other != obj_id for p in pts]
                points = np.array(pos + neg, dtype=np.float32)
                labels = np.array([1] * len(pos) + [0] * len(neg), dtype=np.int32)
                predictor.add_new_points_or_box(
                    state, frame_idx=t, obj_id=obj_id, points=points, labels=labels
                )

        result = np.zeros((len(frames), h, w), dtype=np.uint8)
        for reverse in (False, True):
            for t, obj_ids, logits in predictor.propagate_in_video(state, reverse=reverse):
                logits = logits[:, 0].float().cpu().numpy()  # (n_obj, H, W)
                best = logits.argmax(axis=0)
                frame = np.zeros((h, w), dtype=np.uint8)
                fg = logits.max(axis=0) > 0
                frame[fg] = np.array(obj_ids, dtype=np.uint8)[best[fg]]
                result[t] = frame
                time.sleep(pause)

    np.savez_compressed(out_dir / out, labels=result, first_frame=first,
                        objects=json.dumps(OBJECTS), model=model)
    edge_px = (result == 1).sum(axis=(1, 2))
    print(f"{model}, pause {pause} s: {len(frames)} frames in {time.time() - start:.0f} s -> {out}; "
          f"edge pixels per frame min/median/max = {edge_px.min()}/{int(np.median(edge_px))}/{edge_px.max()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("session")
    parser.add_argument("range", nargs="*", type=int, help="first last frame")
    parser.add_argument("--model", choices=MODEL_FILES, default="tiny")
    parser.add_argument("--pause", type=float, default=0.3, help="seconds of GPU idle per frame")
    parser.add_argument("--out", default="sam2_labels.npz")
    a = parser.parse_args()
    main(a.session, *a.range[:2], model=a.model, pause=a.pause, out=a.out)
