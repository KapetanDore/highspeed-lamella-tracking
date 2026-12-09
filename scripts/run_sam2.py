"""Video segmentacija SAM 2.1: sprednji rob (oznaka 1) in ploskev (oznaka 2).

Kliki enega objekta na posnetku se drugemu objektu podajo kot negativni kliki.
Širjenje teče naprej in nazaj od posnetkov s kliki.
Posnetki se na 1024x1024 povečajo sproti, enega po enega (LazyFrames), namesto da bi
SAM 2 po privzetem naložil celo sejo vnaprej (~5 GB).
`--pause` po vsakem posnetku počaka, da ima GPU premore za druge aplikacije (terminal
Ghostty riše na istem GPU in sicer zamuja).
Izhod: analysis/<seja>/<out> (privzeto sam2_labels.npz) z `labels` (T, H, W) uint8.

Uporaba: .venv/bin/python scripts/run_sam2.py CCW_snap1 [first last] [--model tiny|small]
       [--pause 0.3] [--out sam2_labels.npz] [--overwrite]
Brez razpona vpraša za aktivni del iz motion.json (find_motion.py). Brez klikov ponudi click_prompts.py.
"""

import argparse
import json
import sys
import time

from common import (  # pred torch
    MODELS,
    MemoryGuard,
    analysis_dir,
    ask_yes_no,
    choose_frame_range,
    confirm_overwrite,
    load_frame_range,
    load_prompts,
    require_checkpoint,
    run_step,
    torch_device,
)

import numpy as np
import sam2.sam2_video_predictor as sam2_video
import torch
from PIL import Image
from sam2.build_sam import build_sam2_video_predictor

WEIGHTS_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/"
MODEL_FILES = {  # ime -> (konfiguracija v paketu sam2, checkpoint)
    "tiny": ("configs/sam2.1/sam2.1_hiera_t.yaml", MODELS / "sam2.1_hiera_tiny.pt"),
    "small": ("configs/sam2.1/sam2.1_hiera_s.yaml", MODELS / "sam2.1_hiera_small.pt"),
}
OBJECTS = {1: "edge", 2: "face"}  # id objekta SAM 2 -> ime plasti s kliki
BACKGROUND_ID = 0  # kliki plasti `bg` (drobir, ozadje) so negativni za vse objekte
# Povprečje in standardni odklon ImageNet po kanalih RGB, oblika (3, 1, 1) za razširitev čez sliko.
IMG_MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
IMG_STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


class LazyFrames:
    """Zaporedje vhodnih tenzorjev za SAM 2, ki nastanejo šele ob dostopu do posnetka.

    Sprejme sklad uint8 (T, H, W). Enaka predobdelava kot
    sam2.utils.misc._load_img_as_tensor, ki ji sledi normalizacija.
    """

    def __init__(self, frames: np.ndarray, image_size: int):
        self.frames = frames
        self.image_size = image_size

    def __len__(self):
        """Vrne število posnetkov."""
        return len(self.frames)

    def __getitem__(self, index):
        """Vrne posnetek `index` kot normaliziran float tenzor (3, image_size, image_size)."""
        size = (self.image_size, self.image_size)
        image = Image.fromarray(self.frames[index]).convert("RGB").resize(size)
        pixels = np.array(image) / 255.0
        # permute: (H, W, 3) -> (3, H, W), vrstni red kanalov, ki ga pričakuje torch
        tensor = torch.from_numpy(pixels).permute(2, 0, 1).float()
        return (tensor - IMG_MEAN) / IMG_STD


def collect_clicks(prompts: dict, first: int, last: int) -> dict:
    """Združi klike edge, face in bg v posnetkih od first do last po posnetku in objektu.

    Vrne {indeks posnetka glede na `first`: {id objekta: [(x, y), ...]}}; bg ima id BACKGROUND_ID.
    """
    layers = dict(OBJECTS)
    layers[BACKGROUND_ID] = "bg"
    clicks = {}
    for obj_id, name in layers.items():
        for t, x, y in prompts.get(name, []):
            if first <= t <= last:
                frame_clicks = clicks.setdefault(t - first, {})
                frame_clicks.setdefault(obj_id, []).append((x, y))
    return clicks


def click_points_and_labels(frame_clicks: dict, obj_id: int):
    """Vrne točke in oznake SAM 2 za en objekt na enem posnetku.

    Njegovi kliki so pozitivni (oznaka 1), kliki ostalih objektov negativni (oznaka 0).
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
    """Pretvori logite SAM 2 (n_obj, H, W) v eno sliko oznak (H, W) uint8.

    Piksel dobi id objekta z največjim logitom ali 0, ko noben logit ni nad 0.
    """
    best_object = logits.argmax(axis=0)  # indeks v obj_ids za vsak piksel
    foreground = logits.max(axis=0) > 0
    id_array = np.array(obj_ids, dtype=np.uint8)
    labels = np.zeros((height, width), dtype=np.uint8)
    labels[foreground] = id_array[best_object[foreground]]
    return labels


def load_model(model: str):
    """Vrne napovedovalnik SAM 2 za video (tiny ali small); brez uteži konča z navodilom za prenos."""
    config, checkpoint = MODEL_FILES[model]
    require_checkpoint(checkpoint, WEIGHTS_URL + checkpoint.name)
    return build_sam2_video_predictor(config, str(checkpoint), device=torch_device())


def main(session: str, first: int | None = None, last: int | None = None,
         model: str = "tiny", pause: float = 0.3, out: str = "sam2_labels.npz", overwrite: bool = False):
    """Segmentira posnetke od first do last seje `session` in shrani oznake v analysis/<seja>/<out>."""
    out_dir = analysis_dir(session)
    confirm_overwrite(out_dir / out, overwrite)
    if not (out_dir / "prompts.json").exists():
        if not ask_yes_no("No clicks for this session yet. Open the click tool now?", False):
            sys.exit("Click first: python scripts/click_prompts.py " + session)
        run_step("click_prompts.py", [session])
    first, last = choose_frame_range(session, first, last)
    prompts = load_prompts(session)
    frames, first, last = load_frame_range(session, first, last)

    clicks = collect_clicks(prompts, first, last)
    if not clicks:
        sys.exit(f"No edge/face clicks in frames {first}-{last}: python scripts/click_prompts.py {session}")
    print(f"SAM 2 from clicks on {len(clicks)} frames, frames {first}-{last}")

    predictor = load_model(model)
    height, width = frames.shape[1:]

    def load_lazy_frames(**kwargs):
        """Nadomestek nalagalnika posnetkov SAM 2: vrne (frames, height, width) brez nalaganja vnaprej."""
        return LazyFrames(frames, predictor.image_size), height, width

    # init_state sicer vnaprej naloži vse posnetke; njegov nalagalnik zamenjamo s sprotnim.
    sam2_video.load_video_frames = load_lazy_frames

    start = time.time()
    with MemoryGuard(), torch.inference_mode():  # inference_mode: brez gradientov, manj pomnilnika
        state = predictor.init_state(video_path="", offload_video_to_cpu=True)
        for t in sorted(clicks):
            frame_clicks = clicks[t]
            for obj_id in OBJECTS:
                has_own_clicks = len(frame_clicks.get(obj_id, [])) > 0
                has_background_clicks = len(frame_clicks.get(BACKGROUND_ID, [])) > 0
                # Objekt dobi klike na tem posnetku, če ima svoje ali če je tu kliknjeno ozadje.
                if not has_own_clicks and not has_background_clicks:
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
    edge_pixels = (result == 1).sum(axis=(1, 2))  # pikslov roba na posnetek
    print(f"{model}, pause {pause} s: {len(frames)} frames in {time.time() - start:.0f} s -> {out_dir / out}; "
          f"edge pixels per frame min/median/max = "
          f"{edge_pixels.min()}/{int(np.median(edge_pixels))}/{edge_pixels.max()}")
    print(f"Next: python scripts/check_masks.py {session}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SAM 2 masks (1 front edge, 2 face) from clicks in prompts.json")
    parser.add_argument("session")
    parser.add_argument("range", nargs="*", type=int, help="first last frame")
    parser.add_argument("--model", choices=MODEL_FILES, default="tiny")
    parser.add_argument("--pause", type=float, default=0.3, help="seconds of GPU idle per frame")
    parser.add_argument("--out", default="sam2_labels.npz")
    parser.add_argument("--overwrite", action="store_true", help="overwrite --out without asking")
    args = parser.parse_args()

    first = None
    last = None
    if len(args.range) > 0:
        first = args.range[0]
    if len(args.range) > 1:
        last = args.range[1]
    main(args.session, first, last, model=args.model, pause=args.pause, out=args.out, overwrite=args.overwrite)
