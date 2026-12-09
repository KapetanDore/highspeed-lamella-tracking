"""SAM 2 brez klikov: maske iz referenčne seje kot spomin -> analysis/<seja>/sam2_labels.npz.

Uporaba:
    .venv/bin/python scripts/run_sam2_ref.py CCW_sweep1 [first last] [--ref CCW_snap1]
        [--ref-frames 130 195 338] [--shift DX DY] [--model tiny] [--pause 0.3]
        [--out sam2_labels.npz] [--overwrite] [--mirror auto|yes|no]

Zamisel: pred posnetke ciljne seje postavimo nekaj posnetkov referenčne seje (ležeča, nagnjena,
stoječa lamela) skupaj z njihovimi preverjenimi maskami SAM 2. SAM 2 jih dobi z add_new_mask
kot pogojne posnetke in jih ves čas širjenja upošteva kot vzorec, zato ciljna seja ne potrebuje klikov.

Seje CW so zrcalne CCW: lamela leži na drugi strani korena. Takrat referenčne posnetke in maske
zrcalimo. Premik referenc (izrez kamere se med sejami razlikuje) se oceni samodejno: kratek
predhodni prehod na nekaj stoječih posnetkih ciljne seje da masko, iz nje koren na dnu stoječe
lamele, in referenca se premakne tako, da se korena ujemata. `--shift DX DY` ga nastavi ročno.

Preizkus 9. 12. (ročni premik): CCW_sweep1, CCW_sweep3, CW_sweep2 brez klikov, maske čiste,
IoU sosednjih posnetkov >= 0,92, ~7 min na sejo, največ 3,4 GB.
Obstoječega izhoda ne prepiše brez `--overwrite`.
"""

import argparse
import json
import sys
import time

from common import (  # pred torch
    MemoryGuard,
    analysis_dir,
    load_frame_range,
    short_name,
    torch_device,
)

import numpy as np
import sam2.sam2_video_predictor as sam2_video
import torch
from PIL import Image
from sam2.build_sam import build_sam2_video_predictor

from centerline import EDGE_LABEL, clean_mask
from refine2 import find_base_root
from run_sam2 import MODEL_FILES, OBJECTS, LazyFrames, logits_to_labels

PROBE_FRAMES = 8  # število posnetkov v predhodnem prehodu za oceno premika


def direction(session):
    """Vrne smer vrtenja seje iz imena: 'CCW', 'CW' ali None, če ime smeri ne pove."""
    name = short_name(session)
    if "CCW" in name:  # najprej CCW, ker 'CCW' vsebuje tudi 'CW'
        return "CCW"
    if "CW" in name:
        return "CW"
    return None


def decide_mirror(choice, session, ref_session):
    """Vrne True, če je treba reference zrcaliti: --mirror yes/no ali auto iz imen sej."""
    if choice == "yes":
        return True
    if choice == "no":
        return False
    target_direction = direction(session)
    ref_direction = direction(ref_session)
    if target_direction is None or ref_direction is None:
        sys.exit("Iz imen sej ni razvidno, ali je smer ista (CW/CCW): podaj --mirror yes ali --mirror no "
                 "(yes = lamela leži na drugi strani korena kot v referenci).")
    return target_direction != ref_direction


def reference_root(ref_labels):
    """Vrne koren referenčne seje (x, y) px: dno stoječe lamele v njenih maskah (T, H, W).

    Vedno iz mask, z istim postopkom kot pri cilju (estimate_shift), da se korena zagotovo ujemata.
    """
    masks = []
    for frame_labels in ref_labels:
        masks.append(clean_mask(frame_labels == EDGE_LABEL))
    root_xy, _, _ = find_base_root(masks)
    if root_xy is None:
        sys.exit("V referenčni seji lamela nikjer ne stoji; korena reference ni mogoče določiti")
    return root_xy


def load_references(ref_session, ref_frames, mirror):
    """Vrne slike (seznam uint8 (H, W)) in oznake (seznam uint8) referenčnih posnetkov ter koren.

    mirror=True: slike, oznake in koren zrcalimo levo-desno.
    """
    ref_dir = analysis_dir(ref_session)
    labels_file = np.load(ref_dir / "sam2_labels.npz")
    all_labels = labels_file["labels"]
    ref_first = int(labels_file["first_frame"])
    ref_last = ref_first + len(all_labels) - 1
    root_xy = list(reference_root(all_labels))
    images = []
    labels = []
    for frame in ref_frames:
        # Brez te preverbe bi negativen indeks tiho vzel masko drugega posnetka.
        if frame < ref_first or frame > ref_last:
            sys.exit(f"Referenčni posnetek {frame} ni v maskah {ref_session} ({ref_first} do {ref_last})")
        image = np.array(Image.open(ref_dir / "jpg" / f"{frame:05d}.jpg"))
        frame_labels = all_labels[frame - ref_first]
        if mirror:
            image = image[:, ::-1]  # [:, ::-1] obrne vrstni red stolpcev = zrcaljenje levo-desno
            frame_labels = frame_labels[:, ::-1]
        images.append(image)
        labels.append(frame_labels)
    if mirror:
        width = images[0].shape[1]
        root_xy[0] = (width - 1) - root_xy[0]
    return images, labels, root_xy


def shift_to_canvas(array, shift, height, width, fill_value):
    """Premakne sliko na platno velikosti ciljne seje: platno[r, c] = array[r + dy, c + dx].

    Točka (x, y) reference se tako znajde na (x - dx, y - dy). Kar ne pade na platno, odpade;
    prazen del platna dobi fill_value.
    """
    dx, dy = shift
    canvas = np.full((height, width), fill_value, dtype=array.dtype)
    for row in range(height):
        source_row = row + dy
        if source_row < 0 or source_row >= array.shape[0]:
            continue
        source_cols = np.arange(width) + dx
        inside = (source_cols >= 0) & (source_cols < array.shape[1])
        canvas[row, inside] = array[source_row, source_cols[inside]]
    return canvas


def place_references(images, labels, shift, height, width):
    """Vrne reference, premaknjene na platno ciljne seje: (sklad slik (R, H, W), seznam oznak)."""
    placed_images = []
    placed_labels = []
    for image, frame_labels in zip(images, labels):
        background = int(np.median(image))  # prazen rob platna dobi tipično svetlost slike
        placed_images.append(shift_to_canvas(image, shift, height, width, background))
        placed_labels.append(shift_to_canvas(frame_labels, shift, height, width, 0))
    return np.stack(placed_images), placed_labels


def segment(predictor, ref_images, ref_labels, frames, pause):
    """Požene SAM 2 na zaporedju [reference, posnetki] in vrne oznake posnetkov (T, H, W) uint8."""
    height, width = frames.shape[1:]
    all_frames = np.concatenate([ref_images, frames])
    ref_count = len(ref_images)

    def load_lazy_frames(**kwargs):
        """Nadomestek nalagalnika posnetkov SAM 2: vrne (frames, height, width) brez nalaganja vnaprej."""
        return LazyFrames(all_frames, predictor.image_size), height, width

    # init_state sicer vnaprej naloži vse posnetke; njegov nalagalnik zamenjamo s sprotnim.
    sam2_video.load_video_frames = load_lazy_frames
    result = np.zeros((len(frames), height, width), dtype=np.uint8)
    state = predictor.init_state(video_path="", offload_video_to_cpu=True)
    for ref_index in range(ref_count):
        for obj_id in OBJECTS:
            object_mask = ref_labels[ref_index] == obj_id
            predictor.add_new_mask(state, frame_idx=ref_index, obj_id=obj_id, mask=object_mask)
    for t, obj_ids, logits in predictor.propagate_in_video(state):
        if t < ref_count:
            continue  # referenčnih posnetkov ne shranimo
        logits = logits[:, 0].float().cpu().numpy()  # (n_obj, 1, H, W) -> (n_obj, H, W)
        result[t - ref_count] = logits_to_labels(logits, obj_ids, height, width)
        time.sleep(pause)
    return result


def estimate_shift(predictor, images, labels, ref_root, frames, pause):
    """Oceni premik referenc iz kratkega predhodnega prehoda na začetku in koncu seje.

    Na prvih in zadnjih PROBE_FRAMES posnetkih (reference brez premika) poišče koren na dnu
    stoječe lamele. Vrne ((dx, dy), koren cilja (x, y)) ali (None, None), če lamela tam ne stoji.
    """
    height, width = frames.shape[1:]
    ref_images, ref_labels = place_references(images, labels, (0, 0), height, width)
    probes = [frames[:PROBE_FRAMES], frames[-PROBE_FRAMES:]]
    for probe in probes:
        probe_labels = segment(predictor, ref_images, ref_labels, probe, pause)
        masks = []
        for frame_labels in probe_labels:
            masks.append(clean_mask(frame_labels == EDGE_LABEL))
        target_root, _, vertical_count = find_base_root(masks)
        if vertical_count >= PROBE_FRAMES // 2:
            dx = int(round(ref_root[0] - target_root[0]))
            dy = int(round(ref_root[1] - target_root[1]))
            return (dx, dy), target_root
    return None, None


def main():
    """Prebere argumente, oceni premik referenc, segmentira sejo in zapiše oznake."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("session")
    parser.add_argument("range", nargs="*", type=int, help="first last frame")
    parser.add_argument("--ref", default="CCW_snap1")
    parser.add_argument("--ref-frames", type=int, nargs="+", default=[130, 195, 338])
    parser.add_argument("--shift", type=int, nargs=2, default=None, help="DX DY px, sicer samodejno")
    parser.add_argument("--model", choices=MODEL_FILES, default="tiny")
    parser.add_argument("--pause", type=float, default=0.3, help="seconds of GPU idle per frame")
    parser.add_argument("--out", default="sam2_labels.npz")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--mirror", choices=["auto", "yes", "no"], default="auto",
                        help="zrcaljenje referenc; auto = iz imen sej (CW/CCW)")
    args = parser.parse_args()
    session = short_name(args.session)  # dolgo ime mape -> kratko, npr. 'CCW_sweep1'
    ref_session = short_name(args.ref)

    out_path = analysis_dir(session) / args.out
    if out_path.exists() and not args.overwrite:
        sys.exit(f"{out_path} že obstaja; izberi drug --out ali dodaj --overwrite")

    first = None
    last = None
    if len(args.range) > 0:
        first = args.range[0]
    if len(args.range) > 1:
        last = args.range[1]
    frames, first, last = load_frame_range(session, first, last)
    height, width = frames.shape[1:]

    mirror = decide_mirror(args.mirror, session, ref_session)
    images, labels, ref_root = load_references(ref_session, args.ref_frames, mirror)

    config, checkpoint = MODEL_FILES[args.model]
    predictor = build_sam2_video_predictor(config, str(checkpoint), device=torch_device())

    start = time.time()
    with MemoryGuard(), torch.inference_mode():  # inference_mode: brez gradientov, manj pomnilnika
        target_root = None
        shift_source = "manual"
        if args.shift is not None:
            shift = tuple(args.shift)
        else:
            shift, target_root = estimate_shift(predictor, images, labels, ref_root, frames, args.pause)
            shift_source = "probe_base_root"
            if shift is None:
                sys.exit("Lamela na začetku ali koncu seje ne stoji; premik podaj ročno z --shift DX DY")
        print(f"zrcaljenje: {mirror}, premik referenc dx {shift[0]}, dy {shift[1]} px [{shift_source}]")

        ref_images, ref_labels = place_references(images, labels, shift, height, width)
        result = segment(predictor, ref_images, ref_labels, frames, args.pause)

    np.savez_compressed(
        out_path,
        labels=result,
        first_frame=first,
        objects=json.dumps(OBJECTS),
        model=args.model,
        ref_session=ref_session,
        ref_frames=np.array(args.ref_frames),
        mirror=mirror,
        shift=np.array(shift),
        shift_source=shift_source,
    )
    edge_pixels = (result == EDGE_LABEL).sum(axis=(1, 2))  # pikslov roba na posnetek
    print(f"{session}: {len(frames)} posnetkov v {time.time() - start:.0f} s -> {out_path.name}; "
          f"pikslov roba min/mediana/max = {edge_pixels.min()}/{int(np.median(edge_pixels))}/{edge_pixels.max()}")
    if target_root is not None:
        print(f"koren cilja iz predhodnega prehoda: ({target_root[0]:.1f}, {target_root[1]:.1f}) px")


if __name__ == "__main__":
    main()
