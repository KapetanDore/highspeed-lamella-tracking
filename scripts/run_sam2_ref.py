# Maske SAM 2 iz referenc, po želji s popravki iz klikov v ciljni seji.
# Uporaba: python scripts/run_sam2_ref.py SEJA [first last] [--ref references/IME.npz] [--use-prompts]
# Brez --ref vpraša za referenco, brez razpona za aktivni del (<seja>_motion.json). Izhod <seja>_sam2_labels.npz.

import argparse
import json
import sys
import time

from common import (  # pred torch
    MemoryGuard,
    analysis_dir,
    ask_text,
    ask_yes_no,
    choose_frame_range,
    confirm_overwrite,
    is_interactive,
    load_frame_range,
    load_prompts,
    open_file,
    session_file,
    short_name,
)

import numpy as np
import sam2.sam2_video_predictor as sam2_video
import torch

from centerline import EDGE_LABEL, clean_mask
from make_reference import choose_reference, load_reference
from refine2 import find_base_root
from run_sam2 import (
    BACKGROUND_ID,
    MODEL_FILES,
    OBJECTS,
    LazyFrames,
    click_points_and_labels,
    collect_clicks,
    load_model,
    logits_to_labels,
)

PROBE_FRAMES = 8  # število posnetkov v predhodnem prehodu za oceno premika


def session_lies_left_from_name(session):
    # Vrne True (CCW: ležeča lamela levo od korena), False (CW) ali None, če ime smeri ne pove.
    name = short_name(session)
    if "CCW" in name:  # najprej CCW, ker 'CCW' vsebuje tudi 'CW'
        return True
    if "CW" in name:
        return False
    return None


def decide_mirror(choice, session, reference):
    # Vrne True, če je treba reference zrcaliti: --mirror yes/no, sicer primerja stran ležeče lamele.
    if choice == "yes":
        return True
    if choice == "no":
        return False
    target_left = session_lies_left_from_name(session)
    if target_left is None:
        if not is_interactive():
            sys.exit("The session name has no CW/CCW: pass --mirror yes (lamella lies on the other side "
                     "of the root than in the reference) or --mirror no.")
        first_jpg = analysis_dir(session) / "jpg" / "00000.jpg"
        if first_jpg.exists() and ask_yes_no("Open the first frame to see where the lamella lies?", True):
            open_file(first_jpg)
        target_left = ask_yes_no(f"In {session}, does the lying lamella lie LEFT of its root?", False)
    return target_left != reference["lies_left"]


def prepare_references(reference, mirror):
    # Vrne slike (seznam uint8 (H, W)), oznake (seznam uint8) in koren (x, y) referenc.
    images = []
    labels = []
    for image, frame_labels in zip(reference["images"], reference["labels"]):
        if mirror:
            image = image[:, ::-1]  # [:, ::-1] obrne vrstni red stolpcev = zrcaljenje levo-desno
            frame_labels = frame_labels[:, ::-1]
        images.append(np.ascontiguousarray(image))
        labels.append(np.ascontiguousarray(frame_labels))
    root_xy = [float(reference["root_xy"][0]), float(reference["root_xy"][1])]
    if mirror:
        width = images[0].shape[1]
        root_xy[0] = (width - 1) - root_xy[0]
    return images, labels, root_xy


def shift_to_canvas(array, shift, height, width, fill_value):
    # Premakne sliko na platno velikosti ciljne seje: platno[r, c] = array[r + dy, c + dx].
    # Točka (x, y) reference pride na (x - dx, y - dy); prazen del dobi fill_value.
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
    # Vrne reference, premaknjene na platno ciljne seje: (sklad slik (R, H, W), seznam oznak).
    placed_images = []
    placed_labels = []
    for image, frame_labels in zip(images, labels):
        background = int(np.median(image))  # prazen rob platna dobi tipično svetlost slike
        placed_images.append(shift_to_canvas(image, shift, height, width, background))
        placed_labels.append(shift_to_canvas(frame_labels, shift, height, width, 0))
    return np.stack(placed_images), placed_labels


def apply_corrections(predictor, state, ref_count, corrections, pause):
    # Najprej izračunaj maske do zadnjega klika, da ima SAM 2 začetno masko za vsak popravek.
    for _ in predictor.propagate_in_video(state, start_frame_idx=ref_count,
                                          max_frame_num_to_track=max(corrections)):
        time.sleep(pause)

    previous_setting = predictor.add_all_frames_to_correct_as_cond
    predictor.add_all_frames_to_correct_as_cond = True
    try:
        for frame, frame_clicks in sorted(corrections.items()):
            for obj_id in OBJECTS:
                if obj_id in frame_clicks or BACKGROUND_ID in frame_clicks:
                    points, labels = click_points_and_labels(frame_clicks, obj_id)
                    predictor.add_new_points_or_box(
                        state, frame_idx=ref_count + frame, obj_id=obj_id, points=points, labels=labels,
                    )
    finally:
        predictor.add_all_frames_to_correct_as_cond = previous_setting


def segment(predictor, ref_images, ref_labels, frames, pause, corrections=None):
    # Požene SAM 2 na zaporedju [reference, posnetki] in vrne oznake posnetkov (T, H, W) uint8.
    height, width = frames.shape[1:]
    all_frames = np.concatenate([ref_images, frames])
    ref_count = len(ref_images)

    def load_lazy_frames(**kwargs):
        # Nadomestek nalagalnika posnetkov SAM 2: vrne (frames, height, width) brez nalaganja vnaprej.
        return LazyFrames(all_frames, predictor.image_size), height, width

    # init_state sicer vnaprej naloži vse posnetke; njegov nalagalnik zamenjamo s sprotnim.
    sam2_video.load_video_frames = load_lazy_frames
    result = np.zeros((len(frames), height, width), dtype=np.uint8)
    state = predictor.init_state(video_path="", offload_video_to_cpu=True)
    for ref_index in range(ref_count):
        for obj_id in OBJECTS:
            object_mask = ref_labels[ref_index] == obj_id
            predictor.add_new_mask(state, frame_idx=ref_index, obj_id=obj_id, mask=object_mask)
    if corrections:
        apply_corrections(predictor, state, ref_count, corrections, pause)
    for t, obj_ids, logits in predictor.propagate_in_video(state):
        if t < ref_count:
            continue  # referenčnih posnetkov ne shranimo
        logits = logits[:, 0].float().cpu().numpy()  # (n_obj, 1, H, W) -> (n_obj, H, W)
        result[t - ref_count] = logits_to_labels(logits, obj_ids, height, width)
        time.sleep(pause)
    return result


def estimate_shift(predictor, images, labels, ref_root, frames, pause):
    # Oceni premik referenc iz kratkega predhodnega prehoda na začetku in koncu seje.
    # Vrne ((dx, dy), koren cilja) ali (None, None), če lamela na začetku in koncu ne stoji.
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


def ask_shift():
    # Vpraša za premik referenc 'DX DY' v terminalu; vrne (dx, dy) ali None (prekini).
    print("The shift of the references could not be estimated: the lamella does not stand in the")
    print("first or last frames. Shift = reference root minus this session's root, in px.")
    answer = ask_text("Enter shift as 'DX DY' (Enter = abort)", "")
    parts = answer.split()
    if len(parts) != 2:
        return None
    return int(parts[0]), int(parts[1])


def main():
    # Prebere argumente, oceni premik referenc, segmentira sejo in zapiše oznake.
    parser = argparse.ArgumentParser(description="SAM 2 masks from a reference, with optional correction clicks")
    parser.add_argument("session", nargs="?", help="session name (default: selected session)")
    parser.add_argument("range", nargs="*", type=int, help="first last frame (default: ask, from motion.json)")
    parser.add_argument("--ref", default=None,
                        help="reference bundle .npz (make_reference.py) or a processed session name; "
                             "default: choose from references/")
    parser.add_argument("--ref-frames", type=int, nargs="+", default=None,
                        help="with a session name as --ref: frames to use (lying, lifting, standing)")
    parser.add_argument("--use-prompts", action="store_true",
                        help="correct the reference-based masks with saved edge, face and bg clicks in this session")
    parser.add_argument("--shift", type=int, nargs=2, default=None, help="DX DY px (default: estimated)")
    parser.add_argument("--model", choices=MODEL_FILES, default="tiny")
    parser.add_argument("--pause", type=float, default=0.3, help="seconds of GPU idle per frame")
    parser.add_argument("--out", default="sam2_labels.npz", help="file name; the session name is added in front")
    parser.add_argument("--overwrite", action="store_true", help="overwrite --out without asking")
    parser.add_argument("--mirror", choices=["auto", "yes", "no"], default="auto",
                        help="mirror the references; auto = from CW/CCW in the names, else ask")
    args = parser.parse_args()
    session = short_name(args.session)  # dolgo ime mape -> kratko, npr. 'CCW_sweep1'

    out_path = session_file(session, args.out)
    confirm_overwrite(out_path, args.overwrite)

    first = None
    last = None
    if len(args.range) > 0:
        first = args.range[0]
    if len(args.range) > 1:
        last = args.range[1]
    first, last = choose_frame_range(session, first, last)
    frames, first, last = load_frame_range(session, first, last)
    height, width = frames.shape[1:]

    corrections = {}
    if args.use_prompts:
        if not session_file(session, "prompts.json").is_file():
            sys.exit(f"No saved clicks for {session}. Run: python scripts/click_prompts.py {session}")
        corrections = collect_clicks(load_prompts(session), first, last)
        if not corrections:
            sys.exit(f"No edge, face or bg clicks in frames {first}-{last}. "
                     "Choose a range that includes your corrections.")
    correction_frames = sorted(first + frame for frame in corrections)
    if correction_frames:
        print(f"Correction clicks on frames {correction_frames}")

    ref = args.ref
    if ref is None:
        ref = str(choose_reference())
    reference = load_reference(ref, args.ref_frames)
    mirror = decide_mirror(args.mirror, session, reference)
    images, labels, ref_root = prepare_references(reference, mirror)
    print(f"{session}: frames {first}-{last}; reference {reference['name']} ({reference['source_session']}) frames "
          f"{[int(frame) for frame in reference['frames']]}, mirrored: {mirror}")

    predictor = load_model(args.model)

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
                shift = ask_shift()
                shift_source = "asked"
                if shift is None:
                    sys.exit("Aborted. Give the shift with --shift DX DY, or click this session "
                             f"(click_prompts.py {session}, then run_sam2.py {session}).")
        print(f"reference shift dx {shift[0]}, dy {shift[1]} px [{shift_source}]")

        ref_images, ref_labels = place_references(images, labels, shift, height, width)
        result = segment(predictor, ref_images, ref_labels, frames, args.pause, corrections)

    np.savez_compressed(
        out_path,
        labels=result,
        first_frame=first,
        objects=json.dumps(OBJECTS),
        model=args.model,
        ref_session=reference["source_session"],
        ref_name=reference["name"],
        ref_frames=np.array(reference["frames"]),
        correction_frames=np.array(correction_frames, dtype=int),
        mirror=mirror,
        shift=np.array(shift),
        shift_source=shift_source,
    )
    edge_pixels = (result == EDGE_LABEL).sum(axis=(1, 2))  # pikslov roba na posnetek
    print(f"{session}: {len(frames)} frames in {time.time() - start:.0f} s -> {out_path}; "
          f"edge pixels min/median/max = {edge_pixels.min()}/{int(np.median(edge_pixels))}/{edge_pixels.max()}")
    if target_root is not None:
        print(f"root of this session from the probe pass: ({target_root[0]:.1f}, {target_root[1]:.1f}) px")
    check_options = f' --file "{args.out}"' if args.out != "sam2_labels.npz" else ""
    print(f"Next: python scripts/check_masks.py {session}{check_options}")


if __name__ == "__main__":
    main()
