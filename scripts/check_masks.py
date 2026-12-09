"""Preverba mask SAM 2 pred nadaljnjo analizo -> analysis/<seja>/mask_qc.csv in checks/mask_qc.png.

Uporaba:
    .venv/bin/python scripts/check_masks.py CCW_sweep1 [--file sam2_labels.npz] [--area-tolerance 0.3]
        [--max-area-jump 0.07] [--min-iou 0.7] [--max-root-distance 30] [--max-flagged 0.02]

Za vsak posnetek preveri masko roba (oznaka 1):
- empty: maske ni,
- area: površina odstopa od mediane seje za več kot --area-tolerance (0,3 = ±30 %),
- jump: površina odstopa od mediane 9 sosednjih posnetkov za več kot --max-area-jump
  (kapica ali izpad na konici; dobre maske 9. 12. največ 5,4 %, stare maske v1 s kapico do 8 %),
- pieces: največji povezani kos ima manj kot 97 % površine (drobir, odtrgan kos),
- root: maska je od korena (dno stoječe lamele) oddaljena več kot --max-root-distance px,
- iou: ujemanje s prejšnjim posnetkom (presek / unija) je pod --min-iou.

Izhodna koda: 0 = maske v redu, 2 = sumljivih posnetkov je več kot --max-flagged (delež).
Povzetek zapiše v mask_qc.json. Ob težavi vodi skozi popravek z vprašanji y/n: slika sumljivih
posnetkov, pregled v napari (review.py), kliki (click_prompts.py), SAM 2 iz klikov (run_sam2.py).
Preizkus 9. 12.: CCW_snap1 (kliki), CCW_sweep1, CCW_sweep3, CW_sweep2 (reference) brez zastavic.
Meja za koren je 30 px: pri ležeči lameli temni notranji del upogiba ob korenu manjka v maski,
zato je maska lahko ~18 px od korena (CCW_snap1), čeprav je pravilna.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

import matplotlib

matplotlib.use("Agg")  # brez okna, samo zapis slike
import matplotlib.pyplot as plt

import common
from common import ask_yes_no, open_file, run_step
from centerline import EDGE_LABEL, clean_mask
from refine2 import find_base_root

FACE_LABEL = 2  # oznaka SAM 2 za ploskev (0 ozadje, 1 rob, 2 ploskev)
MAIN_PIECE_FRACTION = 0.97  # največji kos mora imeti vsaj toliko površine maske
MONTAGE_FRAMES = 15  # največ toliko sumljivih posnetkov na sliki
NEIGHBOUR_WINDOW = 9  # posnetkov za lokalno mediano površine


def frame_metrics(edge_mask, previous_mask, root_xy):
    """Vrne meritve enega posnetka: površina, število kosov, delež največjega kosa,
    razdalja do korena (px) in IoU s prejšnjim posnetkom (nan, če ga ni).
    """
    area = int(edge_mask.sum())
    # label() oštevilči povezane kose; bincount prešteje piksle vsakega kosa.
    pieces, piece_count = ndimage.label(edge_mask)
    main_fraction = 0.0
    if piece_count > 0:
        sizes = np.bincount(pieces.ravel())[1:]  # [1:] izpusti ozadje (oznaka 0)
        main_fraction = sizes.max() / sizes.sum()
    root_distance = np.inf
    if area > 0 and root_xy is not None:
        rows, cols = np.nonzero(edge_mask)
        root_distance = float(np.hypot(cols - root_xy[0], rows - root_xy[1]).min())
    iou = np.nan
    if previous_mask is not None:
        union = (edge_mask | previous_mask).sum()
        if union > 0:
            iou = (edge_mask & previous_mask).sum() / union
    return area, piece_count, main_fraction, root_distance, iou


def frame_flags(metrics, median_area, local_area, args, has_root):
    """Vrne seznam zastavic posnetka (prazen = v redu). local_area = mediana površine sosednjih posnetkov."""
    area, _, main_fraction, root_distance, iou = metrics
    flags = []
    if area == 0:
        return ["empty"]
    if abs(area - median_area) > args.area_tolerance * median_area:
        flags.append("area")
    if abs(area - local_area) > args.max_area_jump * local_area:
        flags.append("jump")
    if main_fraction < MAIN_PIECE_FRACTION:
        flags.append("pieces")
    if has_root and root_distance > args.max_root_distance:
        flags.append("root")
    if not np.isnan(iou) and iou < args.min_iou:
        flags.append("iou")
    return flags


def frame_ranges(frames):
    """Strne urejen seznam številk posnetkov v besedilo z razponi, npr. '120-125, 140'."""
    parts = []
    start = None
    previous = None
    for frame in frames:
        if start is None:
            start = frame
        elif frame != previous + 1:
            parts.append(range_text(start, previous))
            start = frame
        previous = frame
    if start is not None:
        parts.append(range_text(start, previous))
    return ", ".join(parts)


def range_text(start, end):
    """Vrne 'start' ali 'start-end'."""
    if start == end:
        return str(start)
    return f"{start}-{end}"


def save_montage(session, labels, first_frame, frames, flag_text, out_path):
    """Shrani sliko posnetkov z obrisi mask (zeleno rob, rdeče ploskev) in zastavicami v naslovu."""
    jpg_dir = common.analysis_dir(session) / "jpg"
    column_count = 5
    row_count = (len(frames) + column_count - 1) // column_count
    figure, axes = plt.subplots(row_count, column_count, figsize=(4 * column_count, 3.8 * row_count),
                                squeeze=False)
    for axis in axes.ravel():
        axis.axis("off")
    for axis, frame in zip(axes.ravel(), frames):
        frame_labels = labels[frame - first_frame]
        axis.imshow(Image.open(jpg_dir / f"{frame:05d}.jpg"), cmap="gray")
        if (frame_labels == EDGE_LABEL).any():
            axis.contour(frame_labels == EDGE_LABEL, [0.5], colors="lime", linewidths=0.8)
        if (frame_labels == FACE_LABEL).any():
            axis.contour(frame_labels == FACE_LABEL, [0.5], colors="red", linewidths=0.8)
        axis.set_title(f"{frame} {flag_text[frame]}", fontsize=9)
    plt.tight_layout()
    out_path.parent.mkdir(exist_ok=True)
    plt.savefig(out_path, dpi=60)
    plt.close(figure)


def main():
    """Preveri maske seje, zapiše mask_qc.csv in sliko ter vrne izhodno kodo 0 ali 2."""
    parser = argparse.ArgumentParser(description="Check SAM 2 masks frame by frame before the analysis")
    parser.add_argument("session")
    parser.add_argument("--file", default="sam2_labels.npz")
    parser.add_argument("--area-tolerance", type=float, default=0.3)
    parser.add_argument("--max-area-jump", type=float, default=0.07)
    parser.add_argument("--min-iou", type=float, default=0.7)
    parser.add_argument("--max-root-distance", type=float, default=30.0)
    parser.add_argument("--max-flagged", type=float, default=0.02, help="fraction of flagged frames still accepted")
    args = parser.parse_args()
    session = common.short_name(args.session)
    out_dir = common.analysis_dir(session)

    labels_file = np.load(out_dir / args.file)
    labels = labels_file["labels"]
    first_frame = int(labels_file["first_frame"])
    frame_count = len(labels)

    masks = []
    for frame_labels in labels:
        masks.append(clean_mask(frame_labels == EDGE_LABEL))
    root_xy, _, vertical_count = find_base_root(masks)
    has_root = root_xy is not None
    del masks

    all_metrics = []
    previous_mask = None
    for frame_labels in labels:
        edge_mask = frame_labels == EDGE_LABEL
        all_metrics.append(frame_metrics(edge_mask, previous_mask, root_xy))
        previous_mask = edge_mask
    areas = np.array([metrics[0] for metrics in all_metrics])
    median_area = 0.0
    if (areas > 0).any():
        median_area = float(np.median(areas[areas > 0]))
    # median_filter: mediana v drsečem oknu; mode="nearest" na robu ponovi prvi oziroma zadnji posnetek.
    local_areas = ndimage.median_filter(areas.astype(float), NEIGHBOUR_WINDOW, mode="nearest")

    frame_numbers = first_frame + np.arange(frame_count)
    flagged_frames = []
    flag_text = {}
    csv_path = out_dir / "mask_qc.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame", "edge_area_px", "area_ratio", "local_area_ratio", "pieces", "main_piece_fraction",
                         "root_distance_px", "iou_previous", "flags"])
        for index in range(frame_count):
            metrics = all_metrics[index]
            flags = frame_flags(metrics, median_area, local_areas[index], args, has_root)
            frame = int(frame_numbers[index])
            flag_text[frame] = ";".join(flags)
            if len(flags) > 0:
                flagged_frames.append(frame)
            area, piece_count, main_fraction, root_distance, iou = metrics
            area_ratio = np.nan
            local_ratio = np.nan
            if median_area > 0:
                area_ratio = area / median_area
            if local_areas[index] > 0:
                local_ratio = area / local_areas[index]
            writer.writerow([frame, area, f"{area_ratio:.3f}", f"{local_ratio:.3f}", piece_count, f"{main_fraction:.3f}",
                             f"{root_distance:.1f}", f"{iou:.3f}", ";".join(flags)])

    # Slika: sumljivi posnetki (enakomerno izbrani), sicer 10 posnetkov čez sejo za hiter pregled.
    if len(flagged_frames) > 0:
        picks = np.linspace(0, len(flagged_frames) - 1, min(MONTAGE_FRAMES, len(flagged_frames)))
        montage_frames = [flagged_frames[int(round(pick))] for pick in picks]
    else:
        montage_frames = [int(frame) for frame in np.linspace(frame_numbers[0], frame_numbers[-1], 10)]
    montage_path = out_dir / "checks" / "mask_qc.png"
    save_montage(session, labels, first_frame, sorted(set(montage_frames)), flag_text, montage_path)

    iou_values = np.array([metrics[4] for metrics in all_metrics])
    print(f"{session}: {frame_count} frames ({frame_numbers[0]}-{frame_numbers[-1]}), "
          f"median edge area {median_area:.0f} px, lowest IoU of neighbours {np.nanmin(iou_values):.2f}")
    if has_root:
        print(f"root (base of the standing strip, {vertical_count} frames): ({root_xy[0]:.1f}, {root_xy[1]:.1f}) px")
    else:
        print("WARNING: the lamella never stands, root distance check skipped; the root will have to be "
              "clicked (layers `root` and `floor` in click_prompts.py)")
    for name in ["empty", "area", "jump", "pieces", "root", "iou"]:
        count = 0
        for text in flag_text.values():
            if name in text.split(";"):
                count += 1
        print(f"  {name:7s} {count}")
    print(f"-> {csv_path}, {montage_path}")

    flagged_fraction = len(flagged_frames) / frame_count
    passed = flagged_fraction <= args.max_flagged
    summary = {"file": args.file, "frames": frame_count, "flagged": len(flagged_frames), "ok": passed}
    # Povzetek za configure.py --status; za druge datoteke mask (--file) pod svojim imenom.
    summary_name = "mask_qc.json"
    if args.file != "sam2_labels.npz":
        summary_name = f"mask_qc_{Path(args.file).stem}.json"
    (out_dir / summary_name).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    if passed:
        print(f"OK: {len(flagged_frames)} of {frame_count} frames flagged "
              f"({flagged_fraction:.1%} <= {args.max_flagged:.0%})")
        if len(flagged_frames) > 0:
            print(f"  flagged: {frame_ranges(flagged_frames)} (refine2 marks them in qc_note if the model does not fit)")
        print(f"Next: python scripts/calibrate.py {session}")
        return 0

    print(f"NOT OK: {len(flagged_frames)} of {frame_count} frames flagged ({flagged_fraction:.1%}):")
    print(f"  {frame_ranges(flagged_frames)}")
    guide_fix(session, montage_path, flagged_frames, frame_numbers, args.file)
    return 2


def guide_fix(session, montage_path, flagged_frames, frame_numbers, labels_file):
    """Vodi uporabnika skozi popravek: ogled, kliki v napari, SAM 2 iz klikov (vsak korak y/n)."""
    first = int(frame_numbers[0])
    last = int(frame_numbers[-1])
    print("To fix it: look at the flagged frames, click the edge on 2-3 of them, run SAM 2 from the clicks.")
    if ask_yes_no(f"Open the picture of flagged frames ({montage_path.name})?", True):
        open_file(montage_path)
    if ask_yes_no("Open the masks in napari to look through all frames (review.py)?", False):
        run_step("review.py", [session, labels_file])
    if not ask_yes_no(f"Open the click tool now (click `edge` and `face`, e.g. on frames "
                      f"{flagged_frames[0]}, {flagged_frames[len(flagged_frames) // 2]}, {flagged_frames[-1]})?", False):
        print("Later: python scripts/click_prompts.py " + session)
        print(f"then:  python scripts/run_sam2.py {session} {first} {last}")
        return
    run_step("click_prompts.py", [session])
    if not ask_yes_no(f"Run SAM 2 from the clicks on frames {first}-{last} now (overwrites sam2_labels.npz)?", True):
        print(f"Later: python scripts/run_sam2.py {session} {first} {last} --overwrite")
        return
    code = run_step("run_sam2.py", [session, first, last, "--overwrite"])
    if code == 0:
        run_step("check_masks.py", [session])
    print("A session fixed with clicks can be the reference for the others of the same setup:")
    print(f"  python scripts/make_reference.py {session} --frames <lying> <lifting> <standing>")


if __name__ == "__main__":
    sys.exit(main())
