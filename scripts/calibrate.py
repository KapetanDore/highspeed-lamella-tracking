"""Kalibracija seje: čas, koren, tla, merilo in zrcaljenje -> analysis/<seja>/calibration.json.

Uporaba:
    .venv/bin/python scripts/calibrate.py CCW_snap1 [--px-per-mm 60] [--mirror auto] [--v1-root]
        [--fps 9000 --skip-frame 1]

Brez --px-per-mm vpraša za merilo (Enter = 60, približno). Brez .cihx vpraša za hitrost kamere.
Brez korena (lamela nikjer ne stoji, ni klikov) ponudi click_prompts.py za klike `root` in `floor`.

Čas je iz metapodatkov kamere (.cihx). Tla so iz klikov `floor` v prompts.json, sicer vodoravna.

Koren je točka, kjer je lamela pritrjena na tla (dogovor `root_convention` = "floor_contact",
enako kot v refine2.py). Vrstni red virov:
1. dno stoječe lamele v maskah SAM 2 (sredina traku 10 do 30 px nad dnom maske, dno maske),
2. kliki `root`: x = mediana klikov, y = tla pod tem x (če ni klikov `floor`, mediana klikov),
3. CoTracker: točka, ki se najmanj premika (groba ocena).
Vir je zapisan v `root_source` in `floor_source`, da se vidi, kaj je ocena.

Zrcaljenje x (`--mirror auto|yes|no`): koordinate so obrnjene tako, da ležeča lamela kaže v +x.
auto = iz mask (na kateri strani korena leži ležeča lamela), sicer iz imena seje (CCW = zrcaljeno).

`--v1-root` vrne stari dogovor iz v1 (centerline.py, refine.py, 8. 12.): koren pol debeline
traku nad tlemi (`root_convention` = "midline_above_floor"), x iz klikov `root`.
"""

import argparse
import json
import math
import re
import sys

import numpy as np
from scipy import ndimage

import common

DEFAULT_PX_PER_MM = 60.0  # približno: ~250 px na ~4 mm (iz spomina), dokler ni izmerjeno


def read_cihx_value(session, tag):
    """Vrne besedilo prve oznake <tag> v datoteki .cihx seje ali None, če datoteke ali oznake ni.

    .cihx ima pred XML binarno glavo, zato jo beremo kot bajte in dekodiramo popustljivo.
    """
    cihx_paths = list(common.session_dir(session).glob("*.cihx"))
    if len(cihx_paths) == 0:
        return None
    text = cihx_paths[0].read_bytes().decode("latin-1")
    match = re.search(rf"<{tag}>([^<]*)<", text)
    if match is None:
        return None
    return match.group(1)


def camera_timing(session, args):
    """Vrne (posnetkov na sekundo, skipFrame, startFrame, vir): iz argumentov, .cihx ali vprašanja."""
    if args.fps is not None:
        return args.fps, args.skip_frame, 0, "argument"
    record_rate = read_cihx_value(session, "recordRate")  # posnetkov na sekundo kamere
    skip_frame = read_cihx_value(session, "skipFrame")  # 1 = vsak posnetek, 10 = vsak 10.
    start_frame = read_cihx_value(session, "startFrame")  # številka prvega posnetka glede na sprožilec
    if record_rate is not None and skip_frame is not None:
        start = 0
        if start_frame is not None:
            start = int(start_frame)
        return int(record_rate), int(skip_frame), start, "cihx"
    if not common.is_interactive():
        sys.exit("No .cihx with recordRate/skipFrame in the session folder: pass --fps and --skip-frame.")
    print("No .cihx with recordRate/skipFrame in the session folder.")
    fps = int(common.ask_text("Camera frame rate (frames per second)", "9000"))
    skip = int(common.ask_text("Saved every N-th frame (skipFrame)", "1"))
    return fps, skip, 0, "asked"


def root_clicks_median(prompts):
    """Vrne mediano (x, y) px vseh klikov `root` in njihov razpon v px, ali (None, None)."""
    clicks = prompts.get("root", [])
    if len(clicks) == 0:
        return None, None
    # Klik je shranjen kot [t, x, y].
    x_values = np.array([click[1] for click in clicks])
    y_values = np.array([click[2] for click in clicks])
    median_xy = [float(np.median(x_values)), float(np.median(y_values))]
    spread_px = float(max(np.ptp(x_values), np.ptp(y_values)))  # ptp = največja minus najmanjša vrednost
    return median_xy, spread_px


def floor_y_at(prompts, x_value):
    """Vrne y px črte tal (skozi dva klika `floor`) pri danem x ali None, če klikov ni."""
    clicks = prompts.get("floor", [])
    if len(clicks) < 2:
        return None
    x1, y1 = clicks[0][1], clicks[0][2]
    x2, y2 = clicks[1][1], clicks[1][2]
    slope = (y2 - y1) / (x2 - x1)
    return y1 + slope * (x_value - x1)


def edge_half_width_px(session):
    """Vrne polovico debeline traku sprednjega roba v px: mediana po posnetkih največje
    razdalje od notranjosti maske do njenega roba. None, če mask še ni."""
    labels_path = common.analysis_dir(session) / "sam2_labels.npz"
    if not labels_path.exists():
        return None
    labels = np.load(labels_path)["labels"]
    half_widths = []
    for frame_labels in labels:
        edge_mask = frame_labels == 1
        if not edge_mask.any():
            continue
        # distance_transform_edt: razdalja vsakega piksla maske do najbližjega piksla zunaj nje.
        half_widths.append(ndimage.distance_transform_edt(edge_mask).max())
    return float(np.median(half_widths))


def root_from_cotracker(session):
    """Oceni koren kot mediano CoTracker točke, ki se v seji najmanj premika.

    Vrne (x, y) px ali None, če cotracker.npz ne obstaja.
    """
    cotracker_path = common.analysis_dir(session) / "cotracker.npz"
    if not cotracker_path.exists():
        return None
    tracks = np.load(cotracker_path)["tracks"]  # (T, N, 2) kot (x, y) px
    # Za vsako točko: std po času v x plus std v y = koliko se premika.
    motion_per_point = tracks.std(axis=0).sum(axis=1)
    still_index = int(np.argmin(motion_per_point))
    root_xy = np.median(tracks[:, still_index], axis=0)
    return [float(root_xy[0]), float(root_xy[1])]


def load_edge_masks(session):
    """Vrne seznam očiščenih mask roba iz sam2_labels.npz (None za prazne posnetke) ali None, če datoteke ni."""
    labels_path = common.analysis_dir(session) / "sam2_labels.npz"
    if not labels_path.exists():
        return None
    from centerline import EDGE_LABEL, clean_mask  # uvoz tu, ker je potreben le za oceno iz mask

    labels = np.load(labels_path)["labels"]
    masks = []
    for frame_labels in labels:
        masks.append(clean_mask(frame_labels == EDGE_LABEL))
    return masks


def root_from_standing_masks(masks):
    """Oceni koren kot dno stoječe lamele v maskah SAM 2.

    Vrne (x, y) px ali None, če mask ni ali lamela nikjer ne stoji. Enako kot koren v refine2.py.
    """
    if masks is None:
        return None
    from refine2 import find_base_root

    root_xy, _, _ = find_base_root(masks)
    return root_xy


def mirror_from_masks(masks, root_xy):
    """Ugotovi, na kateri strani korena leži ležeča lamela.

    Za vsak posnetek, kjer lamela ni pokončna, primerja težišče maske z x korena.
    Vrne (True = leži levo od korena, zato zrcalimo; delež posnetkov, ki se strinjajo, število posnetkov)
    ali (None, 0, 0), če ležečih posnetkov ni.
    """
    from refine2 import is_near_vertical

    left_count = 0
    lying_count = 0
    for mask in masks:
        if mask is None or not mask.any() or is_near_vertical(mask):
            continue
        cols = np.nonzero(mask)[1]
        lying_count += 1
        if cols.mean() < root_xy[0]:
            left_count += 1
    if lying_count == 0:
        return None, 0, 0
    lies_left = left_count > lying_count / 2
    agreement = max(left_count, lying_count - left_count) / lying_count
    return lies_left, agreement, lying_count


def mirror_from_name(session):
    """Vrne True za ime s 'CCW', False za ime s 'CW', None, če ime smeri ne pove."""
    if "CCW" in session:
        return True
    if "CW" in session:
        return False
    return None


def decide_mirror(choice, masks, root_xy, session):
    """Vrne (mirror_x, vir) glede na --mirror; pri 'auto' najprej maske, nato ime seje."""
    if choice == "yes":
        return True, "argument"
    if choice == "no":
        return False, "argument"
    from_name = mirror_from_name(session)
    if masks is not None:
        lies_left, agreement, lying_count = mirror_from_masks(masks, root_xy)
        if lies_left is not None and lying_count >= 3 and agreement >= 0.8:
            if from_name is not None and from_name != lies_left:
                print(f"WARNING: masks say mirror {lies_left}, the session name says {from_name}; using the masks. "
                      f"Check the direction or pass --mirror yes/no.")
            return lies_left, f"masks ({lying_count} lying frames, {agreement:.0%} agree)"
    if from_name is not None:
        return from_name, "session_name"
    if common.is_interactive():
        lies_left = common.ask_yes_no("Mirroring cannot be detected (no lying frames, no CW/CCW in the name). "
                                      "Does the lying lamella lie LEFT of its root?", False)
        return lies_left, "asked"
    sys.exit("Mirroring cannot be detected (no lying frames, no CW/CCW in the name): "
             "pass --mirror yes (lamella lies left of the root) or --mirror no.")


def floor_angle_from_prompts(prompts):
    """Vrne kot tal v radianih (v koordinatah slike) iz dveh klikov `floor` ali None.

    Kot je merjen od osi x slike; y slike kaže navzdol.
    """
    clicks = prompts.get("floor", [])
    if len(clicks) < 2:
        return None
    x1, y1 = clicks[0][1], clicks[0][2]
    x2, y2 = clicks[1][1], clicks[1][2]
    # Smer od levega do desnega klika, da je kot blizu 0.
    if x2 < x1:
        x1, y1, x2, y2 = x2, y2, x1, y1
    return math.atan2(y2 - y1, x2 - x1)


def root_v1(prompts, root_click_xy, session):
    """Koren po starem dogovoru v1: x = mediana klikov `root`, y = tla minus polovica debeline.

    Vrne (koren (x, y) px ali None, vir, polovica debeline px ali None).
    """
    if root_click_xy is None:
        return None, "", None
    half_width = edge_half_width_px(session)
    floor_y = floor_y_at(prompts, root_click_xy[0])
    if floor_y is None or half_width is None:
        # Brez tal ali mask: koren kar na mediani klikov.
        return root_click_xy, "clicked_median", half_width
    root_xy = [root_click_xy[0], floor_y - half_width]  # y slike kaže dol, zato minus
    return root_xy, "clicked_x_median_y_floor_minus_half_width", half_width


def root_at_floor(prompts, root_click_xy, session, masks):
    """Koren na tleh (dogovor v2): stoječe maske, sicer kliki `root` na tleh, sicer CoTracker.

    Vrne (koren (x, y) px ali None, vir).
    """
    root_xy = root_from_standing_masks(masks)
    if root_xy is not None:
        return root_xy, "estimated_base_of_standing_strip"
    if root_click_xy is not None:
        floor_y = floor_y_at(prompts, root_click_xy[0])
        if floor_y is None:
            return root_click_xy, "clicked_median"
        return [root_click_xy[0], floor_y], "clicked_x_median_y_floor"
    root_xy = root_from_cotracker(session)
    if root_xy is not None:
        return root_xy, "estimated_cotracker_still_point"
    return None, ""


def main():
    """Prebere argumente, zbere kalibracijo in jo zapiše v calibration.json."""
    parser = argparse.ArgumentParser(description="Calibration: time, root, floor, scale, mirroring -> calibration.json")
    parser.add_argument("session")
    parser.add_argument("--px-per-mm", type=float, default=None,
                        help=f"scale; default: ask (Enter = {DEFAULT_PX_PER_MM}, approximate)")
    parser.add_argument("--v1-root", action="store_true", help="old v1 root, half a thickness above the floor")
    parser.add_argument("--mirror", choices=["auto", "yes", "no"], default="auto",
                        help="yes = the lying lamella lies left of the root (x is flipped)")
    parser.add_argument("--fps", type=int, default=None, help="camera frame rate, if there is no .cihx")
    parser.add_argument("--skip-frame", type=int, default=1, help="with --fps: every N-th frame saved")
    args = parser.parse_args()
    session = common.short_name(args.session)

    record_rate, skip_frame, start_frame, timing_source = camera_timing(session, args)

    px_per_mm = args.px_per_mm
    px_per_mm_source = "argument"
    if px_per_mm is None:
        answer = common.ask_text(f"Scale in px per mm (Enter = {DEFAULT_PX_PER_MM}, approximate)", "")
        px_per_mm = DEFAULT_PX_PER_MM
        px_per_mm_source = "approximate_from_memory"
        if answer != "":
            px_per_mm = float(answer)
            px_per_mm_source = "asked"

    prompts_path = common.analysis_dir(session) / "prompts.json"
    prompts = {}
    if prompts_path.exists():
        prompts = common.load_prompts(session)

    root_click_xy, root_click_spread = root_clicks_median(prompts)
    masks = load_edge_masks(session)
    half_width = None
    if args.v1_root:
        root_convention = "midline_above_floor"
        root_xy, root_source, half_width = root_v1(prompts, root_click_xy, session)
        if root_xy is None:
            sys.exit("--v1-root needs `root` clicks (click_prompts.py).")
    else:
        root_convention = "floor_contact"
        root_xy, root_source = root_at_floor(prompts, root_click_xy, session, masks)
        if root_xy is None:
            print("No root: the lamella never stands in the masks and there are no `root` clicks.")
            if not common.ask_yes_no("Open the click tool to click `root` (1x) and `floor` (2x)?", False):
                sys.exit(f"Click `root` and `floor`: python scripts/click_prompts.py {session}, then calibrate again.")
            common.run_step("click_prompts.py", [session])
            prompts = common.load_prompts(session)
            root_click_xy, root_click_spread = root_clicks_median(prompts)
            root_xy, root_source = root_at_floor(prompts, root_click_xy, session, masks)
            if root_xy is None:
                sys.exit("Still no `root` click; calibration not written.")

    floor_angle = floor_angle_from_prompts(prompts)
    floor_source = "clicked"
    if floor_angle is None:
        floor_angle = 0.0
        floor_source = "assumed_horizontal"

    # CCW: lamela leži levo od korena, zato x zrcalimo, da ležeča lamela kaže v +x.
    mirror_x, mirror_source = decide_mirror(args.mirror, masks, root_xy, session)

    calibration = {
        "session": session,
        "record_rate_fps": record_rate,
        "skip_frame": skip_frame,
        "start_frame": start_frame,
        "seconds_per_frame": skip_frame / record_rate,
        "timing_source": timing_source,
        "root_xy_px": root_xy,
        "root_source": root_source,
        "root_convention": root_convention,
        "root_click_median_xy_px": root_click_xy,
        "root_click_spread_px": root_click_spread,
        "edge_half_width_px": half_width,
        "floor_angle_rad": floor_angle,
        "floor_source": floor_source,
        "px_per_mm": px_per_mm,
        "px_per_mm_source": px_per_mm_source,
        "mirror_x": mirror_x,
        "mirror_source": mirror_source,
    }
    out_path = common.analysis_dir(session) / "calibration.json"
    out_path.write_text(json.dumps(calibration, indent=1), encoding="utf-8")

    print(f"{session}: {record_rate} fps, skipFrame {skip_frame}, startFrame {start_frame} [{timing_source}]")
    print(f"root: ({root_xy[0]:.1f}, {root_xy[1]:.1f}) px [{root_source}, {root_convention}]")
    if root_click_xy is not None:
        print(f"  root clicks: median ({root_click_xy[0]:.1f}, {root_click_xy[1]:.1f}) px, "
              f"spread {root_click_spread:.1f} px")
    if half_width is not None:
        print(f"  half thickness {half_width:.1f} px")
    print(f"floor: {math.degrees(floor_angle):.2f} deg [{floor_source}]")
    print(f"scale: {px_per_mm} px/mm [{px_per_mm_source}], mirror x: {mirror_x} [{mirror_source}]")
    print(f"-> {out_path}")
    print(f"Next: python scripts/refine2.py {session}")


if __name__ == "__main__":
    main()
