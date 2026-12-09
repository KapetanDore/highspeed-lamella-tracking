"""Kalibracija seje: čas, koren, tla, merilo in zrcaljenje -> analysis/<seja>/calibration.json.

Uporaba:
    .venv/bin/python scripts/calibrate.py CCW_snap1 [--px-per-mm 60] [--v1-root]

Čas je iz metapodatkov kamere (.cihx). Tla so iz klikov `floor` v prompts.json, sicer vodoravna.

Koren je točka, kjer je lamela pritrjena na tla (dogovor `root_convention` = "floor_contact",
enako kot v refine2.py). Vrstni red virov:
1. dno stoječe lamele v maskah SAM 2 (sredina traku 10 do 30 px nad dnom maske, dno maske),
2. kliki `root`: x = mediana klikov, y = tla pod tem x (če ni klikov `floor`, mediana klikov),
3. CoTracker: točka, ki se najmanj premika (groba ocena).
Vir je zapisan v `root_source` in `floor_source`, da se vidi, kaj je ocena.

`--v1-root` vrne stari dogovor iz v1 (centerline.py, refine.py, 8. 12.): koren pol debeline
traku nad tlemi (`root_convention` = "midline_above_floor"), x iz klikov `root`.
"""

import argparse
import json
import math
import re

import numpy as np
from scipy import ndimage

import common

DEFAULT_PX_PER_MM = 60.0  # približno: ~250 px na ~4 mm (iz spomina), dokler ni izmerjeno


def read_cihx_value(session, tag):
    """Vrne besedilo prve oznake <tag> v datoteki .cihx seje.

    .cihx ima pred XML binarno glavo, zato jo beremo kot bajte in dekodiramo popustljivo.
    """
    cihx_path = next(common.session_dir(session).glob("*.cihx"))
    text = cihx_path.read_bytes().decode("latin-1")
    match = re.search(rf"<{tag}>([^<]*)<", text)
    return match.group(1)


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


def root_from_standing_masks(session):
    """Oceni koren kot dno stoječe lamele v maskah SAM 2 (seje brez klikov).

    Vrne (x, y) px ali None, če mask ni ali lamela nikjer ne stoji. Enako kot koren v refine2.py.
    """
    labels_path = common.analysis_dir(session) / "sam2_labels.npz"
    if not labels_path.exists():
        return None
    from centerline import EDGE_LABEL, clean_mask  # uvoz tu, ker je potreben le za to oceno
    from refine2 import find_base_root

    labels = np.load(labels_path)["labels"]
    masks = []
    for frame_labels in labels:
        masks.append(clean_mask(frame_labels == EDGE_LABEL))
    root_xy, _, _ = find_base_root(masks)
    return root_xy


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


def root_at_floor(prompts, root_click_xy, session):
    """Koren na tleh (dogovor v2): stoječe maske, sicer kliki `root` na tleh, sicer CoTracker.

    Vrne (koren (x, y) px ali None, vir).
    """
    root_xy = root_from_standing_masks(session)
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
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("session")
    parser.add_argument("--px-per-mm", type=float, default=DEFAULT_PX_PER_MM)
    parser.add_argument("--v1-root", action="store_true", help="koren pol debeline nad tlemi (v1)")
    args = parser.parse_args()
    session = common.short_name(args.session)

    record_rate = int(read_cihx_value(session, "recordRate"))  # posnetkov na sekundo kamere
    skip_frame = int(read_cihx_value(session, "skipFrame"))  # 1 = vsak posnetek, 10 = vsak 10.
    start_frame = int(read_cihx_value(session, "startFrame"))  # številka prvega posnetka glede na sprožilec

    prompts_path = common.analysis_dir(session) / "prompts.json"
    prompts = {}
    if prompts_path.exists():
        prompts = common.load_prompts(session)

    root_click_xy, root_click_spread = root_clicks_median(prompts)
    half_width = None
    if args.v1_root:
        root_convention = "midline_above_floor"
        root_xy, root_source, half_width = root_v1(prompts, root_click_xy, session)
        if root_xy is None:
            raise SystemExit("--v1-root potrebuje klike `root` (click_prompts.py).")
    else:
        root_convention = "floor_contact"
        root_xy, root_source = root_at_floor(prompts, root_click_xy, session)
        if root_xy is None:
            raise SystemExit("Ni korena: poženi run_sam2.py ali run_sam2_ref.py (maske) "
                             "ali klikni plast `root` v click_prompts.py.")

    floor_angle = floor_angle_from_prompts(prompts)
    floor_source = "clicked"
    if floor_angle is None:
        floor_angle = 0.0
        floor_source = "assumed_horizontal"

    # CCW: lamela leži levo od korena, zato x zrcalimo, da ležeča lamela kaže v +x.
    mirror_x = session.startswith("CCW")

    calibration = {
        "session": session,
        "record_rate_fps": record_rate,
        "skip_frame": skip_frame,
        "start_frame": start_frame,
        "seconds_per_frame": skip_frame / record_rate,
        "root_xy_px": root_xy,
        "root_source": root_source,
        "root_convention": root_convention,
        "root_click_median_xy_px": root_click_xy,
        "root_click_spread_px": root_click_spread,
        "edge_half_width_px": half_width,
        "floor_angle_rad": floor_angle,
        "floor_source": floor_source,
        "px_per_mm": args.px_per_mm,
        "px_per_mm_source": "approximate_from_memory",
        "mirror_x": mirror_x,
    }
    out_path = common.analysis_dir(session) / "calibration.json"
    out_path.write_text(json.dumps(calibration, indent=1))

    print(f"{session}: {record_rate} fps, skipFrame {skip_frame}, startFrame {start_frame}")
    print(f"koren: ({root_xy[0]:.1f}, {root_xy[1]:.1f}) px [{root_source}, {root_convention}]")
    if root_click_xy is not None:
        print(f"  kliki root: mediana ({root_click_xy[0]:.1f}, {root_click_xy[1]:.1f}) px, "
              f"razpon {root_click_spread:.1f} px")
    if half_width is not None:
        print(f"  polovica debeline {half_width:.1f} px")
    print(f"tla: {math.degrees(floor_angle):.2f} deg [{floor_source}]")
    print(f"merilo: {args.px_per_mm} px/mm, zrcaljenje x: {mirror_x}")
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
