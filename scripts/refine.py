"""Prileganje modela lamele maski SAM 2 -> centerlines_fit.npz in frames_fit.csv.

Uporaba:
    .venv/bin/python scripts/refine.py CCW_snap1 [--points 50] [--knots 8] [--time-window 5]

Potrebuje analysis/<seja>/sam2_labels.npz in calibration.json.
Koren po dogovoru v1 (pol debeline nad tlemi): `calibrate.py --v1-root`.

Model: sprednji rob je trak konstantne dolžine L in debeline 2h, vpet v koren.
Obliko opiše kot smeri phi(s) v K vozliščih vzdolž loka (gladek zlepek med njimi).
Za vsak posnetek iščemo phi tako, da:
- oba boka traku (središčnica ± h v smeri normale) ležita na robu maske,
- konica (sredina končne ploskve) leži na robu maske,
- se phi med sosednjimi vozlišči ne spreminja preveč (gladkost),
- je konica ravna: prosti konec nima upogibnega momenta, zato je ukrivljenost tam ~0.
Robustna cenilka (soft_l1) zmanjša vpliv napak maske (drobir pri korenu, kapica na vrhu).
Prvih IGNORE_ROOT_FRACTION dolžine ne primerjamo z masko, ker je tam drobir.

Dva prehoda: najprej sta L in h prosta na vsakem posnetku, njuni medijani postaneta
konstanti; v drugem prehodu se prilega samo phi. Nato phi v vozliščih zgladimo v času
(Savitzky-Golay, centrirano, brez zamika).
"""

import argparse
import csv
import json
import math

import numpy as np
from scipy import ndimage
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

import common
from centerline import EDGE_LABEL, clean_mask, px_to_mm, tip_angle

CURVE_SAMPLES = 120  # točk vzdolž modela za izračun ostankov
IGNORE_ROOT_FRACTION = 0.18  # del dolžine ob korenu, ki ga ne primerjamo z masko (drobir)
TIP_WEIGHT = 3.0  # utež ostanka konice glede na ostanke bokov
SMOOTHNESS_WEIGHT = 8.0  # px ostanka na radian druge razlike phi med vozlišči
FREE_TIP_WEIGHT = 20.0  # px ostanka na radian razlike phi v zadnjem odseku (prosti konec: ukrivljenost ~0)
ROBUST_SCALE_PX = 1.5  # nad tem odstopanjem (px) cenilka soft_l1 raste počasneje
QC_RMS_PX = 3.0  # QC: povprečno odstopanje bokov od roba maske nad tem je sumljivo


def signed_distance(mask):
    """Vrne predznačeno razdaljo do roba maske v px: znotraj pozitivno, zunaj negativno."""
    # distance_transform_edt: za vsak piksel True razdalja do najbližjega piksla False.
    inside = ndimage.distance_transform_edt(mask)
    outside = ndimage.distance_transform_edt(~mask)
    return inside - outside


def sample_image(image, points_xy):
    """Vrne vrednosti slike v točkah (x, y) z bilinearno interpolacijo (zunaj slike: robna vrednost)."""
    # map_coordinates pričakuje koordinate kot (vrstice, stolpci), order=1 = bilinearno.
    coords = np.vstack([points_xy[:, 1], points_xy[:, 0]])
    return ndimage.map_coordinates(image, coords, order=1, mode="nearest")


def model_curve(knot_angles, length, root_xy):
    """Vrne središčnico modela (CURVE_SAMPLES, 2) v px, smeri phi v vzorcih in lok s.

    knot_angles: smeri phi (rad, v koordinatah slike) v enakomerno razporejenih vozliščih.
    """
    knot_s = np.linspace(0, length, len(knot_angles))
    # CubicSpline: gladka krivulja phi(s) skozi vrednosti v vozliščih.
    angle_curve = CubicSpline(knot_s, knot_angles, bc_type="natural")
    arc = np.linspace(0, length, CURVE_SAMPLES)
    angles = angle_curve(arc)
    step = arc[1] - arc[0]
    # Integral smeri po loku (trapezno pravilo) da lego točk.
    dx = (np.cos(angles[:-1]) + np.cos(angles[1:])) / 2 * step
    dy = (np.sin(angles[:-1]) + np.sin(angles[1:])) / 2 * step
    x_values = root_xy[0] + np.concatenate([[0.0], np.cumsum(dx)])
    y_values = root_xy[1] + np.concatenate([[0.0], np.cumsum(dy)])
    return np.column_stack([x_values, y_values]), angles, arc


def model_residuals(knot_angles, length, half_width, root_xy, distance_map):
    """Vrne ostanke modela v px: boka, konica, gladkost in ravna konica.

    Bok: predznačena razdalja do roba maske v točki središčnica ± h * normala (cilj 0).
    Konica: predznačena razdalja v zadnji točki središčnice (cilj 0, sredina končne ploskve).
    """
    curve, angles, arc = model_curve(knot_angles, length, root_xy)
    normals = np.column_stack([-np.sin(angles), np.cos(angles)])
    compared = arc >= IGNORE_ROOT_FRACTION * length
    left_side = curve[compared] + half_width * normals[compared]
    right_side = curve[compared] - half_width * normals[compared]
    left_residual = sample_image(distance_map, left_side)
    right_residual = sample_image(distance_map, right_side)
    tip_residual = sample_image(distance_map, curve[-1:]) * TIP_WEIGHT
    # Druga razlika phi med vozlišči: kaznuje nagle spremembe ukrivljenosti.
    bending = np.diff(knot_angles, n=2) * SMOOTHNESS_WEIGHT
    # Prosti konec: zadnji odsek naj bo raven (ista smer v zadnjih dveh vozliščih).
    free_tip = np.array([knot_angles[-1] - knot_angles[-2]]) * FREE_TIP_WEIGHT
    return np.concatenate([left_residual, right_residual, tip_residual, bending, free_tip])


def fit_frame(distance_map, root_xy, start_angles, length, half_width, free_size):
    """Prilega model enemu posnetku. Vrne (phi v vozliščih, L, h, rms bokov v px).

    free_size=True: L in h sta tudi prosta (prvi prehod), sicer sta fiksna.
    """
    knot_count = len(start_angles)

    def residuals(params):
        """Ostanki za least_squares iz vektorja parametrov."""
        angles = params[:knot_count]
        if free_size:
            return model_residuals(angles, params[knot_count], params[knot_count + 1], root_xy, distance_map)
        return model_residuals(angles, length, half_width, root_xy, distance_map)

    start = np.array(start_angles, dtype=float)
    if free_size:
        start = np.concatenate([start, [length, half_width]])
    result = least_squares(residuals, start, loss="soft_l1", f_scale=ROBUST_SCALE_PX)

    angles = result.x[:knot_count]
    if free_size:
        length = result.x[knot_count]
        half_width = result.x[knot_count + 1]
    side_count = CURVE_SAMPLES - int(np.sum(np.linspace(0, 1, CURVE_SAMPLES) < IGNORE_ROOT_FRACTION))
    side_residuals = result.fun[: 2 * side_count]
    rms = float(np.sqrt(np.mean(side_residuals**2)))
    return angles, length, half_width, rms


def initial_guess(mask, root_xy, knot_count):
    """Začetni približek za prvi posnetek: ravna lamela od korena proti najbolj oddaljenemu delu maske.

    Vrne (phi v vozliščih, L, h) v px.
    """
    rows, cols = np.nonzero(mask)
    distance = np.hypot(cols - root_xy[0], rows - root_xy[1])
    far = np.argmax(distance)
    direction = math.atan2(rows[far] - root_xy[1], cols[far] - root_xy[0])
    half_width = float(ndimage.distance_transform_edt(mask).max())
    return np.full(knot_count, direction), float(distance[far]), half_width


def fit_session(distance_maps, root_xy, knot_count, length, half_width, start_angles, free_size):
    """Prilega vse posnetke po vrsti; vsak začne iz rešitve prejšnjega.

    Vrne tabele: phi (T, K), L (T), h (T), rms (T).
    """
    frame_count = len(distance_maps)
    all_angles = np.full((frame_count, knot_count), np.nan)
    lengths = np.full(frame_count, np.nan)
    half_widths = np.full(frame_count, np.nan)
    rms_values = np.full(frame_count, np.nan)
    angles = start_angles
    for index in range(frame_count):
        if distance_maps[index] is None:
            continue
        angles, fitted_length, fitted_half_width, rms = fit_frame(
            distance_maps[index], root_xy, angles, length, half_width, free_size
        )
        all_angles[index] = angles
        lengths[index] = fitted_length
        half_widths[index] = fitted_half_width
        rms_values[index] = rms
        if free_size:
            # Naslednji posnetek začne iz te velikosti.
            length = fitted_length
            half_width = fitted_half_width
    return all_angles, lengths, half_widths, rms_values


def smooth_in_time(all_angles, window):
    """Zgladi phi v vsakem vozlišču po času (Savitzky-Golay, red 2). window < 3 pomeni brez glajenja."""
    if window < 3:
        return all_angles.copy()
    # Odvijemo kot (unwrap), da skok čez ±pi ne pokvari glajenja.
    unwrapped = np.unwrap(all_angles, axis=0)
    return savgol_filter(unwrapped, window, 2, axis=0)


def main():
    """Prilega model vsem posnetkom seje in zapiše centerlines_fit.npz ter frames_fit.csv."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("session")
    parser.add_argument("--points", type=int, default=50)
    parser.add_argument("--knots", type=int, default=8)
    parser.add_argument("--time-window", type=int, default=5, help="liho število posnetkov, 1 = brez glajenja")
    args = parser.parse_args()
    session = common.short_name(args.session)
    out_dir = common.analysis_dir(session)

    calibration = json.loads((out_dir / "calibration.json").read_text(encoding="utf-8"))
    sam2 = np.load(out_dir / "sam2_labels.npz")
    labels = sam2["labels"]
    first_frame = int(sam2["first_frame"])
    frame_count = len(labels)
    root_xy = calibration["root_xy_px"]

    with common.MemoryGuard():
        # Predznačene razdalje za vse posnetke (float32, ~0,1 MB na posnetek).
        distance_maps = []
        first_mask = None
        for index in range(frame_count):
            mask = clean_mask(labels[index] == EDGE_LABEL)
            if mask is None:
                distance_maps.append(None)
                continue
            if first_mask is None:
                first_mask = mask
            distance_maps.append(signed_distance(mask).astype(np.float32))

        start_angles, start_length, start_half_width = initial_guess(first_mask, root_xy, args.knots)

        # Prvi prehod: L in h prosta, da dobimo njuni tipični vrednosti.
        angles_pass1, lengths, half_widths, _ = fit_session(
            distance_maps, root_xy, args.knots, start_length, start_half_width, start_angles, free_size=True
        )
        length = float(np.nanmedian(lengths))
        half_width = float(np.nanmedian(half_widths))

        # Drugi prehod: L in h fiksna, prosta je samo oblika.
        raw_angles, _, _, rms_values = fit_session(
            distance_maps, root_xy, args.knots, length, half_width, angles_pass1[0], free_size=False
        )

    smooth_angles = smooth_in_time(raw_angles, args.time_window)

    lines_px = np.full((frame_count, args.points, 2), np.nan)
    lines_mm = np.full_like(lines_px, np.nan)
    for index in range(frame_count):
        if np.isnan(smooth_angles[index, 0]):
            continue
        curve, _, _ = model_curve(smooth_angles[index], length, root_xy)
        # Iz gostih vzorcev izberemo args.points enakomerno po loku (vzorci so že enakomerni).
        positions = np.linspace(0, CURVE_SAMPLES - 1, args.points)
        x_values = np.interp(positions, np.arange(CURVE_SAMPLES), curve[:, 0])
        y_values = np.interp(positions, np.arange(CURVE_SAMPLES), curve[:, 1])
        lines_px[index] = np.column_stack([x_values, y_values])
        lines_mm[index] = px_to_mm(lines_px[index], calibration)

    frame_numbers = first_frame + np.arange(frame_count)
    time_s = frame_numbers * calibration["seconds_per_frame"]
    px_per_mm = calibration["px_per_mm"]
    np.savez_compressed(
        out_dir / "centerlines_fit.npz",
        frame=frame_numbers,
        t_s=time_s,
        xy_px=lines_px,
        xy_mm=lines_mm,
        knot_angles_raw=raw_angles,
        knot_angles_smooth=smooth_angles,
        L_mm=length / px_per_mm,
        half_width_mm=half_width / px_per_mm,
        fit_rms_px=rms_values,
        L_pass1_mm=lengths / px_per_mm,
    )

    csv_path = out_dir / "frames_fit.csv"
    columns = [
        "frame", "t_ms", "tip_x_mm", "tip_y_mm", "tip_x_px", "tip_y_px",
        "theta_chord_deg", "theta_tip_deg", "fit_rms_px", "qc_ok", "qc_note",
    ]
    flagged = 0
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for index in range(frame_count):
            if np.isnan(rms_values[index]):
                writer.writerow([frame_numbers[index], f"{time_s[index] * 1000:.4f}"] + [""] * 7 + [0, "no_mask"])
                flagged += 1
                continue
            line_mm = lines_mm[index]
            tip_mm = line_mm[-1]
            note = ""
            if rms_values[index] > QC_RMS_PX:
                note = "poor_fit"
                flagged += 1
            writer.writerow([
                frame_numbers[index],
                f"{time_s[index] * 1000:.4f}",
                f"{tip_mm[0]:.4f}", f"{tip_mm[1]:.4f}",
                f"{lines_px[index, -1, 0]:.2f}", f"{lines_px[index, -1, 1]:.2f}",
                f"{math.degrees(math.atan2(tip_mm[1], tip_mm[0])):.2f}",
                f"{math.degrees(tip_angle(line_mm)):.2f}",
                f"{rms_values[index]:.2f}",
                int(note == ""),
                note,
            ])

    print(f"{session}: {frame_count} posnetkov, {args.knots} vozlišč, glajenje v času {args.time_window}")
    print(f"L = {length / px_per_mm:.3f} mm ({length:.1f} px), prvi prehod "
          f"{np.nanpercentile(lengths, 5) / px_per_mm:.2f} do {np.nanpercentile(lengths, 95) / px_per_mm:.2f} mm (5. do 95. percentil)")
    print(f"debelina 2h = {2 * half_width / px_per_mm:.3f} mm ({2 * half_width:.1f} px)")
    print(f"odstopanje bokov od maske: mediana {np.nanmedian(rms_values):.2f} px, največ {np.nanmax(rms_values):.2f} px")
    print(f"QC: {flagged} posnetkov označenih (poor_fit > {QC_RMS_PX} px ali no_mask)")
    print(f"-> {out_dir / 'centerlines_fit.npz'}, {csv_path}")


if __name__ == "__main__":
    main()
