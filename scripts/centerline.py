"""Središčnica sprednjega roba iz maske SAM 2 -> centerlines.npz in frames.csv.

Uporaba:
    .venv/bin/python scripts/centerline.py CCW_snap1 [--points 50]

Potrebuje analysis/<seja>/sam2_labels.npz in calibration.json (scripts/calibrate.py).
Koren po dogovoru v1 (pol debeline nad tlemi): `calibrate.py --v1-root`.

Postopek za vsak posnetek:
1. Maska roba (oznaka 1), samo največji povezani kos, luknje zapolnjene.
2. Geodetska razdalja od korena znotraj maske (pot, ki ne zapusti maske).
3. Piksle razdelimo v pasove enake geodetske razdalje; težišče vsakega pasu je točka
   na sredini roba. Pasove na koncu, ki imajo premalo pikslov (vogali), izpustimo.
4. Gladek zlepek skozi koren in težišča, podaljšan do roba maske na konici,
   nato N točk na enakih razmikih po dolžini loka.

Koordinate v mm: izhodišče v korenu, y gor, x vzdolž ležeče lamele (CCW zrcaljeno).
"""

import argparse
import csv
import json
import math

import numpy as np
from scipy import ndimage, interpolate
from skimage.graph import MCP_Geometric

import common

EDGE_LABEL = 1  # oznaka SAM 2 za sprednji rob (0 ozadje, 1 rob, 2 ploskev)
BIN_WIDTH_PX = 3.0  # širina pasu geodetske razdalje
MIN_BIN_FRACTION = 0.5  # pas na koncu je veljaven, če ima vsaj toliko pikslov kot mediana pasov
SMOOTHING_PX = 1.0  # pričakovan šum težišč v px, za gladenje zlepka
TIP_FRACTION = 0.2  # kot konice = povprečna smer na zadnjih 20 % dolžine
LENGTH_TOLERANCE = 0.10  # QC: dolžina v projekciji odstopa od mediane za več kot 10 %


def clean_mask(edge_mask):
    """Vrne največji povezani kos maske z zapolnjenimi luknjami (bool) ali None, če je prazna."""
    # label() oštevilči povezane kose; bincount prešteje piksle vsakega kosa.
    pieces, piece_count = ndimage.label(edge_mask)
    if piece_count == 0:
        return None
    sizes = np.bincount(pieces.ravel())
    sizes[0] = 0  # oznaka 0 je ozadje
    largest = pieces == np.argmax(sizes)
    return ndimage.binary_fill_holes(largest)


def nearest_mask_pixel(mask, point_xy):
    """Vrne (vrstica, stolpec) piksla maske, ki je najbližji točki (x, y)."""
    rows, cols = np.nonzero(mask)
    distance = np.hypot(cols - point_xy[0], rows - point_xy[1])
    nearest = np.argmin(distance)
    return int(rows[nearest]), int(cols[nearest])


def geodesic_distance(mask, start_row_col):
    """Vrne geodetsko razdaljo (px) od začetnega piksla do vsakega piksla maske; zunaj inf."""
    costs = np.where(mask, 1.0, np.inf)  # inf = neprehodno, pot ostane v maski
    # MCP_Geometric poišče najcenejše poti z upoštevanjem diagonal (razdalja sqrt(2)).
    walker = MCP_Geometric(costs, fully_connected=True)
    distances, _ = walker.find_costs([start_row_col])
    return distances


def band_centroids(mask, distances):
    """Vrne težišča pasov geodetske razdalje kot tabelo (K, 2) z (x, y) px, od korena proti konici."""
    rows, cols = np.nonzero(mask)
    pixel_distance = distances[rows, cols]
    finite = np.isfinite(pixel_distance)
    rows = rows[finite]
    cols = cols[finite]
    pixel_distance = pixel_distance[finite]

    band_index = (pixel_distance // BIN_WIDTH_PX).astype(int)
    band_count = band_index.max() + 1
    # bincount z utežmi sešteje x (ali y) vseh pikslov v istem pasu.
    pixels_per_band = np.bincount(band_index, minlength=band_count)
    sum_x = np.bincount(band_index, weights=cols, minlength=band_count)
    sum_y = np.bincount(band_index, weights=rows, minlength=band_count)

    # Na koncu odrežemo pasove, ki so le še vogal konice (premalo pikslov).
    typical_count = np.median(pixels_per_band[pixels_per_band > 0])
    last_good = band_count - 1
    while last_good > 0 and pixels_per_band[last_good] < MIN_BIN_FRACTION * typical_count:
        last_good -= 1

    centroids = []
    for band in range(last_good + 1):
        if pixels_per_band[band] == 0:
            continue
        centroid_x = sum_x[band] / pixels_per_band[band]
        centroid_y = sum_y[band] / pixels_per_band[band]
        centroids.append([centroid_x, centroid_y])
    return np.array(centroids)


def drop_close_points(points, min_step=0.5):
    """Vrne točke brez tistih, ki so preblizu prejšnji (splprep ne mara ponovljenih točk)."""
    kept = [points[0]]
    for point in points[1:]:
        step = math.hypot(point[0] - kept[-1][0], point[1] - kept[-1][1])
        if step >= min_step:
            kept.append(point)
    return np.array(kept)


def smooth_curve(points, samples=400):
    """Gladek parametrični zlepek skozi točke; vrne (samples, 2) z (x, y) px."""
    points = drop_close_points(points)
    # splprep prilega zlepek krivulji (x(u), y(u)); s = dovoljena vsota kvadratov odstopanj.
    smoothing = len(points) * SMOOTHING_PX**2
    spline, _ = interpolate.splprep([points[:, 0], points[:, 1]], s=smoothing, k=3)
    u_values = np.linspace(0, 1, samples)
    x_values, y_values = interpolate.splev(u_values, spline)
    return np.column_stack([x_values, y_values])


def extend_to_mask_end(curve, mask, step_px=0.5, max_px=40):
    """Podaljša krivuljo na konici v smeri zadnje tangente, dokler je v maski. Vrne novo krivuljo."""
    direction = curve[-1] - curve[-6]
    direction = direction / np.hypot(direction[0], direction[1])
    height, width = mask.shape
    extra_points = []
    travelled = step_px
    while travelled <= max_px:
        point = curve[-1] + direction * travelled
        col = int(round(point[0]))
        row = int(round(point[1]))
        inside_image = 0 <= row < height and 0 <= col < width
        if not inside_image or not mask[row, col]:
            break
        extra_points.append(point)
        travelled += step_px
    if len(extra_points) == 0:
        return curve
    return np.vstack([curve, np.array(extra_points)])


def resample_by_arc_length(curve, point_count):
    """Vrne (point_count, 2) točk na enakih razmikih po dolžini loka in skupno dolžino (px)."""
    steps = np.hypot(np.diff(curve[:, 0]), np.diff(curve[:, 1]))
    arc_length = np.concatenate([[0.0], np.cumsum(steps)])
    targets = np.linspace(0, arc_length[-1], point_count)
    # interp: za vsako ciljno dolžino linearno interpolira x in y po arc_length.
    x_values = np.interp(targets, arc_length, curve[:, 0])
    y_values = np.interp(targets, arc_length, curve[:, 1])
    return np.column_stack([x_values, y_values]), arc_length[-1]


def centerline_px(edge_mask, root_xy, point_count):
    """Vrne središčnico (point_count, 2) v px od korena do konice in dolžino v px, ali (None, nan)."""
    mask = clean_mask(edge_mask)
    if mask is None:
        return None, math.nan

    start = nearest_mask_pixel(mask, root_xy)
    distances = geodesic_distance(mask, start)
    centroids = band_centroids(mask, distances)
    if len(centroids) < 5:
        return None, math.nan

    # Koren je prva točka; ko lamela leži, je koren v drobirju izven maske.
    points = np.vstack([np.array([root_xy]), centroids])
    curve = smooth_curve(points)
    curve = extend_to_mask_end(curve, mask)
    return resample_by_arc_length(curve, point_count)


def px_to_mm(points_px, calibration):
    """Pretvori (N, 2) px slike v mm: izhodišče v korenu, y gor, x vzdolž ležeče lamele."""
    root_x, root_y = calibration["root_xy_px"]
    dx = points_px[:, 0] - root_x
    dy = root_y - points_px[:, 1]  # y slike kaže dol, naš y gor
    # Zasuk, da so tla vodoravna (kot tal je v slikovnih koordinatah, zato predznak).
    angle = calibration["floor_angle_rad"]
    x_rot = dx * math.cos(angle) - dy * math.sin(angle)
    y_rot = dx * math.sin(angle) + dy * math.cos(angle)
    if calibration["mirror_x"]:
        x_rot = -x_rot
    return np.column_stack([x_rot, y_rot]) / calibration["px_per_mm"]


def tip_angle(points_mm):
    """Vrne kot konice (rad): smer tetive čez zadnjih TIP_FRACTION točk središčnice glede na tla."""
    first_tip_index = int(round(len(points_mm) * (1 - TIP_FRACTION)))
    direction = points_mm[-1] - points_mm[first_tip_index]
    return math.atan2(direction[1], direction[0])


def main():
    """Izračuna središčnice za vse posnetke maske SAM 2 in zapiše npz in csv."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("session")
    parser.add_argument("--points", type=int, default=50)
    args = parser.parse_args()
    session = common.short_name(args.session)
    out_dir = common.analysis_dir(session)

    calibration = json.loads((out_dir / "calibration.json").read_text(encoding="utf-8"))
    sam2 = np.load(out_dir / "sam2_labels.npz")
    labels = sam2["labels"]  # (T, H, W) uint8
    first_frame = int(sam2["first_frame"])
    frame_count = len(labels)
    root_xy = calibration["root_xy_px"]

    centerlines_px = np.full((frame_count, args.points, 2), np.nan)
    lengths_px = np.full(frame_count, np.nan)
    with common.MemoryGuard():
        for index in range(frame_count):
            edge_mask = labels[index] == EDGE_LABEL
            line, length = centerline_px(edge_mask, root_xy, args.points)
            if line is not None:
                centerlines_px[index] = line
                lengths_px[index] = length

    centerlines_mm = np.full_like(centerlines_px, np.nan)
    for index in range(frame_count):
        centerlines_mm[index] = px_to_mm(centerlines_px[index], calibration)

    frame_numbers = first_frame + np.arange(frame_count)
    time_s = frame_numbers * calibration["seconds_per_frame"]
    lengths_mm = lengths_px / calibration["px_per_mm"]
    median_length = np.nanmedian(lengths_mm)

    np.savez_compressed(
        out_dir / "centerlines.npz",
        frame=frame_numbers,
        t_s=time_s,
        xy_px=centerlines_px,
        xy_mm=centerlines_mm,
        L_proj_mm=lengths_mm,
    )

    csv_path = out_dir / "frames.csv"
    columns = [
        "frame", "t_ms", "tip_x_mm", "tip_y_mm", "tip_x_px", "tip_y_px",
        "theta_chord_deg", "theta_tip_deg", "L_proj_mm", "qc_ok", "qc_note",
    ]
    bad_frames = 0
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for index in range(frame_count):
            line_mm = centerlines_mm[index]
            line_px = centerlines_px[index]
            note = ""
            if np.isnan(lengths_mm[index]):
                note = "no_mask"
            elif abs(lengths_mm[index] / median_length - 1) > LENGTH_TOLERANCE:
                note = "length_off"
            if note != "":
                bad_frames += 1
            if note == "no_mask":
                writer.writerow([frame_numbers[index], f"{time_s[index] * 1000:.4f}"] + [""] * 7 + [0, note])
                continue
            tip_mm = line_mm[-1]
            chord_angle = math.degrees(math.atan2(tip_mm[1], tip_mm[0]))
            row = [
                frame_numbers[index],
                f"{time_s[index] * 1000:.4f}",
                f"{tip_mm[0]:.4f}", f"{tip_mm[1]:.4f}",
                f"{line_px[-1, 0]:.2f}", f"{line_px[-1, 1]:.2f}",
                f"{chord_angle:.2f}",
                f"{math.degrees(tip_angle(line_mm)):.2f}",
                f"{lengths_mm[index]:.4f}",
                int(note == ""),
                note,
            ]
            writer.writerow(row)

    print(f"{session}: {frame_count} posnetkov ({frame_numbers[0]}-{frame_numbers[-1]}), {args.points} točk")
    print(f"dolžina v projekciji: mediana {median_length:.2f} mm, "
          f"{np.nanmin(lengths_mm):.2f} do {np.nanmax(lengths_mm):.2f} mm")
    print(f"QC: {bad_frames} posnetkov označenih (no_mask ali length_off > {LENGTH_TOLERANCE:.0%})")
    print(f"-> {out_dir / 'centerlines.npz'}, {csv_path}")


if __name__ == "__main__":
    main()
