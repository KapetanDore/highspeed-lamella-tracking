"""Umetna seja z znano obliko lamele: TIFF posnetki in .cihx kot pri kameri Photron, plus resnica.

Uporaba:
    python tests/make_synthetic_session.py OUT_DIR NAME --direction CCW|CW [--frames 120] [--width 330]
        [--root-x 270]

Zapiše OUT_DIR/NAME/img_C001H001S0001000000.tif ... (uint16, 12-bitne vrednosti), OUT_DIR/NAME/img_S0001.cihx
in OUT_DIR/NAME_truth.npz (prave maske, konica, L, h, koren).

Oblika: trak dolžine L in debeline 2h, vpet v tla pravokotno nanje, smer phi(s) je naravni kubični
zlepek skozi 8 vozlišč (enako kot model v refine2.py, zato je to test verige, ne pristranskosti
modela). Faze: leži, lušči se od konice proti korenu, prenihaj čez navpičnico, stoji.
CCW: ležeča lamela je levo od korena, CW desno.
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np

# Windows: izpis v cev (GitHub Actions) sicer uporabi cp1252, ki nima č, š, ž (UnicodeEncodeError).
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")
import tifffile
from scipy import ndimage
from scipy.interpolate import CubicSpline
from skimage import draw

LENGTH_PX = 200.0
HALF_WIDTH_PX = 18.0
KNOTS = 8
FLOOR_Y = 266.5  # meja med vrsticama 266 in 267 (središča pikslov so na celih številih)
HEIGHT = 300
CURVE_SAMPLES = 400


def knot_angles_ccw(progress_lift, overshoot):
    """Vrne smeri phi v vozliščih (rad, slika: y dol) za CCW.

    progress_lift 0..1: 0 = leži (smer -pi = levo), 1 = stoji (-pi/2 = gor); konica se dvigne prva.
    overshoot: dodatni kot (rad) čez navpičnico, sorazmeren oddaljenosti vozlišča od korena.
    """
    angles = np.full(KNOTS, -math.pi / 2)
    for knot in range(1, KNOTS):
        delay = 0.6 * (KNOTS - 1 - knot) / (KNOTS - 2)  # konica (zadnje vozlišče) brez zamika
        lift = float(np.clip((progress_lift - delay) / 0.4, 0.0, 1.0))
        angles[knot] = -math.pi + lift * math.pi / 2 + overshoot * knot / (KNOTS - 1)
    return angles


def centerline(knot_angles, root_xy):
    """Vrne točke središčnice (CURVE_SAMPLES, 2) px in smeri phi v njih (integral smeri po loku)."""
    knot_s = np.linspace(0, LENGTH_PX, KNOTS)
    angle_curve = CubicSpline(knot_s, knot_angles, bc_type="natural")
    arc = np.linspace(0, LENGTH_PX, CURVE_SAMPLES)
    angles = angle_curve(arc)
    step = arc[1] - arc[0]
    dx = (np.cos(angles[:-1]) + np.cos(angles[1:])) / 2 * step
    dy = (np.sin(angles[:-1]) + np.sin(angles[1:])) / 2 * step
    x_values = root_xy[0] + np.concatenate([[0.0], np.cumsum(dx)])
    y_values = root_xy[1] + np.concatenate([[0.0], np.cumsum(dy)])
    return np.column_stack([x_values, y_values]), angles


def strip_mask(curve, angles, shape):
    """Vrne masko traku (bool) kot unijo štirikotnikov med zaporednimi točkami obeh bokov.

    Pod tlemi maske ni (tla zakrijejo lamelo).
    """
    normals = np.column_stack([-np.sin(angles), np.cos(angles)])
    left = curve + HALF_WIDTH_PX * normals
    right = curve - HALF_WIDTH_PX * normals
    mask = np.zeros(shape, dtype=bool)
    for index in range(len(curve) - 1):
        quad = np.array([left[index], left[index + 1], right[index + 1], right[index]])
        # draw.polygon: piksli, katerih središče je znotraj mnogokotnika (vrstice, stolpci).
        rows, cols = draw.polygon(quad[:, 1], quad[:, 0], shape)
        mask[rows, cols] = True
    floor_row = int(math.floor(FLOOR_Y))
    mask[floor_row + 1:] = False
    return mask


def render(mask, rng):
    """Vrne posnetek uint16 (12-bitne vrednosti): ozadje, svetel pas tal, svetla lamela s teksturo, šum."""
    height, width = mask.shape
    rows = np.arange(height)[:, None] * np.ones((1, width))
    image = 1800.0 + 150.0 * np.sin(rows / 40.0)  # počasen gradient ozadja
    floor_row = int(math.floor(FLOOR_Y))
    image[floor_row + 1:floor_row + 9] = 3000.0  # svetel pas tal
    image[floor_row + 9:] = 900.0
    texture = ndimage.gaussian_filter(rng.normal(0, 1, mask.shape), 2.0) * 250.0
    image = np.where(mask, 3300.0 + texture, image)
    image = ndimage.gaussian_filter(image, 1.0)  # mehak rob kot pri optiki
    image = image + rng.normal(0, 40.0, mask.shape)
    return np.clip(image, 0, 4095).astype(np.uint16)


def phase_parameters(frame_count):
    """Vrne seznam (dvig 0..1, prenihaj rad) za vsak posnetek: ~17 % leži, 42 % dvig, 17 % prenihaj, ostalo stoji."""
    lying_end = int(round(0.17 * frame_count))
    lift_end = int(round(0.59 * frame_count))
    overshoot_end = int(round(0.76 * frame_count))
    parameters = []
    for frame in range(frame_count):
        if frame < lying_end:
            parameters.append((0.0, 0.0))
        elif frame < lift_end:
            parameters.append(((frame - lying_end + 1) / (lift_end - lying_end), 0.0))
        elif frame < overshoot_end:
            phase = (frame - lift_end + 1) / (overshoot_end - lift_end)
            parameters.append((1.0, 0.3 * math.sin(math.pi * phase)))
        else:
            parameters.append((1.0, 0.0))
    return parameters


def write_cihx(path, record_rate, skip_frame, start_frame):
    """Zapiše .cihx: binarna glava, nato XML z vrednostmi, ki jih bere calibrate.py."""
    header = bytes(range(64))
    xml = (f"<cih><frameInfo><recordRate>{record_rate}</recordRate><skipFrame>{skip_frame}</skipFrame>"
           f"<startFrame>{start_frame}</startFrame></frameInfo></cih>")
    path.write_bytes(header + xml.encode("latin-1"))


def main():
    """Ustvari sejo in zapiše posnetke, .cihx in resnico."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_dir")
    parser.add_argument("name")
    parser.add_argument("--direction", choices=["CCW", "CW"], required=True)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--width", type=int, default=330)
    parser.add_argument("--root-x", type=float, default=270.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    session_dir = Path(args.out_dir) / args.name
    session_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    shape = (HEIGHT, args.width)
    root_xy = (args.root_x, FLOOR_Y)

    labels = np.zeros((args.frames, HEIGHT, args.width), dtype=np.uint8)
    tips = np.zeros((args.frames, 2))
    all_knots = np.zeros((args.frames, KNOTS))
    for frame, (lift, overshoot) in enumerate(phase_parameters(args.frames)):
        knots = knot_angles_ccw(lift, overshoot)
        if args.direction == "CW":
            knots = -math.pi - knots  # zrcaljenje levo-desno: smer phi -> pi - phi (isti kot kot -pi - phi)
        curve, angles = centerline(knots, root_xy)
        mask = strip_mask(curve, angles, shape)
        labels[frame] = mask.astype(np.uint8)  # 1 = sprednji rob
        tips[frame] = curve[-1]
        all_knots[frame] = knots
        tifffile.imwrite(session_dir / f"img_C001H001S0001{frame:06d}.tif", render(mask, rng))
    write_cihx(session_dir / "img_S0001.cihx", 9000, 1, -1000)

    np.savez_compressed(
        Path(args.out_dir) / f"{args.name}_truth.npz",
        labels=labels,
        tip_xy_px=tips,
        knot_angles=all_knots,
        length_px=LENGTH_PX,
        half_width_px=HALF_WIDTH_PX,
        root_xy_px=np.array(root_xy),
        mirror_x=args.direction == "CCW",
    )
    print(f"{session_dir}: {args.frames} posnetkov {args.width}x{HEIGHT}, {args.direction}, koren {root_xy}")


if __name__ == "__main__":
    main()
