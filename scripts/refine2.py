# Model traku v2: dolžina L, debelina 2h, vpet na tleh pravokotno, phi(s) zlepek skozi 8 vozlišč.
# L je privzeto prosta na vsakem posnetku (LENGTH_MODE spodaj ali --length free/fixed).
# -> <seja>_centerlines_fit2.npz, <seja>_frames_fit2.csv (konica, koti, kappa, stik s tlemi, L, QC),
#    <seja>_calibration_fit2.json.
# Uporaba: python scripts/refine2.py SEJA [--length free|fixed] [--knots 8] [--smoothness 8] [--time-window 5]
#          [--tag fit2]

import argparse
import csv
import json
import math
import time

import numpy as np
from scipy import ndimage
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.signal import savgol_filter
from skimage import measure

import common
from centerline import EDGE_LABEL, clean_mask, px_to_mm
from refine import signed_distance, sample_image

CURVE_SAMPLES = 120  # točk vzdolž modela za izračun ostankov
ROOT_REGION_FRACTION = 0.15  # korenski del: tu velja --root-outside-weight in QC upogiba ob korenu
TIP_WEIGHT = 3.0  # utež ostanka konice glede na ostanke bokov (kot v1)
FREE_TIP_WEIGHT = 20.0  # px ostanka na radian razlike phi v zadnjem odseku (prosti konec)
CLAMP_WEIGHT = 200.0  # px ostanka na radian odstopanja tangente v korenu od pravokotnice na tla
ROBUST_SCALE_PX = 1.5  # nad tem odstopanjem (px) cenilka soft_l1 raste počasneje
QC_RMS_PX = 3.0  # QC: povprečno odstopanje bokov od roba maske nad tem je sumljivo
ROOT_BEND_QC_DEG = 30.0  # QC: upogib v korenskem delu nad tem pomeni, da je ta del ocenjen
CONTACT_TOLERANCE_PX = 4.0  # središčnica največ h + toliko nad tlemi = lamela leži na tleh
VERTICAL_ASPECT = 0.4  # posnetek je skoraj pokončen, ko je širina maske < 0,4 x višina
CONTOUR_POINTS = 150  # točk obrisa maske za ostanek pokritosti

# ---------- nastavitve dolžine (preklop tukaj ali z --length) ----------
# "free": dolžina L se prilega na vsakem posnetku posebej (zglajena v času), konica sledi vrhu maske.
#         Navidezna L(t) se ob hitrem dvigu spremeni za nekaj % (raztezek ali nagib iz ravnine, 10. 12.).
# "fixed": ena L za celo sejo (iz skoraj pokončnih posnetkov), kot do 10. 12.
LENGTH_MODE = "free"
FREE_LENGTH_LIMIT = 0.05  # prosta L ostane v mejah ±5 % okoli L iz pokončnih posnetkov
LENGTH_SMOOTH_WINDOW = 9  # Savitzky-Golay okno (posnetkov) za glajenje L(t)
TIP_JUMP_QC_DEG = 10.0  # QC: kot konice odstopa od mediane sosednjih posnetkov za več kot toliko
TIP_JUMP_WINDOW = 21  # posnetkov v drseči mediani za QC skoka kota konice (daljše od napake, ~9 posnetkov)


class FitOptions:
    # Nastavitve prileganja (privzete vrednosti so priporočena različica v2).
    def __init__(self):
        self.knots = 8
        self.smoothness = 8.0  # px ostanka na radian druge razlike phi med vozlišči
        self.clamp_root = True
        self.clamp_angle = -math.pi / 2  # smer navzgor v koordinatah slike (y kaže dol)
        self.ignore_root = 0.0  # del dolžine ob korenu, ki ga ne primerjamo z masko
        self.root_outside_weight = 1.0  # 1 = izklopljeno (test 9. 12.: brez učinka)
        self.temporal_weight = 0.0  # px ostanka na radian razlike phi od sosednjega posnetka (test 9. 12.: ne pomaga)
        self.cover_weight = 1.0  # utež ostanka pokritosti (obris maske -> obris modela), 0 = izklopljeno
        self.length_mode = LENGTH_MODE  # "free" ali "fixed", glej nastavitve na vrhu


def is_near_vertical(mask):
    # Vrne True, ko je maska skoraj pokončna (širina < VERTICAL_ASPECT x višina).
    if mask is None or not mask.any():
        return False
    rows = np.nonzero(mask.any(axis=1))[0]
    cols = np.nonzero(mask.any(axis=0))[0]
    height = rows.max() - rows.min() + 1
    width = cols.max() - cols.min() + 1
    return width < VERTICAL_ASPECT * height


def find_base_root(masks):
    # Poišče koren na dnu stoječe lamele.
    # Vrne (x, y), pol širine traku, število posnetkov; (None, None, 0), če lamela nikjer ne stoji.
    mid_x_values = []
    bottom_values = []
    half_width_values = []
    for mask in masks:
        if not is_near_vertical(mask):
            continue
        rows = np.nonzero(mask.any(axis=1))[0]
        bottom = rows.max()
        first_row = max(bottom - 30, 0)  # ne pod vrh slike (negativen indeks bi bral z dna slike)
        frame_mid_x = []
        frame_half_width = []
        for row in range(first_row, bottom - 9):
            row_cols = np.nonzero(mask[row])[0]
            if len(row_cols) == 0:
                continue
            frame_mid_x.append(0.5 * (row_cols.min() + row_cols.max()))
            frame_half_width.append(0.5 * (row_cols.max() - row_cols.min() + 1))
        if len(frame_mid_x) == 0:
            continue  # maska prekratka (drobec): posnetka ne štejemo
        mid_x_values.extend(frame_mid_x)
        half_width_values.extend(frame_half_width)
        bottom_values.append(bottom)
    if len(bottom_values) == 0:
        return None, None, 0
    # Rob maske je pol piksla pod središčem zadnje vrstice.
    root_xy = [float(np.median(mid_x_values)), float(np.median(bottom_values)) + 0.5]
    return root_xy, float(np.median(half_width_values)), len(bottom_values)


def mask_contour_points(mask, count=CONTOUR_POINTS):
    # Vrne (count, 2) točk (x, y) px enakomerno po najdaljšem obrisu maske.
    # find_contours vrne obrise kot (vrstica, stolpec) na meji 0,5 med 0 in 1.
    contours = measure.find_contours(mask.astype(float), 0.5)
    longest = max(contours, key=len)
    steps = np.hypot(np.diff(longest[:, 0]), np.diff(longest[:, 1]))
    arc = np.concatenate([[0.0], np.cumsum(steps)])
    targets = np.linspace(0, arc[-1], count, endpoint=False)
    rows = np.interp(targets, arc, longest[:, 0])
    cols = np.interp(targets, arc, longest[:, 1])
    return np.column_stack([cols, rows])


def model_outline(curve, normals, half_width):
    # Vrne točke obrisa modela: oba boka ter ploskvi na korenu in konici (po 10 točk).
    left = curve + half_width * normals
    right = curve - half_width * normals
    weights = np.linspace(0, 1, 10)[:, None]
    tip_cap = left[-1] * (1 - weights) + right[-1] * weights
    root_cap = left[0] * (1 - weights) + right[0] * weights
    return np.vstack([left, right, tip_cap, root_cap])


def cover_residuals(curve, normals, half_width, contour_xy):
    # Vrne razdaljo (px) od vsake točke obrisa maske do najbližje točke obrisa modela.
    # Brez tega se model z vpetim korenom zvije v zanko znotraj maske.
    outline = model_outline(curve, normals, half_width)
    # Razlike vseh parov (obris maske x obris modela), nato najmanjša razdalja za vsako točko maske.
    dx = contour_xy[:, 0][:, None] - outline[:, 0][None, :]
    dy = contour_xy[:, 1][:, None] - outline[:, 1][None, :]
    return np.sqrt(np.min(dx**2 + dy**2, axis=1))


def knot_angles_from_params(params, options):
    # Vrne smeri phi v vseh vozliščih: pri vpetem korenu je prvo vozlišče fiksno.
    if options.clamp_root:
        return np.concatenate([[options.clamp_angle], params])
    return np.asarray(params)


def model_curve(knot_angles, length, root_xy):
    # Vrne središčnico (CURVE_SAMPLES, 2) px, phi v vzorcih, lok s in zlepek phi(s).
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
    return np.column_stack([x_values, y_values]), angles, arc, angle_curve


def side_residuals(knot_angles, length, half_width, root_xy, distance_map, options):
    # Vrne ostanke obeh bokov (px) za primerjani del dolžine.
    curve, angles, arc, _ = model_curve(knot_angles, length, root_xy)
    normals = np.column_stack([-np.sin(angles), np.cos(angles)])
    compared = arc >= options.ignore_root * length
    in_root_region = arc[compared] < ROOT_REGION_FRACTION * length
    residuals = []
    for sign in (1.0, -1.0):
        side = curve[compared] + sign * half_width * normals[compared]
        values = sample_image(distance_map, side)
        outside_in_root = in_root_region & (values < 0)
        values = np.where(outside_in_root, values * options.root_outside_weight, values)
        residuals.append(values)
    tip_residual = sample_image(distance_map, curve[-1:]) * TIP_WEIGHT
    return np.concatenate(residuals), tip_residual


def side_rms_parts(knot_angles, length, half_width, root_xy, distance_map):
    # Vrne povprečno odstopanje bokov od roba maske (px) na prostem delu (s >= ROOT_REGION_FRACTION L) in v
    # korenskem delu, brez uteži. Za QC in poročanje.
    curve, angles, arc, _ = model_curve(knot_angles, length, root_xy)
    normals = np.column_stack([-np.sin(angles), np.cos(angles)])
    left = sample_image(distance_map, curve + half_width * normals)
    right = sample_image(distance_map, curve - half_width * normals)
    in_root = arc < ROOT_REGION_FRACTION * length
    free_part = np.concatenate([left[~in_root], right[~in_root]])
    root_part = np.concatenate([left[in_root], right[in_root]])
    return float(np.sqrt(np.mean(free_part**2))), float(np.sqrt(np.mean(root_part**2)))


def model_residuals(params, length, half_width, root_xy, frame_data, options, previous_angles):
    # Vrne vse ostanke modela v px: boka, konica, pokritost, gladkost, prosti konec, čas.
    distance_map, contour_xy = frame_data
    knot_angles = knot_angles_from_params(params, options)
    sides, tip = side_residuals(knot_angles, length, half_width, root_xy, distance_map, options)
    cover = np.zeros(0)
    if options.cover_weight > 0:
        curve, angles, _, _ = model_curve(knot_angles, length, root_xy)
        normals = np.column_stack([-np.sin(angles), np.cos(angles)])
        cover = cover_residuals(curve, normals, half_width, contour_xy) * options.cover_weight
    # Druga razlika phi med vozlišči: kaznuje nagle spremembe ukrivljenosti.
    bending = np.diff(knot_angles, n=2) * options.smoothness
    # Prosti konec: zadnji odsek naj bo raven (ista smer v zadnjih dveh vozliščih).
    free_tip = np.array([knot_angles[-1] - knot_angles[-2]]) * FREE_TIP_WEIGHT
    parts = [sides, tip, cover, bending, free_tip]
    if previous_angles is not None and options.temporal_weight > 0:
        parts.append((knot_angles - previous_angles) * options.temporal_weight)
    return np.concatenate(parts)


def numeric_jacobian(residuals, params, step=1e-6):
    # Vrne Jacobijevo matriko (ostanki x parametri) funkcije residuals z odvodom naprej.
    base = residuals(params)
    jacobian = np.zeros((len(base), len(params)))
    for index in range(len(params)):
        shifted = params.copy()
        shifted[index] += step
        jacobian[:, index] = (residuals(shifted) - base) / step
    return jacobian


def tip_sigma_px(result, residuals, length, root_xy, options):
    # Oceni negotovost lege konice (px, 1 sigma) iz Jacobijeve matrike prileganja.
    # J in ostanki brez robustne cenilke soft_l1, sicer je sigma pri slabih posnetkih preoptimistična.
    jacobian = numeric_jacobian(residuals, result.x)
    dof = max(len(result.fun) - len(result.x), 1)
    variance_scale = float(np.sum(result.fun**2)) / dof  # result.fun = ostanki brez cenilke
    try:
        covariance = np.linalg.inv(jacobian.T @ jacobian) * variance_scale
    except np.linalg.LinAlgError:
        return math.nan
    base_tip = model_curve(knot_angles_from_params(result.x, options), length, root_xy)[0][-1]
    tip_jacobian = np.zeros((2, len(result.x)))
    for index in range(len(result.x)):
        shifted = result.x.copy()
        shifted[index] += 1e-4
        tip = model_curve(knot_angles_from_params(shifted, options), length, root_xy)[0][-1]
        tip_jacobian[:, index] = (tip - base_tip) / 1e-4
    tip_covariance = tip_jacobian @ covariance @ tip_jacobian.T
    return float(math.sqrt(max(np.trace(tip_covariance), 0.0)))


def fit_frame(frame_data, root_xy, start_angles, length, half_width, free, options, previous_angles,
              size_limits=None):
    # Prilega model enemu posnetku. free: "none" (L in h dani), "length" (prosta L), "size" (prosti L in h).
    # Vrne (phi v vozliščih, L, h, rms bokov px, sigma konice px); size_limits = (L min, L max, h min, h max).
    if options.clamp_root:
        start = np.array(start_angles[1:], dtype=float)
    else:
        start = np.array(start_angles, dtype=float)
    free_count = len(start)

    def residuals(params):
        # Ostanki za least_squares iz vektorja parametrov.
        if free == "size":
            return model_residuals(params[:free_count], params[free_count], params[free_count + 1],
                                   root_xy, frame_data, options, previous_angles)
        if free == "length":
            return model_residuals(params[:free_count], params[free_count], half_width,
                                   root_xy, frame_data, options, previous_angles)
        return model_residuals(params, length, half_width, root_xy, frame_data, options, previous_angles)

    lower = np.full(len(start), -np.inf)
    upper = np.full(len(start), np.inf)
    if free == "size":
        start = np.concatenate([start, [length, half_width]])
        # Meje za L in h: brez njih se prileganje lahko zruši v kratek trak brez debeline.
        lower = np.concatenate([lower, [size_limits[0], size_limits[2]]])
        upper = np.concatenate([upper, [size_limits[1], size_limits[3]]])
        start = np.clip(start, lower + 1e-6, upper - 1e-6)
    if free == "length":
        start = np.concatenate([start, [length]])
        lower = np.concatenate([lower, [size_limits[0]]])
        upper = np.concatenate([upper, [size_limits[1]]])
        start = np.clip(start, lower + 1e-6, upper - 1e-6)
    result = least_squares(residuals, start, loss="soft_l1", f_scale=ROBUST_SCALE_PX, bounds=(lower, upper))

    angles = knot_angles_from_params(result.x[:free_count], options)
    if free == "size":
        length = result.x[free_count]
        half_width = result.x[free_count + 1]
    if free == "length":
        length = result.x[free_count]
    sides, _ = side_residuals(angles, length, half_width, root_xy, frame_data[0], options)
    rms = float(np.sqrt(np.mean(sides**2)))
    sigma = math.nan
    if free == "none":
        sigma = tip_sigma_px(result, residuals, length, root_xy, options)
    return angles, length, half_width, rms, sigma


def initial_guess(mask, root_xy, options):
    # Začetni približek: vpeta smer v korenu, nato ravno proti najbolj oddaljenemu delu maske.
    rows, cols = np.nonzero(mask)
    distance = np.hypot(cols - root_xy[0], rows - root_xy[1])
    far = np.argmax(distance)
    direction = math.atan2(rows[far] - root_xy[1], cols[far] - root_xy[0])
    angles = np.full(options.knots, direction)
    if options.clamp_root:
        angles[0] = options.clamp_angle
    half_width = float(ndimage.distance_transform_edt(mask).max())
    return angles, float(distance[far]), half_width


def fit_sequence(frame_data_list, order, root_xy, length, half_width, start_angles, free, options, temporal,
                 size_limits=None, length_per_frame=None):
    # Prilega posnetke v danem vrstnem redu; vsak začne iz rešitve prejšnjega.
    # free kot v fit_frame; length_per_frame: dana L za vsak posnetek (sicer ena L za vse).
    frame_count = len(frame_data_list)
    all_angles = np.full((frame_count, options.knots), np.nan)
    lengths = np.full(frame_count, np.nan)
    half_widths = np.full(frame_count, np.nan)
    rms_values = np.full(frame_count, np.nan)
    sigmas = np.full(frame_count, np.nan)
    angles = np.array(start_angles, dtype=float)
    previous = None
    for index in order:
        if frame_data_list[index] is None:
            previous = None
            continue
        frame_length = length
        if length_per_frame is not None:
            frame_length = length_per_frame[index]
        angles, fitted_length, fitted_half_width, rms, sigma = fit_frame(
            frame_data_list[index], root_xy, angles, frame_length, half_width, free, options, previous, size_limits
        )
        all_angles[index] = angles
        lengths[index] = fitted_length
        half_widths[index] = fitted_half_width
        rms_values[index] = rms
        sigmas[index] = sigma
        # Naslednji posnetek začne iz te rešitve (tudi L in h, če sta prosta).
        if free != "none":
            length = fitted_length
            half_width = fitted_half_width
        if temporal:
            previous = angles
    return all_angles, lengths, half_widths, rms_values, sigmas


def fit_angles(frame_data_list, root_xy, length, half_width, start_angles, options, length_per_frame=None):
    # Prilega samo obliko (L in h dana) naprej v času, s časovnim členom še nazaj in povpreči.
    # Vrne (phi (T, K), rms bokov, sigma konice).
    frame_count = len(frame_data_list)
    forward = list(range(frame_count))
    use_time = options.temporal_weight > 0
    angles_fwd, _, _, rms_fwd, sigma_fwd = fit_sequence(
        frame_data_list, forward, root_xy, length, half_width, start_angles, "none", options, use_time,
        length_per_frame=length_per_frame
    )
    if not use_time:
        return angles_fwd, rms_fwd, sigma_fwd
    # Nazaj v času: začnemo z zadnjim veljavnim posnetkom prehoda naprej.
    backward = forward[::-1]
    last_valid = [index for index in backward if not np.isnan(angles_fwd[index, 0])][0]
    angles_bwd, _, _, rms_bwd, sigma_bwd = fit_sequence(
        frame_data_list, backward, root_xy, length, half_width, angles_fwd[last_valid], "none", options, True,
        length_per_frame=length_per_frame
    )
    # Povprečje obeh smeri izniči zamik, ki ga ima vsaka smer sama.
    angles = 0.5 * (angles_fwd + angles_bwd)
    rms_values = 0.5 * (rms_fwd + rms_bwd)
    sigmas = 0.5 * (sigma_fwd + sigma_bwd)
    return angles, rms_values, sigmas


def tip_jump_frames(tip_angles_deg, window, limit_deg):
    # Vrne tabelo True/False: kot konice odstopa od mediane okna `window` posnetkov za več kot limit_deg.
    count = len(tip_angles_deg)
    jumps = np.zeros(count, dtype=bool)
    half = window // 2
    for index in range(count):
        value = tip_angles_deg[index]
        if np.isnan(value):
            continue
        start = max(0, index - half)
        end = min(count, index + half + 1)
        neighbour_median = np.nanmedian(tip_angles_deg[start:end])
        if abs(value - neighbour_median) > limit_deg:
            jumps[index] = True
    return jumps


def smooth_series(values, window):
    # Zgladi 1D vrsto po času (Savitzky-Golay, red 2), vsak kos brez NaN posebej; kratki kosi ostanejo.
    smooth = values.copy()
    if window < 3:
        return smooth
    for start, end in valid_runs(~np.isnan(values)):
        if end - start < window:
            continue
        smooth[start:end] = savgol_filter(values[start:end], window, 2)
    return smooth


def fit_session(frame_data_list, root_xy, first_mask, options, size_frames=None, size_mask=None):
    # Celotno prileganje seje: 1. prehod L, h iz pokončnih posnetkov, 2. oblika s fiksno L; pri "free" še
    # 3. prosta L na posnetek in 4. oblika z zglajeno L(t). Vrne slovar: phi (T, K), L, h, rms, sigma, L(t).
    frame_count = len(frame_data_list)
    forward = list(range(frame_count))
    if size_frames is None or len(size_frames) == 0:
        size_frames = forward
        size_mask = first_mask
    size_angles, size_length, size_half_width = initial_guess(size_mask, root_xy, options)

    # Meje prvega prehoda glede na začetni približek (L = razdalja do najbolj oddaljenega piksla maske).
    size_limits = (0.8 * size_length, 1.3 * size_length, 0.5 * size_half_width, 1.5 * size_half_width)
    _, lengths, half_widths, _, _ = fit_sequence(
        frame_data_list, size_frames, root_xy, size_length, size_half_width, size_angles, "size", options, False,
        size_limits
    )
    length = float(np.nanmedian(lengths))
    half_width = float(np.nanmedian(half_widths))

    # Drugi prehod začne iz ravnega približka na prvem posnetku seje; L in h ostaneta fiksni.
    start_angles, _, _ = initial_guess(first_mask, root_xy, options)
    angles, rms_values, sigmas = fit_angles(frame_data_list, root_xy, length, half_width, start_angles, options)

    frame_lengths = np.full(frame_count, length)
    free_lengths = np.full(frame_count, np.nan)
    if options.length_mode == "free":
        # Tretji prehod: L prosta na vsakem posnetku (h ostane), v mejah ±FREE_LENGTH_LIMIT.
        limits = (length * (1 - FREE_LENGTH_LIMIT), length * (1 + FREE_LENGTH_LIMIT), half_width, half_width)
        _, free_lengths, _, _, _ = fit_sequence(
            frame_data_list, forward, root_xy, length, half_width, start_angles, "length", options, False, limits
        )
        # L(t) zgladimo v času; posnetki brez maske dobijo L iz pokončnih posnetkov.
        frame_lengths = smooth_series(free_lengths, LENGTH_SMOOTH_WINDOW)
        frame_lengths = np.where(np.isnan(frame_lengths), length, frame_lengths)
        # Četrti prehod: oblika z zglajeno L(t).
        angles, rms_values, sigmas = fit_angles(frame_data_list, root_xy, length, half_width, start_angles,
                                                options, length_per_frame=frame_lengths)
    return {
        "angles": angles,
        "length": length,
        "half_width": half_width,
        "rms": rms_values,
        "sigma": sigmas,
        "lengths_pass1": lengths,
        "half_widths_pass1": half_widths,
        "frame_lengths": frame_lengths,
        "free_lengths_raw": free_lengths,
    }


def valid_runs(valid):
    # Vrne seznam (začetek, konec) neprekinjenih kosov True v tabeli valid (konec ni vključen).
    runs = []
    start = None
    for index, is_valid in enumerate(valid):
        if is_valid and start is None:
            start = index
        if not is_valid and start is not None:
            runs.append((start, index))
            start = None
    if start is not None:
        runs.append((start, len(valid)))
    return runs


def smooth_in_time(all_angles, window):
    # Zgladi phi v vsakem vozlišču po času (Savitzky-Golay, red 2). window < 3 pomeni brez glajenja.
    # Vsak kos veljavnih posnetkov posebej, da se NaN praznega posnetka ne razširi naprej.
    smooth = all_angles.copy()
    if window < 3:
        return smooth
    valid = ~np.isnan(all_angles[:, 0])
    for start, end in valid_runs(valid):
        if end - start < window:
            continue
        unwrapped = np.unwrap(all_angles[start:end], axis=0)  # unwrap: brez skokov čez ±pi
        smooth[start:end] = savgol_filter(unwrapped, window, 2, axis=0)
    return smooth


def lab_angles(image_angles, calibration):
    # Pretvori smeri phi (rad, slika: y dol) v kote theta glede na tla (rad, y gor, CCW zrcaljeno).
    direction_x = np.cos(image_angles)
    direction_y = -np.sin(image_angles)  # y slike kaže dol
    floor = calibration["floor_angle_rad"]
    rotated_x = direction_x * math.cos(floor) - direction_y * math.sin(floor)
    rotated_y = direction_x * math.sin(floor) + direction_y * math.cos(floor)
    if calibration["mirror_x"]:
        rotated_x = -rotated_x
    # unwrap: kot zvezen vzdolž loka (brez skoka čez ±pi).
    return np.unwrap(np.arctan2(rotated_y, rotated_x))


def curvature_sign(calibration):
    # Predznak, s katerim dphi/ds slike postane dtheta/ds v laboratorijskih koordinatah.
    sign = -1.0  # obrat osi y
    if calibration["mirror_x"]:
        sign = -sign
    return sign


def contact_end(line_px, half_width, calibration):
    # Vrne lok (px) konca stika s tlemi: najbolj oddaljena točka od korena, ki je še na tleh.
    # Višina pravokotno na tla, prvih 20 % dolžine izpuščenih; nan, če se lamela tal ne dotika.
    height_above_root = px_to_mm(line_px, calibration)[:, 1] * calibration["px_per_mm"]
    on_floor = height_above_root <= half_width + CONTACT_TOLERANCE_PX
    steps = np.hypot(np.diff(line_px[:, 0]), np.diff(line_px[:, 1]))
    arc = np.concatenate([[0.0], np.cumsum(steps)])
    # Prvih nekaj točk je vedno blizu tal (koren); stik iščemo od 20 % dolžine naprej.
    candidates = np.nonzero(on_floor & (arc > 0.2 * arc[-1]))[0]
    if len(candidates) == 0:
        return math.nan
    return float(arc[candidates.max()])


def main():
    # Prilega model v2 vsem posnetkom seje in zapiše centerlines_<tag>.npz, frames_<tag>.csv.
    parser = argparse.ArgumentParser(description="Strip model fit (v2) -> centerlines_fit2.npz, frames_fit2.csv")
    parser.add_argument("session", nargs="?", help="session name (default: selected session)")
    parser.add_argument("--points", type=int, default=50, help="output points along the centerline")
    parser.add_argument("--knots", type=int, default=8)
    parser.add_argument("--smoothness", type=float, default=8.0)
    parser.add_argument("--temporal-weight", type=float, default=0.0, help="0 = no temporal term in the fit")
    parser.add_argument("--time-window", type=int, default=5, help="Savitzky-Golay window after the fit, 1 = none")
    parser.add_argument("--free-root-tangent", action="store_true", help="do not clamp the root tangent")
    parser.add_argument("--root", choices=["base", "calibration"], default="base")
    parser.add_argument("--ignore-root", type=float, default=0.0)
    parser.add_argument("--root-outside-weight", type=float, default=1.0)
    parser.add_argument("--cover-weight", type=float, default=1.0, help="0 = no coverage residual")
    parser.add_argument("--tag", default="fit2", help="outputs: <session>_centerlines_<tag>.npz, <session>_frames_<tag>.csv")
    parser.add_argument("--length", choices=["free", "fixed"], default=LENGTH_MODE,
                        help=f"free: L fitted per frame (smoothed), fixed: one L per session (default {LENGTH_MODE})")
    args = parser.parse_args()
    session = common.short_name(args.session)
    started = time.time()

    options = FitOptions()
    options.knots = args.knots
    options.smoothness = args.smoothness
    options.clamp_root = not args.free_root_tangent
    options.ignore_root = args.ignore_root
    options.root_outside_weight = args.root_outside_weight
    options.temporal_weight = args.temporal_weight
    options.cover_weight = args.cover_weight
    options.length_mode = args.length

    calibration = json.loads(common.session_file(session, "calibration.json").read_text(encoding="utf-8"))
    options.clamp_angle = calibration["floor_angle_rad"] - math.pi / 2  # pravokotno na tla, navzgor
    sam2 = np.load(common.session_file(session, "sam2_labels.npz"))
    labels = sam2["labels"]
    first_frame = int(sam2["first_frame"])
    frame_count = len(labels)

    with common.MemoryGuard():
        masks = []
        for index in range(frame_count):
            masks.append(clean_mask(labels[index] == EDGE_LABEL))
        base_root, base_half_width, vertical_count = find_base_root(masks)

        root_source = "calibration_json"
        root_xy = calibration["root_xy_px"]
        if args.root == "base":
            if base_root is None:
                raise SystemExit("No near-vertical frames to find the root; use --root calibration "
                                 "(root from calibration.json, e.g. from `root` clicks).")
            root_xy = base_root
            root_source = f"base_of_standing_strip ({vertical_count} frames)"

        # Kalibracija v2: enaka kot v1, le koren je drug. Zapišemo jo posebej (v1 ostane).
        calibration2 = dict(calibration)
        calibration2["root_xy_px"] = root_xy
        calibration2["root_source"] = root_source
        calibration2["root_v1_xy_px"] = calibration["root_xy_px"]
        calibration2["base_half_width_px"] = base_half_width
        calibration2_path = common.session_file(session, f"calibration_{args.tag}.json")
        calibration2_path.write_text(json.dumps(calibration2, indent=1), encoding="utf-8")

        frame_data_list = []
        first_mask = None
        size_frames = []  # skoraj pokončni posnetki: iz njih L in h
        size_mask = None
        for index, mask in enumerate(masks):
            if mask is None:
                frame_data_list.append(None)
                continue
            if first_mask is None:
                first_mask = mask
            if is_near_vertical(mask):
                size_frames.append(index)
                if size_mask is None:
                    size_mask = mask
            frame_data_list.append((signed_distance(mask).astype(np.float32), mask_contour_points(mask)))
        del masks

        fit = fit_session(frame_data_list, root_xy, first_mask, options, size_frames, size_mask)

    length = fit["length"]  # L iz pokončnih posnetkov (referenca)
    frame_lengths = fit["frame_lengths"]  # L na posnetek (pri "fixed" povsod enaka length)
    half_width = fit["half_width"]
    smooth_angles = smooth_in_time(fit["angles"], args.time_window)
    px_per_mm = calibration["px_per_mm"]

    # Izhodne točke: args.points enakomerno po loku, kot in ukrivljenost iz zlepka phi(s).
    arc_reference = np.linspace(0, length, args.points)
    arc_per_frame = np.full((frame_count, args.points), np.nan)
    lines_px = np.full((frame_count, args.points, 2), np.nan)
    lines_mm = np.full_like(lines_px, np.nan)
    theta = np.full((frame_count, args.points), np.nan)
    kappa = np.full((frame_count, args.points), np.nan)
    contact_s = np.full(frame_count, np.nan)
    root_bend = np.full(frame_count, np.nan)
    free_rms = np.full(frame_count, np.nan)  # odstopanje bokov na prostem delu (za QC)
    root_rms = np.full(frame_count, np.nan)  # odstopanje bokov v korenskem delu
    for index in range(frame_count):
        if np.isnan(smooth_angles[index, 0]):
            continue
        frame_length = frame_lengths[index]
        arc_out = np.linspace(0, frame_length, args.points)
        arc_per_frame[index] = arc_out
        curve, _, arc, angle_curve = model_curve(smooth_angles[index], frame_length, root_xy)
        free_rms[index], root_rms[index] = side_rms_parts(
            smooth_angles[index], frame_length, half_width, root_xy, frame_data_list[index][0]
        )
        x_values = np.interp(arc_out, arc, curve[:, 0])
        y_values = np.interp(arc_out, arc, curve[:, 1])
        lines_px[index] = np.column_stack([x_values, y_values])
        lines_mm[index] = px_to_mm(lines_px[index], calibration2)
        theta[index] = lab_angles(angle_curve(arc_out), calibration2)
        # angle_curve(s, 1) = prvi odvod zlepka dphi/ds (rad/px), v rad/mm z merilom.
        kappa[index] = curvature_sign(calibration2) * angle_curve(arc_out, 1) * px_per_mm
        contact_s[index] = contact_end(lines_px[index], half_width, calibration2)
        root_part = arc_out <= ROOT_REGION_FRACTION * frame_length
        root_bend[index] = math.degrees(np.ptp(theta[index, root_part]))  # ptp = največja minus najmanjša

    tip_jump = tip_jump_frames(np.degrees(theta[:, -1]), TIP_JUMP_WINDOW, TIP_JUMP_QC_DEG)

    frame_numbers = first_frame + np.arange(frame_count)
    time_s = frame_numbers * calibration["seconds_per_frame"]
    npz_path = common.session_file(session, f"centerlines_{args.tag}.npz")
    np.savez_compressed(
        npz_path,
        frame=frame_numbers,
        t_s=time_s,
        s_mm=arc_reference / px_per_mm,  # lok pri referenčni L (pri "free" glej s_t_mm)
        s_t_mm=arc_per_frame / px_per_mm,  # lok vsakega posnetka (T, točke)
        L_t_mm=frame_lengths / px_per_mm,  # L na posnetek (zglajena)
        L_free_raw_mm=fit["free_lengths_raw"] / px_per_mm,  # prosta L pred glajenjem (nan pri "fixed")
        length_mode=args.length,
        xy_px=lines_px,
        xy_mm=lines_mm,
        theta_rad=theta,
        kappa_per_mm=kappa,
        knot_angles_raw=fit["angles"],
        knot_angles_smooth=smooth_angles,
        L_mm=length / px_per_mm,
        half_width_mm=half_width / px_per_mm,
        fit_rms_px=free_rms,
        root_rms_px=root_rms,
        tip_sigma_px=fit["sigma"],
        contact_end_s_mm=contact_s / px_per_mm,
        root_bend_deg=root_bend,
        L_pass1_mm=fit["lengths_pass1"] / px_per_mm,
        half_width_pass1_mm=fit["half_widths_pass1"] / px_per_mm,
        root_xy_px=np.array(root_xy),
        options=json.dumps(vars(options)),
    )

    csv_path = common.session_file(session, f"frames_{args.tag}.csv")
    columns = [
        "frame", "t_ms", "tip_x_mm", "tip_y_mm", "tip_x_px", "tip_y_px", "tip_sigma_px",
        "theta_chord_deg", "theta_tip_deg", "kappa_max_per_mm", "contact_end_s_mm", "root_bend_deg",
        "length_mm", "fit_rms_px", "root_rms_px", "qc_ok", "qc_note",
    ]
    flagged = 0
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for index in range(frame_count):
            if np.isnan(smooth_angles[index, 0]):
                writer.writerow([frame_numbers[index], f"{time_s[index] * 1000:.4f}"] + [""] * 13 + [0, "no_mask"])
                flagged += 1
                continue
            tip_mm = lines_mm[index, -1]
            notes = []
            if free_rms[index] > QC_RMS_PX:
                notes.append("poor_fit")
            if root_bend[index] > ROOT_BEND_QC_DEG:
                notes.append("root_region_estimated")  # opozorilo, posnetek ostane veljaven
            if tip_jump[index]:
                notes.append("tip_jump")  # kot konice skoči glede na sosede: kot konice ni zanesljiv
            qc_ok = int("poor_fit" not in notes and "tip_jump" not in notes)
            if qc_ok == 0:
                flagged += 1
            writer.writerow([
                frame_numbers[index],
                f"{time_s[index] * 1000:.4f}",
                f"{tip_mm[0]:.4f}", f"{tip_mm[1]:.4f}",
                f"{lines_px[index, -1, 0]:.2f}", f"{lines_px[index, -1, 1]:.2f}",
                f"{fit['sigma'][index]:.3f}",
                f"{math.degrees(math.atan2(tip_mm[1], tip_mm[0])):.2f}",
                f"{math.degrees(theta[index, -1]):.2f}",
                f"{np.max(np.abs(kappa[index])):.3f}",
                f"{contact_s[index] / px_per_mm:.4f}",
                f"{root_bend[index]:.1f}",
                f"{frame_lengths[index] / px_per_mm:.4f}",
                f"{free_rms[index]:.2f}",
                f"{root_rms[index]:.2f}",
                qc_ok,
                ";".join(notes),
            ])

    print(f"{session}: {frame_count} frames, {options.knots} knots, smoothness {options.smoothness}, "
          f"temporal weight {options.temporal_weight}, SG window {args.time_window}, "
          f"clamped root tangent {options.clamp_root}")
    print(f"root: ({root_xy[0]:.1f}, {root_xy[1]:.1f}) px [{root_source}], calibration.json: "
          f"({calibration['root_xy_px'][0]:.1f}, {calibration['root_xy_px'][1]:.1f})")
    print(f"L = {length / px_per_mm:.3f} mm ({length:.1f} px), thickness 2h = "
          f"{2 * half_width / px_per_mm:.3f} mm ({2 * half_width:.1f} px)")
    if args.length == "free":
        relative = (frame_lengths / length - 1) * 100
        print(f"length mode free: L(t) {np.nanmin(frame_lengths) / px_per_mm:.3f} to "
              f"{np.nanmax(frame_lengths) / px_per_mm:.3f} mm ({np.nanmin(relative):+.1f} to "
              f"{np.nanmax(relative):+.1f} % of L), limit ±{FREE_LENGTH_LIMIT * 100:.0f} %")
    else:
        print("length mode fixed: one L for the whole session")
    jump_frames = []
    for index in range(frame_count):
        if tip_jump[index]:
            jump_frames.append(int(frame_numbers[index]))
    if len(jump_frames) > 0:
        print(f"  tip_jump (tip angle more than {TIP_JUMP_QC_DEG:.0f}° from its neighbours) on frames {jump_frames}")
    print(f"sides vs mask edge (free part): median {np.nanmedian(free_rms):.2f} px, "
          f"max {np.nanmax(free_rms):.2f} px; root part median {np.nanmedian(root_rms):.2f} px; "
          f"tip sigma median {np.nanmedian(fit['sigma']):.2f} px")
    print(f"QC: {flagged} frames flagged (qc_ok = 0); root part estimated on "
          f"{int(np.sum(root_bend > ROOT_BEND_QC_DEG))} frames")
    print(f"-> {npz_path}, {csv_path} ({time.time() - started:.0f} s)")
    poor_frames = []
    for index in range(frame_count):
        if free_rms[index] > QC_RMS_PX or np.isnan(fit["rms"][index]):
            poor_frames.append(int(frame_numbers[index]))
    if len(poor_frames) > 0:
        print(f"  qc_ok = 0 on frames {poor_frames} (poor_fit: sides more than {QC_RMS_PX} px from the "
              f"mask edge, or no_mask); see qc_note in {csv_path.name}")
    if flagged > 0.05 * frame_count:
        print(f"WARNING: more than 5 % of frames do not fit. Check the masks: "
              f"python scripts/check_masks.py {session} and the overlay GIF.")
    print(f"Next: python scripts/overlay.py {session} --tag {args.tag}")


if __name__ == "__main__":
    main()
