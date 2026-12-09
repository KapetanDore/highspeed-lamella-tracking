"""Test cele verige na umetnih sejah z znano obliko (tudi za GitHub Actions na Windows).

Uporaba:
    python tests/run_pipeline_test.py [--work tests/_work] [--skip-sam2]

1. Ustvari sejo syn_CCW_A (120 posnetkov, CCW) in syn_CW_B (120 posnetkov, CW, drug izrez kamere).
   Gibanje je dovolj počasno, da je IoU sosednjih posnetkov > 0,7 (kot pri pravih posnetkih).
2. A: izvoz, gibanje, prave maske kot sam2_labels.npz, check_masks (mora biti V REDU, pokvarjene
   maske morajo pasti), calibrate, refine2, overlay. Primerja koren, zrcaljenje, L in konico z resnico.
3. B (brez --skip-sam2): paket referenc iz A (make_reference.py), run_sam2_ref.py z njim
   (zrcaljenje, premik referenc, razpon iz motion.json), nato isto kot pri A. Maske SAM 2 primerja z resnico (IoU).
Skripte tečejo brez vprašanj (STRAIGHTAIR_NONINTERACTIVE=1, privzeti odgovori).

Vsi izhodi so v --work (STRAIGHTAIR_DATA in STRAIGHTAIR_ANALYSIS), analysis/ projekta ostane nedotaknjen.
Izhodna koda 0 = vse preverbe uspele.
"""

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# Windows: izpis v cev (GitHub Actions) sicer uporabi cp1252, ki nima č, š, ž (UnicodeEncodeError).
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

PROJECT = Path(__file__).resolve().parent.parent
SCRIPTS = PROJECT / "scripts"

# Meje preverb v px (umetna seja, model iste družine oblik kot resnica).
ROOT_TOLERANCE_PX = 1.5
LENGTH_TOLERANCE = 0.03  # relativno
TIP_MEDIAN_PX = {"truth": 1.5, "sam2": 3.0}
TIP_MAX_PX = {"truth": 5.0, "sam2": 10.0}
MIN_IOU_SAM2 = 0.85


class Checks:
    """Zbira rezultate preverb in jih izpisuje sproti."""

    def __init__(self):
        self.failed = []

    def check(self, name, passed, detail):
        """Zapiše eno preverbo: PASS ali FAIL z opisom."""
        status = "PASS"
        if not passed:
            status = "FAIL"
            self.failed.append(name)
        print(f"[{status}] {name}: {detail}", flush=True)


def run_script(script, arguments, environment, allowed_codes=(0,)):
    """Požene scripts/<script> z danim okoljem, izpiše izhod in vrne izhodno kodo.

    Sproži RuntimeError, če koda ni med allowed_codes.
    """
    command = [sys.executable, str(SCRIPTS / script)] + [str(argument) for argument in arguments]
    print(f"\n$ {script} {' '.join(str(argument) for argument in arguments)}", flush=True)
    started = time.time()
    # stdin=DEVNULL: skripte ne vprašajo ničesar (vzamejo privzete odgovore).
    result = subprocess.run(command, env=environment, capture_output=True, text=True, encoding="utf-8",
                            errors="replace", stdin=subprocess.DEVNULL)
    print(result.stdout.rstrip())
    if result.returncode not in allowed_codes:
        print(result.stderr.rstrip())
        raise RuntimeError(f"{script} exited with {result.returncode}")
    print(f"({time.time() - started:.0f} s, exit {result.returncode})", flush=True)
    return result.returncode


def make_session(work, name, extra_arguments):
    """Ustvari umetno sejo z make_synthetic_session.py in vrne njeno resnico (npz)."""
    command = [sys.executable, str(PROJECT / "tests" / "make_synthetic_session.py"), str(work / "data"), name]
    subprocess.run(command + extra_arguments, check=True)
    return np.load(work / "data" / f"{name}_truth.npz")


def write_labels(path, labels):
    """Zapiše oznake v obliki sam2_labels.npz (kot run_sam2.py)."""
    np.savez_compressed(path, labels=labels, first_frame=0, objects=json.dumps({1: "edge", 2: "face"}),
                        model="truth")


def tip_errors(analysis, name, truth):
    """Vrne razdalje (px) med konico modela (frames_fit2.csv) in pravo konico za vse posnetke s qc_ok=1."""
    errors = []
    with open(analysis / name / "frames_fit2.csv", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["qc_ok"] != "1":
                continue
            frame = int(row["frame"])
            true_tip = truth["tip_xy_px"][frame]
            errors.append(math.hypot(float(row["tip_x_px"]) - true_tip[0], float(row["tip_y_px"]) - true_tip[1]))
    return np.array(errors)


def check_fit(checks, analysis, name, truth, kind):
    """Preveri calibrate in refine2 seje proti resnici: koren, zrcaljenje, L, konica."""
    calibration = json.loads((analysis / name / "calibration.json").read_text(encoding="utf-8"))
    root_error = math.dist(calibration["root_xy_px"], truth["root_xy_px"])
    checks.check(f"{name} root", root_error <= ROOT_TOLERANCE_PX,
                 f"{calibration['root_xy_px']} vs truth {list(truth['root_xy_px'])}, {root_error:.2f} px")
    checks.check(f"{name} mirror", calibration["mirror_x"] == bool(truth["mirror_x"]),
                 f"{calibration['mirror_x']} [{calibration['mirror_source']}]")

    centerlines = np.load(analysis / name / "centerlines_fit2.npz")
    length_px = float(centerlines["L_mm"]) * calibration["px_per_mm"]
    length_error = abs(length_px - float(truth["length_px"])) / float(truth["length_px"])
    checks.check(f"{name} L", length_error <= LENGTH_TOLERANCE,
                 f"{length_px:.1f} px vs truth {float(truth['length_px']):.1f} ({length_error:.1%})")

    errors = tip_errors(analysis, name, truth)
    frame_count = len(np.load(analysis / name / "sam2_labels.npz")["labels"])
    checks.check(f"{name} qc_ok frames", len(errors) >= 0.9 * frame_count, f"{len(errors)} of {frame_count}")
    checks.check(f"{name} tip error", np.median(errors) <= TIP_MEDIAN_PX[kind] and errors.max() <= TIP_MAX_PX[kind],
                 f"median {np.median(errors):.2f} px, max {errors.max():.2f} px "
                 f"(limits {TIP_MEDIAN_PX[kind]}, {TIP_MAX_PX[kind]})")


def mask_iou(labels, truth_labels):
    """Vrne IoU maske roba (oznaka 1) za vsak posnetek."""
    values = []
    for predicted, true in zip(labels, truth_labels):
        predicted_edge = predicted == 1
        true_edge = true == 1
        values.append((predicted_edge & true_edge).sum() / (predicted_edge | true_edge).sum())
    return np.array(values)


def main():
    """Pripravi umetne seje, požene verigo in izpiše povzetek preverb."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", default=str(PROJECT / "tests" / "_work"))
    parser.add_argument("--skip-sam2", action="store_true", help="brez SAM 2 (seja B)")
    args = parser.parse_args()

    work = Path(args.work).resolve()
    if work.exists():
        shutil.rmtree(work)
    analysis = work / "analysis"
    environment = dict(os.environ)
    environment["STRAIGHTAIR_DATA"] = str(work / "data")
    environment["STRAIGHTAIR_ANALYSIS"] = str(analysis)
    environment["PYTHONIOENCODING"] = "utf-8"
    environment["STRAIGHTAIR_NONINTERACTIVE"] = "1"
    checks = Checks()
    started = time.time()

    # Seja A: prave maske namesto SAM 2.
    truth_a = make_session(work, "syn_CCW_A", ["--direction", "CCW", "--frames", "120"])
    run_script("export_frames.py", ["syn_CCW_A"], environment)
    jpg_count = len(list((analysis / "syn_CCW_A" / "jpg").glob("*.jpg")))
    checks.check("syn_CCW_A export", jpg_count == len(truth_a["labels"]), f"{jpg_count} jpg")
    run_script("find_motion.py", ["syn_CCW_A"], environment)
    write_labels(analysis / "syn_CCW_A" / "sam2_labels.npz", truth_a["labels"])

    code = run_script("check_masks.py", ["syn_CCW_A"], environment, allowed_codes=(0, 2))
    checks.check("syn_CCW_A check_masks on true masks", code == 0, f"exit {code}")

    # Pokvarjene maske: 4 prazni posnetki, 3 posnetki z odrezanim vrhom. Preverba mora pasti.
    broken = truth_a["labels"].copy()
    broken[[10, 60, 61, 100]] = 0
    broken[[40, 80, 90], :120, :] = 0
    write_labels(analysis / "syn_CCW_A" / "sam2_labels_broken.npz", broken)
    code = run_script("check_masks.py", ["syn_CCW_A", "--file", "sam2_labels_broken.npz"], environment,
                      allowed_codes=(0, 2))
    checks.check("syn_CCW_A check_masks on broken masks", code == 2, f"exit {code}")

    run_script("calibrate.py", ["syn_CCW_A"], environment)
    run_script("refine2.py", ["syn_CCW_A"], environment)
    check_fit(checks, analysis, "syn_CCW_A", truth_a, "truth")

    run_script("overlay.py", ["syn_CCW_A", "--tag", "fit2", "--gif-width", "480"], environment)
    for file_name in ["overlay_fit2.mp4", "overlay_fit2.gif"]:
        path = analysis / "syn_CCW_A" / file_name
        size = 0
        if path.exists():
            size = path.stat().st_size
        checks.check(f"syn_CCW_A {file_name}", size > 10_000, f"{size} bytes")

    # Seja B: SAM 2 brez klikov, A kot referenca (zrcaljenje CCW -> CW, drug izrez).
    if not args.skip_sam2:
        truth_b = make_session(work, "syn_CW_B", ["--direction", "CW", "--frames", "120", "--width", "350",
                                                  "--root-x", "70", "--seed", "1"])
        run_script("export_frames.py", ["syn_CW_B"], environment)
        run_script("find_motion.py", ["syn_CW_B"], environment)
        run_script("configure.py", ["--status"], environment)
        # Paket referenc iz A, kot ga kolega dobi za CCW_snap1.
        bundle = work / "reference_syn_CCW_A.npz"
        run_script("make_reference.py", ["syn_CCW_A", "--frames", "5", "45", "115", "--note", "synthetic test",
                                         "--out", bundle], environment)
        run_script("make_reference.py", ["--list"], environment)
        checks.check("reference bundle", bundle.exists() and bundle.with_suffix(".png").exists(), str(bundle))
        run_script("run_sam2_ref.py", ["syn_CW_B", "--ref", bundle, "--pause", "0"], environment)
        labels_file = np.load(analysis / "syn_CW_B" / "sam2_labels.npz")
        labels_b = labels_file["labels"]
        first_b = int(labels_file["first_frame"])  # razpon iz motion.json (find_motion.py)
        checks.check("syn_CW_B frame range", len(labels_b) >= 60, f"frames {first_b}-{first_b + len(labels_b) - 1}")
        iou = mask_iou(labels_b, truth_b["labels"][first_b:first_b + len(labels_b)])
        checks.check("syn_CW_B SAM 2 IoU vs truth", iou.min() >= MIN_IOU_SAM2,
                     f"min {iou.min():.3f}, median {np.median(iou):.3f} (limit {MIN_IOU_SAM2})")
        code = run_script("check_masks.py", ["syn_CW_B"], environment, allowed_codes=(0, 2))
        checks.check("syn_CW_B check_masks", code == 0, f"exit {code}")
        run_script("calibrate.py", ["syn_CW_B"], environment)
        run_script("refine2.py", ["syn_CW_B"], environment)
        check_fit(checks, analysis, "syn_CW_B", truth_b, "sam2")

    print(f"\n{len(checks.failed)} failed checks, {time.time() - started:.0f} s")
    if len(checks.failed) > 0:
        print("failed: " + ", ".join(checks.failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
