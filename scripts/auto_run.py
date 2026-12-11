"""Process sessions in a dataset through mask QC, calibration, fitting, and overlay video."""

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile, TemporaryDirectory

import common


def save_report(path, rows):
    with NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="",
                            dir=path.parent, delete=False) as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temporary = Path(handle.name)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def run_step(script, session, options, log, accepted=(0,)):
    print(f"  {script}", flush=True)
    command = [sys.executable, "-u", str(common.ROOT / "scripts" / script), str(session), *options]
    print(f"\n{script} {session} {options}", file=log, flush=True)
    result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode not in accepted:
        raise RuntimeError(f"{script} failed (exit {result.returncode})")
    return result.returncode


def snapshot_reference(ref, directory):
    # Uporabi isti privzeti paket kot run_sam2_ref.py v neinteraktivnem načinu.
    from make_reference import choose_reference, load_reference, reference_bundle_path

    source = ref if ref is not None else str(choose_reference(interactive=False))
    if source.endswith(".npz"):
        path = reference_bundle_path(source).resolve()
        snapshot = directory / path.name
        shutil.copyfile(path, snapshot)
        return str(snapshot), str(path)

    import numpy as np

    reference = load_reference(source, None)
    snapshot = directory / f"{reference['name']}.npz"
    np.savez_compressed(snapshot, **reference)
    return str(snapshot), source


def process_session(session, args, row, flags, log):
    def run(script, *options, accepted=(0,)):
        row["last_step"] = script
        return run_step(script, session, options, log, accepted)

    def read_json(name):
        return json.loads(common.session_file(str(session), name).read_text(encoding="utf-8"))

    row["last_step"] = "validate JPEG directory"
    expected = {f"{index:05d}.jpg" for index, _ in enumerate(common.frame_files(str(session)))}
    existing = {path.name for path in common.jpg_files(str(session))}
    if existing - expected:
        raise RuntimeError("The jpg folder has frames outside the current TIFF sequence. "
                           "Move the old jpg folder aside before re-exporting.")

    run("export_frames.py")
    run("find_motion.py")
    if read_json("motion.json")["first"] is None:
        flags.append("no motion detected")

    if args.overwrite or not common.session_file(str(session), "sam2_labels.npz").is_file():
        row["last_step"] = "run_sam2_ref.py"
        if args.reference_error:
            raise RuntimeError(args.reference_error)
        options = ["--model", args.model, "--ref", args.ref]
        if args.overwrite:
            options.append("--overwrite")
        run("run_sam2_ref.py", *options)
    else:
        print("  Reusing existing masks", flush=True)

    mask_code = run("check_masks.py", accepted=(0, 2))
    mask_qc = read_json("mask_qc.json")
    if mask_qc["ok"] != (mask_code == 0):
        raise RuntimeError("Mask QC report and exit code disagree")
    row["mask_flagged_frames"] = mask_qc["flagged"]
    if not mask_qc["has_root"]:
        flags.append("no standing root found in masks")
    if mask_code == 2:
        raise RuntimeError("Mask QC exceeded its threshold; stopped before calibration")
    if mask_qc["flagged"]:
        flags.append("mask QC flagged frames")

    calibration_options = []
    if args.fps is not None:
        calibration_options.extend(["--fps", str(args.fps)])
    skip_frame = args.skip_frame
    session_type = re.search(r"(?<![a-z])(snap|sweep)(?![a-z])", row["session"], re.IGNORECASE)
    if session_type:
        intervals = {"snap": args.snap_skip_frame, "sweep": args.sweep_skip_frame}
        override = intervals[session_type.group().lower()]
        if override is not None:
            skip_frame = override
    if skip_frame is not None:
        calibration_options.extend(["--skip-frame", str(skip_frame)])
    if args.scale is not None:
        calibration_options.extend(["--px-per-mm", str(args.scale)])
    run("calibrate.py", *calibration_options)
    if read_json("calibration.json").get("px_per_mm_source") == "approximate_from_memory":
        flags.append("approximate scale")

    run("refine2.py")
    fit_csv = common.session_file(str(session), "frames_fit2.csv")
    with fit_csv.open(newline="", encoding="utf-8") as handle:
        row["fit_flagged_frames"] = sum(frame["qc_ok"] == "0" for frame in csv.DictReader(handle))
    if row["fit_flagged_frames"]:
        flags.append("fit QC flagged frames")
    run("overlay.py", "--tag", "fit2")


def choose_sessions(sessions, dataset):
    print(f"Sessions in {dataset}")
    choices = {str(number): name for number, (name, _) in enumerate(sessions, 1)}
    for number, name in choices.items():
        print(f"{number:>3}  {name}")

    while True:
        answer = common.read_answer("Session numbers (spaces or commas, Enter for all): ")
        if not answer:
            return None
        numbers = answer.replace(",", " ").split()
        if numbers and all(number in choices for number in numbers):
            return [choices[number] for number in numbers]
        print(f"Enter session numbers from 1 to {len(choices)}, or press Enter for all.")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Leave out --sessions in a terminal to select sessions by number.",
    )
    parser.add_argument("--dataset", help="named dataset (default: the active dataset)")
    parser.add_argument("--sessions", nargs="+", metavar="SESSION",
                        help="session names from configure.py --status (default: all sessions)")
    parser.add_argument("--ref", help="reference for new SAM 2 masks (default: the usual reference)")
    parser.add_argument("--model", choices=common.SAM2_MODEL_FILES, default="tiny",
                        help="SAM 2.1 model for new masks (default: tiny)")
    parser.add_argument("--overwrite", action="store_true", help="regenerate existing masks")
    parser.add_argument("--fps", type=int, help="override camera recording FPS for calibration")
    parser.add_argument("--skip-frame", type=int, help="save interval for all sessions without a type override")
    parser.add_argument("--snap-skip-frame", type=int, help="save interval for sessions named snap")
    parser.add_argument("--sweep-skip-frame", type=int, help="save interval for sessions named sweep")
    parser.add_argument("--scale", "--px-per-mm", type=float, metavar="PX_PER_MM",
                        help="pixels per millimetre for calibration")
    args = parser.parse_args()
    if args.fps is not None and args.fps <= 0:
        parser.error("--fps must be positive")
    for option, interval in (("--skip-frame", args.skip_frame),
                             ("--snap-skip-frame", args.snap_skip_frame),
                             ("--sweep-skip-frame", args.sweep_skip_frame)):
        if interval is not None and interval <= 0:
            parser.error(f"{option} must be positive")
    if args.scale is not None and (not math.isfinite(args.scale) or args.scale <= 0):
        parser.error("--scale must be positive and finite")
    if args.dataset:
        if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.dataset)
                or PureWindowsPath(args.dataset).is_reserved()):
            parser.error("--dataset must be a dataset name")
        os.environ["LAMELLA_DATASET"] = args.dataset
    dataset = common.active_dataset()
    data = common.data_dir().resolve()
    output = common.output_root().resolve()
    # Podprocesi podedujejo nastavitve zagona, tudi če uporabnik medtem zamenja zbirko.
    os.environ["LAMELLA_RUN_CONFIG"] = json.dumps({
        "data_dir": str(data), "output_dir": str(output), "session_prefix": common.session_prefix(),
    })
    sessions = [(common.short_name(str(folder)), folder) for folder in common.find_sessions(data)]
    if not sessions:
        parser.error(f"no session folders with TIFF frames found in {data}")
    session_names = {os.path.normcase(name) for name, _ in sessions}
    if len(session_names) != len(sessions):
        parser.error("session names collide after stripping the configured prefix")

    with TemporaryDirectory(prefix="lamella-reference-") as directory:
        args.reference_error = None
        reference_source = None
        try:
            args.ref, reference_source = snapshot_reference(args.ref, Path(directory))
        except (OSError, ValueError, KeyError, SystemExit) as error:
            args.reference_error = f"Could not save the run's reference: {error}"

        if not args.sessions and common.is_interactive():
            args.sessions = choose_sessions(sessions, dataset or data)
        os.environ["STRAIGHTAIR_NONINTERACTIVE"] = "1"
        if args.sessions:
            requested = {os.path.normcase(name) for name in args.sessions}
            missing = [name for name in args.sessions if os.path.normcase(name) not in session_names]
            if missing:
                parser.error(f"unknown session(s): {', '.join(missing)}")
            sessions = [(name, folder) for name, folder in sessions if os.path.normcase(name) in requested]
        return run_sessions(sessions, args, output, dataset or data, reference_source)


def run_sessions(sessions, args, output, dataset, reference_source):
    output.mkdir(parents=True, exist_ok=True)
    report_name = "auto_run_review_selected.csv" if args.sessions else "auto_run_review.csv"
    report = output / report_name
    rows = []
    for name, _ in sessions:
        folder = output / name
        rows.append({
            "session": name, "status": "pending", "last_step": "", "review_reasons": "",
            "mask_flagged_frames": "", "fit_flagged_frames": "", "output_folder": str(folder),
            "log": str(folder / f"{name}_auto_run.log"),
        })
    save_report(report, rows)
    print(f"Running {len(sessions)} sessions in {dataset}\nReview report: {report}", flush=True)
    if reference_source is not None:
        print(f"Reference for new masks: {reference_source}", flush=True)

    for index, ((_, session), row) in enumerate(zip(sessions, rows), 1):
        print(f"\n[{index}/{len(rows)}] {row['session']}", flush=True)
        flags = []
        try:
            log_path = common.session_file(str(session), "auto_run.log")
            with log_path.open("w", encoding="utf-8") as log:
                print(f"Dataset: {dataset}\nReference for new masks: {reference_source or 'unavailable'}", file=log)
                process_session(session, args, row, flags, log)
            row["status"] = "review" if flags else "ok"
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            row["status"] = "failed"
            flags.append(str(error))
        except KeyboardInterrupt:
            row["status"] = "interrupted"
            flags.append("run interrupted")
            return 130
        finally:
            row["review_reasons"] = "; ".join(flags)
            save_report(report, rows)
            print(f"  {row['status']}: {row['review_reasons'] or 'completed'}", flush=True)

    counts = {status: sum(row["status"] == status for row in rows) for status in ("ok", "review", "failed")}
    print(f"\n{counts['ok']} OK, {counts['review']} to review, {counts['failed']} failed.\n{report}")
    return int(counts["failed"] > 0)


if __name__ == "__main__":
    sys.exit(main())
