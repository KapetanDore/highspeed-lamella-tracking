# Izbira zbirke in seje, nato tabela stanja.
# Uporaba: python scripts/configure.py [--new | --status | --session NUMBER]

import argparse
import json
import re
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile

import common
from make_reference import list_references, print_references

# korak -> datoteka, ki pomeni, da je korak narejen ({session} se zamenja s kratkim imenom seje)
STEPS = [
    ("jpg", "jpg/00000.jpg"),
    ("motion", "{session}_motion.json"),
    ("masks", "{session}_sam2_labels.npz"),
    ("check", "{session}_mask_qc.json"),
    ("calib", "{session}_calibration.json"),
    ("fit2", "{session}_frames_fit2.csv"),
    ("gif", "{session}_overlay_fit2.gif"),
]


def step_text(out_dir, name, file_name):
    # Vrne kratko oznako stanja koraka za tabelo ('ok', '-', pri preverbi mask 'OK'/'FAIL').
    path = out_dir / file_name
    if not path.exists():
        return "-"
    if name == "motion":
        motion = json.loads(path.read_text(encoding="utf-8"))
        if motion["first"] is None:
            return "none"
        return f"{motion['first']}-{motion['last']}"
    if name == "check":
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary["ok"]:
            return "OK"
        return "FAIL"
    return "ok"


def print_status(data_folder, output_folder, prefix, sessions, selected=None):
    # Izpiše tabelo sej in narejenih korakov.
    print(f"data:    {data_folder}")
    print(f"outputs: {output_folder}")
    print(f"prefix:  '{prefix}'")
    width = max((len(folder.name.removeprefix(prefix)) for folder in sessions), default=0)
    width = max(24, width + 2)
    header = f"{'#':>3s}   {'session':{width}s}"
    for step_name, _ in STEPS:
        header += f"{step_name:>10s}"
    print(header)
    for number, folder in enumerate(sessions, 1):
        name = folder.name.removeprefix(prefix)
        out_dir = output_folder / name
        marker = "*" if folder.name == selected else " "
        row = f"{number:3d} {marker} {name:{width}s}"
        for step_name, file_name in STEPS:
            # format vstavi ime seje v ime datoteke (pri jpg/ ga ni)
            session_file_name = file_name.format(session=name)
            row += f"{step_text(out_dir, step_name, session_file_name):>10s}"
        print(row)
    print("Steps: export_frames, find_motion, run_sam2_ref (or run_sam2), check_masks, calibrate, refine2, overlay --tag fit2")
    print("\nReferences for run_sam2_ref.py (make_reference.py):")
    print_references(list_references())


def create_dataset():
    common.DATASETS_DIR.mkdir(exist_ok=True)
    while True:
        name = common.read_answer("Dataset name: ")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name) or PureWindowsPath(name).is_reserved():
            print("Use letters, numbers, underscores or hyphens, starting with a letter or number.")
            continue
        path = common.DATASETS_DIR / f"{name}.json"
        if any(other.name.casefold() == path.name.casefold() for other in common.DATASETS_DIR.glob("*.json")):
            print(f"Dataset '{name}' already exists. Choose a different name.")
            continue
        break

    while True:
        answer = common.read_answer("Data folder (one subfolder per session): ")
        if not answer:
            print("Enter the path to the data folder.")
            continue
        data_folder = Path(answer).expanduser().resolve()
        if common.find_sessions(data_folder):
            break
        print(f"No session folders with *NNNNNN.tif frames found in {data_folder}.")
    default_output = data_folder / "output"
    output = common.read_answer(f"Output folder [{default_output}]: ")
    prefix = common.read_answer("Prefix to strip from session names (Enter = none): ")
    config = {
        "data_dir": str(data_folder),
        "output_dir": str(Path(output).expanduser().resolve() if output else default_output),
        "session_prefix": prefix,
    }
    try:
        with path.open("x", encoding="utf-8") as file:
            json.dump(config, file, indent=2)
            file.write("\n")
    except FileExistsError:
        raise SystemExit(f"Dataset '{name}' already exists. Run configure.py to select it.") from None
    print(f"Saved {path}")
    return path


def select_dataset(active):
    profiles = sorted(common.DATASETS_DIR.glob("[!.]*.json"), key=lambda path: path.stem.casefold())
    if not profiles:
        return create_dataset()
    print("Datasets:")
    print("  0  Create a dataset")
    choices = {"0": None}
    default = ""
    for number, profile in enumerate(profiles, 1):
        choices[str(number)] = profile
        print(f"{number:3d}  {profile.stem}")
        if profile.stem == active.get("dataset"):
            default = str(number)
    hint = f" [{default}]" if default else ""
    while True:
        answer = common.read_answer(f"Dataset number{hint}: ") or default
        if answer in choices:
            return choices[answer] or create_dataset()
        print("Enter a dataset number from the list.")


def select_session(sessions, current):
    choices = {str(number): folder.name for number, folder in enumerate(sessions, 1)}
    default = next((number for number, name in choices.items() if name == current), "0")
    while True:
        answer = common.read_answer(f"Session number (0 = none) [{default}]: ") or default
        if answer == "0":
            return None
        if answer in choices:
            return choices[answer]
        print("Enter a session number from the table.")


def save_selection(selection):
    common.DATASETS_DIR.mkdir(exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=common.DATASETS_DIR, delete=False) as file:
        temporary = Path(file.name)
        json.dump(selection, file)
    try:
        temporary.replace(common.SELECTION_PATH)
    finally:
        temporary.unlink(missing_ok=True)
    session = selection["session"]
    print(f"Active session: {session}" if session else "Dataset active. Pass a session name to run analysis.")


def main():
    parser = argparse.ArgumentParser(description="Select a dataset and session, or show their status")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--new", action="store_true", help="create a named dataset configuration")
    mode.add_argument("--status", action="store_true", help="show all sessions in the active dataset")
    mode.add_argument("--session", type=int, metavar="NUMBER",
                      help="set the active session using its number from --status (0 clears it)")
    args = parser.parse_args()
    active = common.load_selection()
    if args.status:
        data_folder = common.data_dir()
        if active.get("dataset"):
            print(f"Dataset: {active['dataset']}")
        print_status(data_folder, common.output_root(), common.session_prefix(),
                     common.find_sessions(data_folder), active.get("session"))
        return
    if args.session is not None:
        sessions = common.find_sessions(common.data_dir())
        if not 0 <= args.session <= len(sessions):
            parser.error(f"--session must be between 0 and {len(sessions)}. Use --status to list sessions.")
        session = sessions[args.session - 1].name if args.session else None
        save_selection({**active, "session": session})
        return

    profile = create_dataset() if args.new else select_dataset(active)
    config = json.loads(profile.read_text(encoding="utf-8"))
    data_folder = Path(config["data_dir"])
    output_folder = Path(config.get("output_dir") or common.DEFAULT_OUTPUT_DIR)
    sessions = common.find_sessions(data_folder)
    if not sessions:
        parser.exit(1, f"No sessions found in {data_folder}. Check the data folder in {profile}.\n")
    current = active.get("session") if active.get("dataset") == profile.stem else None
    print(f"Dataset: {profile.stem}")
    print_status(data_folder, output_folder, config.get("session_prefix") or "", sessions, current)
    session = select_session(sessions, current)
    save_selection({"dataset": profile.stem, "session": session})


if __name__ == "__main__":
    main()
