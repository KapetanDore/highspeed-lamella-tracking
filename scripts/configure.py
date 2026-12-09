"""Izbira map (podatki, izhodi) in pregled stanja sej -> straightair.json.

Uporaba:
    .venv/bin/python scripts/configure.py          # vpraša za mape, nato izpiše stanje sej
    .venv/bin/python scripts/configure.py --status # samo stanje sej

Mapa s podatki vsebuje eno podmapo na sejo (posnetki *NNNNNN.tif in .cihx). Izhodi gredo privzeto
v <projekt>/outputs. Nastavitve so v straightair.json (lokalno, ni v gitu).
Stanje: kateri koraki so za vsako sejo že narejeni (po izhodnih datotekah).
"""

import argparse
import json

import common
from make_reference import list_references, print_references

# korak -> datoteka, ki pomeni, da je korak narejen
STEPS = [
    ("jpg", "jpg/00000.jpg"),
    ("motion", "motion.json"),
    ("masks", "sam2_labels.npz"),
    ("check", "mask_qc.json"),
    ("calib", "calibration.json"),
    ("fit2", "frames_fit2.csv"),
    ("gif", "overlay_fit2.gif"),
]


def step_text(out_dir, name, file_name):
    """Vrne kratko oznako stanja koraka za tabelo ('ok', '-', pri preverbi mask 'OK'/'FAIL')."""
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


def print_status():
    """Izpiše tabelo sej in narejenih korakov."""
    data_folder = common.data_dir()
    prefix = common.session_prefix()
    sessions = common.find_sessions(data_folder)
    print(f"data:    {data_folder}")
    print(f"outputs: {common.output_root()}")
    print(f"prefix:  '{prefix}'")
    header = f"{'session':24s}"
    for step_name, _ in STEPS:
        header += f"{step_name:>10s}"
    print(header)
    for folder in sessions:
        name = folder.name
        if prefix != "" and name.startswith(prefix):
            name = name[len(prefix):]
        out_dir = common.output_root() / name
        row = f"{name:24s}"
        for step_name, file_name in STEPS:
            row += f"{step_text(out_dir, step_name, file_name):>10s}"
        print(row)
    print("Steps: export_frames, find_motion, run_sam2_ref (or run_sam2), check_masks, calibrate, refine2, overlay --tag fit2")
    print("\nReferences for run_sam2_ref.py (make_reference.py):")
    print_references(list_references())


def main():
    """Vpraša za mape (razen z --status) in izpiše stanje sej."""
    parser = argparse.ArgumentParser(description="Choose the data and output folders; show session status")
    parser.add_argument("--status", action="store_true", help="only show the session status")
    args = parser.parse_args()
    if not args.status:
        common.configure_interactively()
    print_status()


if __name__ == "__main__":
    main()
