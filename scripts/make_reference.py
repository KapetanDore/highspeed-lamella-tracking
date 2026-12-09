"""Paket referenc za run_sam2_ref.py: nekaj posnetkov preverjene seje z maskami -> references/<ime>.npz.

Uporaba:
    .venv/bin/python scripts/make_reference.py CCW_snap1 [--frames 130 195 338] [--name CCW_snap1]
        [--note "opis"] [--out pot.npz]
    .venv/bin/python scripts/make_reference.py --list      # vse reference v references/

Referenc je lahko več (različne lamele, svetloba, postavitev); run_sam2_ref.py brez --ref ponudi
seznam in vpraša, katero uporabiti. Brez --note vpraša za kratek opis.

Paket vsebuje vse, kar run_sam2_ref.py potrebuje od referenčne seje, zato seje same ne rabi:
- images (R, H, W) uint8: izvoženi posnetki (jpg/) izbranih posnetkov,
- labels (R, H, W) uint8: njihove maske SAM 2 (0 ozadje, 1 rob, 2 ploskev),
- root_xy (x, y) px: koren na dnu stoječe lamele, iz vseh mask seje,
- lies_left: ležeča lamela je levo od korena (kot CCW),
- prompts: kliki prompts.json, iz katerih so maske nastale (za sledljivost),
- frames, source_session, created, note (kratek opis: lamela, svetloba, postavitev).
Zraven zapiše references/<ime>.png za pregled.

Posnetki naj pokrijejo faze: ležeča, dvigajoča se in stoječa lamela. Maske naj bodo preverjene
(check_masks.py V REDU, overlay_fit2.gif pregledan).
"""

import argparse
import datetime
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # brez okna, samo zapis slike
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import common
from centerline import EDGE_LABEL, clean_mask
from refine2 import find_base_root

DEFAULT_FRAMES = [130, 195, 338]  # CCW_snap1: leži, dviga se, stoji
REFERENCES_DIR = common.ROOT / "references"
DEFAULT_REFERENCE = REFERENCES_DIR / "CCW_snap1.npz"  # privzeta izbira, ko jih je več
FACE_LABEL = 2


def session_lies_left(session):
    """Vrne True/False, ali ležeča lamela leži levo od korena, ali None, če ni znano.

    Najprej calibration.json (mirror_x), nato ime seje (CCW = levo, CW = desno).
    """
    calibration_path = common.analysis_dir(session) / "calibration.json"
    if calibration_path.exists():
        return bool(json.loads(calibration_path.read_text(encoding="utf-8"))["mirror_x"])
    name = common.short_name(session)
    if "CCW" in name:  # najprej CCW, ker 'CCW' vsebuje tudi 'CW'
        return True
    if "CW" in name:
        return False
    return None


def references_from_session(session, frames):
    """Prebere reference iz obdelane seje (jpg/ in sam2_labels.npz). Vrne slovar kot paket."""
    out_dir = common.analysis_dir(session)
    labels_path = out_dir / "sam2_labels.npz"
    if not labels_path.exists():
        sys.exit(f"No masks for reference session {session}: {labels_path}")
    labels_file = np.load(labels_path)
    all_labels = labels_file["labels"]
    first = int(labels_file["first_frame"])
    last = first + len(all_labels) - 1

    masks = []
    for frame_labels in all_labels:
        masks.append(clean_mask(frame_labels == EDGE_LABEL))
    root_xy, _, _ = find_base_root(masks)
    if root_xy is None:
        sys.exit(f"The lamella never stands in {session}: the reference root cannot be found.")

    images = []
    labels = []
    for frame in frames:
        # Brez te preverbe bi negativen indeks tiho vzel masko drugega posnetka.
        if frame < first or frame > last:
            sys.exit(f"Reference frame {frame} is outside the masks of {session} ({first}-{last}).")
        images.append(np.array(Image.open(out_dir / "jpg" / f"{frame:05d}.jpg")))
        labels.append(all_labels[frame - first])

    prompts = ""
    prompts_path = out_dir / "prompts.json"
    if prompts_path.exists():
        prompts = prompts_path.read_text(encoding="utf-8")
    return {
        "images": np.stack(images),
        "labels": np.stack(labels),
        "frames": np.array(frames),
        "root_xy": np.array(root_xy, dtype=float),
        "lies_left": session_lies_left(session),
        "source_session": common.short_name(session),
        "prompts": prompts,
    }


def load_reference(ref, frames):
    """Vrne slovar referenc iz paketa .npz ali iz obdelane seje (ime seje + frames)."""
    if ref.endswith(".npz"):
        path = Path(ref)
        if not path.is_absolute() and not path.exists():
            path = common.ROOT / ref  # pot glede na mapo projekta
        if not path.exists():
            sys.exit(f"Reference file not found: {path}")
        bundle = np.load(path)
        lies_left = bool(bundle["lies_left"])
        return {
            "name": path.stem,
            "images": bundle["images"],
            "labels": bundle["labels"],
            "frames": bundle["frames"],
            "root_xy": bundle["root_xy"],
            "lies_left": lies_left,
            "source_session": str(bundle["source_session"]),
            "prompts": str(bundle["prompts"]),
        }
    if frames is None:
        frames = DEFAULT_FRAMES
    reference = references_from_session(ref, frames)
    reference["name"] = reference["source_session"]
    return reference


def bundle_info(path):
    """Vrne kratke podatke o paketu za seznam: ime, vir, posnetki, stran, velikost slike, opis, datum."""
    bundle = np.load(path)
    note = ""
    if "note" in bundle.files:
        note = str(bundle["note"])
    created = ""
    if "created" in bundle.files:
        created = str(bundle["created"])
    side = "right"
    if bool(bundle["lies_left"]):
        side = "left"
    height, width = bundle["images"].shape[1:]
    return {
        "path": path,
        "name": path.stem,
        "source": str(bundle["source_session"]),
        "frames": list(bundle["frames"]),
        "side": side,
        "size": f"{width}x{height}",
        "note": note,
        "created": created,
    }


def list_references():
    """Vrne podatke o vseh paketih v references/ (urejeno po imenu)."""
    infos = []
    if not REFERENCES_DIR.is_dir():
        return infos
    for path in sorted(REFERENCES_DIR.glob("*.npz")):
        infos.append(bundle_info(path))
    return infos


def print_references(infos):
    """Izpiše oštevilčen seznam referenc."""
    print(f"{'#':>3s}  {'name':22s} {'source':14s} {'frames':16s} {'lies':6s} {'size':8s} {'created':11s} note")
    for number, info in enumerate(infos, start=1):
        frames_text = " ".join(str(frame) for frame in info["frames"])
        print(f"{number:3d}  {info['name']:22s} {info['source']:14s} {frames_text:16s} {info['side']:6s} "
              f"{info['size']:8s} {info['created']:11s} {info['note']}")


def choose_reference():
    """Vrne pot do izbrane reference: edina, izbrana v terminalu ali privzeta (neinteraktivno).

    Konča z navodilom, če v references/ ni nobenega paketa.
    """
    infos = list_references()
    if len(infos) == 0:
        sys.exit(f"No reference bundles in {REFERENCES_DIR}. Make one: python scripts/make_reference.py "
                 "<checked session> --frames <lying> <lifting> <standing>, or pass --ref <session>.")
    default_number = 1
    for number, info in enumerate(infos, start=1):
        if info["path"] == DEFAULT_REFERENCE:
            default_number = number
    if len(infos) == 1:
        print(f"Reference: {infos[0]['name']} ({infos[0]['note']})")
        return infos[0]["path"]
    if not common.is_interactive():
        chosen = infos[default_number - 1]
        print(f"Reference: {chosen['name']} (default, non-interactive; choose with --ref)")
        return chosen["path"]
    print("References (lies = side of the root where the lying lamella lies; mirrored automatically):")
    print_references(infos)
    while True:
        answer = common.ask_text("Reference number", str(default_number))
        if answer.isdigit() and 1 <= int(answer) <= len(infos):
            break
        print(f"Please enter a number from 1 to {len(infos)}.")
    chosen = infos[int(answer) - 1]
    preview_path = chosen["path"].with_suffix(".png")
    if preview_path.exists() and common.ask_yes_no(f"Open the preview of {chosen['name']}?", False):
        common.open_file(preview_path)
    return chosen["path"]


def save_preview(reference, path):
    """Shrani sliko referenčnih posnetkov z obrisi mask (zeleno rob, rdeče ploskev) in korenom."""
    count = len(reference["images"])
    figure, axes = plt.subplots(1, count, figsize=(4 * count, 3.8), squeeze=False)
    for axis, image, frame_labels, frame in zip(axes[0], reference["images"], reference["labels"],
                                                reference["frames"]):
        axis.imshow(image, cmap="gray")
        if (frame_labels == EDGE_LABEL).any():
            axis.contour(frame_labels == EDGE_LABEL, [0.5], colors="lime", linewidths=0.8)
        if (frame_labels == FACE_LABEL).any():
            axis.contour(frame_labels == FACE_LABEL, [0.5], colors="red", linewidths=0.8)
        axis.plot(reference["root_xy"][0], reference["root_xy"][1], "c+", markersize=12)
        axis.set_title(f"{reference['source_session']} frame {frame}", fontsize=9)
        axis.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=70)
    plt.close(figure)


def main():
    """Zbere reference iz seje in jih zapiše v paket .npz s sliko za pregled."""
    parser = argparse.ArgumentParser(description="Reference bundle for run_sam2_ref.py from a checked session")
    parser.add_argument("session", nargs="?", help="checked session (masks in sam2_labels.npz)")
    parser.add_argument("--frames", type=int, nargs="+", default=DEFAULT_FRAMES,
                        help="frames to use: lying, lifting, standing (JPEG indices)")
    parser.add_argument("--name", default=None, help="bundle name, default the session name")
    parser.add_argument("--note", default=None, help="short description (lamella, light, setup); default: ask")
    parser.add_argument("--out", default=None, help="default references/<name>.npz")
    parser.add_argument("--list", action="store_true", help="list the bundles in references/")
    args = parser.parse_args()
    if args.list:
        print_references(list_references())
        return
    if args.session is None:
        parser.error("give a session, or --list")
    session = common.short_name(args.session)

    reference = references_from_session(session, args.frames)
    if reference["lies_left"] is None:
        lies_left = common.ask_yes_no(f"In {session}, does the lying lamella lie LEFT of its root?", False)
        reference["lies_left"] = lies_left

    note = args.note
    if note is None:
        note = common.ask_text("Short description (lamella, light, setup; Enter = none)", "")

    name = session
    if args.name is not None:
        name = args.name
    out_path = REFERENCES_DIR / f"{name}.npz"
    if args.out is not None:
        out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    common.confirm_overwrite(out_path, False)
    np.savez_compressed(
        out_path,
        images=reference["images"],
        labels=reference["labels"],
        frames=reference["frames"],
        root_xy=reference["root_xy"],
        lies_left=np.array(reference["lies_left"]),
        source_session=reference["source_session"],
        prompts=reference["prompts"],
        created=datetime.date.today().isoformat(),
        note=note,
    )
    preview_path = out_path.with_suffix(".png")
    save_preview(reference, preview_path)
    print(f"{session}: frames {list(args.frames)}, root ({reference['root_xy'][0]:.1f}, "
          f"{reference['root_xy'][1]:.1f}) px, lies left of root: {reference['lies_left']}")
    print(f"-> {out_path} ({out_path.stat().st_size // 1024} KB), preview {preview_path}")
    print(f"Use: python scripts/run_sam2_ref.py <session> --ref {out_path}  (or choose it from the list)")


if __name__ == "__main__":
    main()
