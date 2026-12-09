"""Poišče razpon posnetkov, v katerem se lamela giblje, iz razlik med zaporednimi posnetki.

Posnetki so povprečeni v blokih 4x4, da se zmanjša šum kamere. Gibanje na posnetek = delež
blokov, katerih sprememba glede na prejšnji posnetek presega 6 x robustno raven šuma (iz
mediane vseh razlik). Posnetek je aktiven, ko ta delež preseže `min_fraction`.
Razpon sega od prvega do zadnjega aktivnega posnetka, razširjen za `margin` posnetkov.
Shrani analysis/<seja>/checks/motion.png.

Uporaba: .venv/bin/python scripts/find_motion.py CCW_snap1 [min_fraction margin]
"""

import json
import sys

from common import analysis_dir, load_jpgs

import matplotlib

matplotlib.use("Agg")  # risanje samo v datoteke, brez okna
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_MIN_FRACTION = 0.005
DEFAULT_MARGIN = 10
BLOCK = 4  # velikost bloka za povprečenje v pikslih


def block_average(frames: np.ndarray) -> np.ndarray:
    """Povpreči vsak blok BLOCK x BLOCK pikslov v vsakem posnetku.

    Sprejme tabelo (T, H, W), vrne float32 (T, H // BLOCK, W // BLOCK).
    Robne vrstice in stolpci, ki ne zapolnijo celega bloka, so izpuščeni.
    """
    n_frames, height, width = frames.shape
    height_cut = height // BLOCK * BLOCK
    width_cut = width // BLOCK * BLOCK
    cropped = frames[:, :height_cut, :width_cut].astype(np.float32)
    # Vsako os slike razdeli na (število blokov, BLOCK), nato povpreči po oseh BLOCK.
    split = cropped.reshape(n_frames, height_cut // BLOCK, BLOCK, width_cut // BLOCK, BLOCK)
    return split.mean(axis=(2, 4))


def motion_range(frames: np.ndarray, min_fraction: float = DEFAULT_MIN_FRACTION,
                 margin: int = DEFAULT_MARGIN):
    """Poišče posnetke, v katerih se lamela giblje.

    Sprejme posnetke uint8 (T, H, W). Vrne (motion, threshold, frame_range):
    motion (T,) = delež spremenjenih blokov na posnetek (0 za prvi posnetek),
    threshold = min_fraction, frame_range = (first, last) ali None, če se nič ne giblje.
    """
    blocks = block_average(frames)
    differences = np.abs(np.diff(blocks, axis=0))  # sprememba glede na prejšnji posnetek
    # Robustni standardni odklon razlik (1,4826 x mediana), približno šum kamere.
    noise = 1.4826 * np.median(differences)
    changed = differences > 6 * noise
    changed_fraction = changed.mean(axis=(1, 2))
    # Prvi posnetek nima prejšnjega, zato je njegovo gibanje 0.
    motion = np.concatenate([[0.0], changed_fraction])

    threshold = min_fraction
    active = np.flatnonzero(motion > threshold)  # indeksi posnetkov nad pragom
    if len(active) == 0:
        return motion, threshold, None
    first = max(int(active[0]) - margin, 0)
    last = min(int(active[-1]) + margin, len(frames) - 1)
    return motion, threshold, (first, last)


def save_motion_plot(path, session: str, motion: np.ndarray, threshold: float, frame_range):
    """Nariše gibanje po posnetkih, prag in aktivni razpon (če obstaja) v `path`."""
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(motion, lw=1, label="motion")
    ax.axhline(threshold, color="gray", ls="--", lw=1, label=f"threshold {threshold:.3f}")
    if frame_range is not None:
        first, last = frame_range
        ax.axvspan(first, last, color="orange", alpha=0.2, label=f"active {first}-{last}")
    ax.set(xlabel="frame", ylabel="fraction of changed blocks", title=session)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main(session: str, min_fraction: float = DEFAULT_MIN_FRACTION, margin: int = DEFAULT_MARGIN):
    """Poišče aktivni razpon seje `session`, shrani checks/motion.png in izpiše razpon."""
    frames = load_jpgs(session)
    motion, threshold, frame_range = motion_range(frames, min_fraction, margin)

    checks_dir = analysis_dir(session) / "checks"
    checks_dir.mkdir(exist_ok=True)
    save_motion_plot(checks_dir / "motion.png", session, motion, threshold, frame_range)

    # motion.json: aktivni razpon za run_sam2_ref.py in run_sam2.py (privzet razpon, ko ga ne podaš).
    summary = {"frame_count": len(motion), "first": None, "last": None}
    if frame_range is None:
        print(f"{session}: no motion above threshold")
    else:
        first, last = frame_range
        summary["first"] = int(first)
        summary["last"] = int(last)
        print(f"{session}: active frames {first}-{last} of {len(motion)}")
        if first == 0:
            print("  moving from the first frame (sweep): run SAM 2 on the whole session")
    (analysis_dir(session) / "motion.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    arguments = sys.argv[1:]
    session = arguments[0]
    min_fraction = DEFAULT_MIN_FRACTION
    margin = DEFAULT_MARGIN
    if len(arguments) > 1:
        min_fraction = float(arguments[1])
    if len(arguments) > 2:
        margin = int(arguments[2])
    main(session, min_fraction, margin)
