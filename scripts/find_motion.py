"""Find the frame range where the lamella moves, from frame-to-frame differences.

Frames are block-averaged 4x4 to suppress camera noise. Motion per frame = fraction of
blocks whose change from the previous frame exceeds 6 x the robust noise level (MAD of all
differences). A frame is active when that fraction exceeds `min_fraction`. The range spans
the first to the last active frame, widened by `margin` frames.
Saves analysis/<session>/checks/motion.png.

Usage: .venv/bin/python scripts/find_motion.py CCW_snap1 [min_fraction margin]
"""

import sys

from common import analysis_dir, load_jpgs

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def motion_range(frames: np.ndarray, min_fraction: float = 0.005, margin: int = 10):
    t, h, w = frames.shape
    h4, w4 = h // 4 * 4, w // 4 * 4
    blocks = frames[:, :h4, :w4].astype(np.float32).reshape(t, h4 // 4, 4, w4 // 4, 4).mean(axis=(2, 4))
    diff = np.abs(np.diff(blocks, axis=0))
    noise = 1.4826 * np.median(diff)  # robust std of the differences, ~camera noise
    motion = np.r_[0.0, (diff > 6 * noise).mean(axis=(1, 2))]
    threshold = min_fraction
    active = np.flatnonzero(motion > threshold)
    if len(active) == 0:
        return motion, threshold, None
    first = max(int(active[0]) - margin, 0)
    last = min(int(active[-1]) + margin, len(frames) - 1)
    return motion, threshold, (first, last)


def main(session: str, min_fraction: float = 0.005, margin: int = 10):
    motion, threshold, rng = motion_range(load_jpgs(session), min_fraction, margin)

    checks = analysis_dir(session) / "checks"
    checks.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(motion, lw=1, label="motion")
    ax.axhline(threshold, color="gray", ls="--", lw=1, label=f"threshold {threshold:.3f}")
    if rng:
        ax.axvspan(*rng, color="orange", alpha=0.2, label=f"active {rng[0]}-{rng[1]}")
    ax.set(xlabel="frame", ylabel="fraction of changed blocks", title=session)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(checks / "motion.png", dpi=120)

    if rng is None:
        print(f"{session}: no motion above threshold")
    else:
        print(f"{session}: active frames {rng[0]}-{rng[1]} of {len(motion)}")


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0], *(float(a) for a in args[1:2]), *(int(a) for a in args[2:3]))
