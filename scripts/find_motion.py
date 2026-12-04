"""Find the frame range where the lamella moves, from frame-to-frame differences.

Frames are block-averaged 4x4 to suppress camera noise. Motion per frame = fraction of
blocks whose change from the previous frame exceeds 6 x the robust noise level (from the
median of all differences). A frame is active when that fraction exceeds `min_fraction`.
The range spans the first to the last active frame, widened by `margin` frames.
Saves analysis/<session>/checks/motion.png.

Usage: .venv/bin/python scripts/find_motion.py CCW_snap1 [min_fraction margin]
"""

import sys

from common import analysis_dir, load_jpgs

import matplotlib

matplotlib.use("Agg")  # draw to files only, no window
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_MIN_FRACTION = 0.005
DEFAULT_MARGIN = 10
BLOCK = 4  # block size in pixels for averaging


def block_average(frames: np.ndarray) -> np.ndarray:
    """Average every BLOCK x BLOCK pixel block of every frame.

    Takes a (T, H, W) array, returns float32 (T, H // BLOCK, W // BLOCK).
    Edge rows and columns that do not fill a whole block are dropped.
    """
    n_frames, height, width = frames.shape
    height_cut = height // BLOCK * BLOCK
    width_cut = width // BLOCK * BLOCK
    cropped = frames[:, :height_cut, :width_cut].astype(np.float32)
    # Split each image axis into (number of blocks, BLOCK), then average over the BLOCK axes.
    split = cropped.reshape(n_frames, height_cut // BLOCK, BLOCK, width_cut // BLOCK, BLOCK)
    return split.mean(axis=(2, 4))


def motion_range(frames: np.ndarray, min_fraction: float = DEFAULT_MIN_FRACTION,
                 margin: int = DEFAULT_MARGIN):
    """Find the frames where the lamella moves.

    Takes uint8 frames (T, H, W). Returns (motion, threshold, frame_range):
    motion (T,) = fraction of changed blocks per frame (0 for the first frame),
    threshold = min_fraction, frame_range = (first, last), or None when nothing moves.
    """
    blocks = block_average(frames)
    differences = np.abs(np.diff(blocks, axis=0))  # change from the previous frame
    # Robust standard deviation of the differences (1.4826 x median), about the camera noise.
    noise = 1.4826 * np.median(differences)
    changed = differences > 6 * noise
    changed_fraction = changed.mean(axis=(1, 2))
    # The first frame has no previous frame, so its motion is 0.
    motion = np.concatenate([[0.0], changed_fraction])

    threshold = min_fraction
    active = np.flatnonzero(motion > threshold)  # indices of the frames above the threshold
    if len(active) == 0:
        return motion, threshold, None
    first = max(int(active[0]) - margin, 0)
    last = min(int(active[-1]) + margin, len(frames) - 1)
    return motion, threshold, (first, last)


def save_motion_plot(path, session: str, motion: np.ndarray, threshold: float, frame_range):
    """Plot motion per frame, the threshold and the active range (if any) to `path`."""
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
    """Find the active range of `session`, save checks/motion.png and print the range."""
    frames = load_jpgs(session)
    motion, threshold, frame_range = motion_range(frames, min_fraction, margin)

    checks_dir = analysis_dir(session) / "checks"
    checks_dir.mkdir(exist_ok=True)
    save_motion_plot(checks_dir / "motion.png", session, motion, threshold, frame_range)

    if frame_range is None:
        print(f"{session}: no motion above threshold")
    else:
        first, last = frame_range
        print(f"{session}: active frames {first}-{last} of {len(motion)}")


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
