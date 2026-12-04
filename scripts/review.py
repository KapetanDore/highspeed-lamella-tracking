"""Review SAM 2 masks and CoTracker points in napari, scrubbing through time.

Usage: .venv/bin/python scripts/review.py CCW_snap1 [sam2 file, default sam2_labels.npz]
"""

import sys

from common import analysis_dir, load_jpgs

import napari
import numpy as np

VISIBLE_COLOR = [1, 0, 0, 1]  # red (RGBA)
OCCLUDED_COLOR = [1, 0.6, 0, 0.5]  # half transparent orange


def first_frame(data) -> int:
    """Return the first frame stored in a result file (0 for files without it)."""
    if "first_frame" in data:
        return int(data["first_frame"])
    return 0


def full_length_labels(data, shape) -> np.ndarray:
    """Place the SAM 2 labels into a stack for the whole session (T, H, W).

    SAM 2 may cover only a frame range; the other frames stay 0 (background).
    """
    labels = np.zeros(shape, dtype=np.uint8)
    first = first_frame(data)
    labels[first : first + len(data["labels"])] = data["labels"]
    return labels


def tracker_points(tracks: np.ndarray, visible: np.ndarray, first: int):
    """Turn CoTracker results into napari points and colours.

    Takes tracks (T, N, 2) as (x, y) and visible (T, N). Returns points (T*N, 3) as
    (t, y, x) and colours (T*N, 4): red when visible, orange when occluded.
    """
    n_frames, n_points = visible.shape
    # repeat: every frame number n_points times, e.g. [5, 5, 5, 6, 6, 6, ...]
    frame_numbers = np.repeat(np.arange(first, first + n_frames), n_points)
    xy = tracks.reshape(-1, 2)
    points = np.column_stack([frame_numbers, xy[:, 1], xy[:, 0]])
    is_visible = visible.reshape(-1, 1)
    colors = np.where(is_visible, [VISIBLE_COLOR], [OCCLUDED_COLOR])
    return points, colors


def tracker_paths(tracks: np.ndarray, first: int) -> list:
    """Return one napari path per frame through its points, root to tip, as (t, y, x)."""
    n_frames, n_points = tracks.shape[:2]
    paths = []
    for t in range(n_frames):
        frame_column = np.full(n_points, first + t)
        path = np.column_stack([frame_column, tracks[t, :, 1], tracks[t, :, 0]])
        paths.append(path)
    return paths


def main(session: str, sam_file: str = "sam2_labels.npz"):
    """Show the frames of `session` with the SAM 2 labels and the CoTracker points."""
    out_dir = analysis_dir(session)
    frames = load_jpgs(session)

    viewer = napari.Viewer(title=f"review: {session}")
    viewer.add_image(frames, name="frames")

    sam_path = out_dir / sam_file
    if sam_path.exists():
        data = np.load(sam_path)
        labels = full_length_labels(data, frames.shape)
        viewer.add_labels(labels, name=f"{sam_file} (1 edge, 2 face)", opacity=0.35)

    tracker_path = out_dir / "cotracker.npz"
    if tracker_path.exists():
        data = np.load(tracker_path)
        tracks = data["tracks"]
        visible = data["visible"]
        first = first_frame(data)  # may cover only a frame range
        points, colors = tracker_points(tracks, visible, first)
        viewer.add_points(points, name="cotracker (orange = occluded)", face_color=colors, size=4)
        paths = tracker_paths(tracks, first)
        viewer.add_shapes(paths, shape_type="path", edge_color="red", edge_width=1,
                          name="cotracker line")

    napari.run()  # blocks until the window is closed


if __name__ == "__main__":
    arguments = sys.argv[1:]
    session = arguments[0]
    if len(arguments) > 1:
        main(session, arguments[1])
    else:
        main(session)
