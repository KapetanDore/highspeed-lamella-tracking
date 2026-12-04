"""Pregled mask SAM 2 in točk CoTracker v napari, s premikanjem po času.

Uporaba: .venv/bin/python scripts/review.py CCW_snap1 [datoteka sam2, privzeto sam2_labels.npz]
"""

import sys

from common import analysis_dir, load_jpgs

import napari
import numpy as np

VISIBLE_COLOR = [1, 0, 0, 1]  # rdeča (RGBA)
OCCLUDED_COLOR = [1, 0.6, 0, 0.5]  # pol prosojna oranžna


def first_frame(data) -> int:
    """Vrne prvi posnetek, shranjen v datoteki z rezultati (0 za datoteke brez njega)."""
    if "first_frame" in data:
        return int(data["first_frame"])
    return 0


def full_length_labels(data, shape) -> np.ndarray:
    """Postavi oznake SAM 2 v sklad za celo sejo (T, H, W).

    SAM 2 lahko pokriva le del posnetkov; ostali posnetki ostanejo 0 (ozadje).
    """
    labels = np.zeros(shape, dtype=np.uint8)
    first = first_frame(data)
    labels[first : first + len(data["labels"])] = data["labels"]
    return labels


def tracker_points(tracks: np.ndarray, visible: np.ndarray, first: int):
    """Pretvori rezultate CoTracker v točke in barve za napari.

    Sprejme tracks (T, N, 2) kot (x, y) in visible (T, N). Vrne točke (T*N, 3) kot
    (t, y, x) in barve (T*N, 4): rdeča, ko je točka vidna, oranžna, ko je zakrita.
    """
    n_frames, n_points = visible.shape
    # repeat: vsaka številka posnetka n_points-krat, npr. [5, 5, 5, 6, 6, 6, ...]
    frame_numbers = np.repeat(np.arange(first, first + n_frames), n_points)
    xy = tracks.reshape(-1, 2)
    points = np.column_stack([frame_numbers, xy[:, 1], xy[:, 0]])
    is_visible = visible.reshape(-1, 1)
    colors = np.where(is_visible, [VISIBLE_COLOR], [OCCLUDED_COLOR])
    return points, colors


def tracker_paths(tracks: np.ndarray, first: int) -> list:
    """Vrne eno pot napari na posnetek skozi njegove točke, od korena do konice, kot (t, y, x)."""
    n_frames, n_points = tracks.shape[:2]
    paths = []
    for t in range(n_frames):
        frame_column = np.full(n_points, first + t)
        path = np.column_stack([frame_column, tracks[t, :, 1], tracks[t, :, 0]])
        paths.append(path)
    return paths


def main(session: str, sam_file: str = "sam2_labels.npz"):
    """Prikaže posnetke seje `session` z oznakami SAM 2 in točkami CoTracker."""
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
        first = first_frame(data)  # lahko pokriva le del posnetkov
        points, colors = tracker_points(tracks, visible, first)
        viewer.add_points(points, name="cotracker (orange = occluded)", face_color=colors, size=4)
        paths = tracker_paths(tracks, first)
        viewer.add_shapes(paths, shape_type="path", edge_color="red", edge_width=1,
                          name="cotracker line")

    napari.run()  # čaka, dokler okno ni zaprto


if __name__ == "__main__":
    arguments = sys.argv[1:]
    session = arguments[0]
    if len(arguments) > 1:
        main(session, arguments[1])
    else:
        main(session)
