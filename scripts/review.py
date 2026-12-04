"""Review SAM 2 masks and CoTracker points in napari, scrubbing through time.

Usage: .venv/bin/python scripts/review.py CCW_snap1 [sam2 file, default sam2_labels.npz]
"""

import sys

from common import analysis_dir, load_jpgs

import napari
import numpy as np


def main(session: str, sam_file: str = "sam2_labels.npz"):
    out_dir = analysis_dir(session)
    frames = load_jpgs(session)

    viewer = napari.Viewer(title=f"review: {session}")
    viewer.add_image(frames, name="frames")

    sam_path = out_dir / sam_file
    if sam_path.exists():
        data = np.load(sam_path)
        labels = np.zeros(frames.shape, dtype=np.uint8)  # SAM 2 may cover only a frame range
        first = int(data["first_frame"]) if "first_frame" in data else 0
        labels[first : first + len(data["labels"])] = data["labels"]
        viewer.add_labels(labels, name=f"{sam_file} (1 edge, 2 face)", opacity=0.35)

    tracker_path = out_dir / "cotracker.npz"
    if tracker_path.exists():
        data = np.load(tracker_path)
        tracks, visible = data["tracks"], data["visible"]
        n_frames, n_points = visible.shape
        first = int(data["first_frame"]) if "first_frame" in data else 0  # may cover a frame range
        t_idx = np.repeat(np.arange(first, first + n_frames), n_points)
        xy = tracks.reshape(-1, 2)
        points = np.column_stack([t_idx, xy[:, 1], xy[:, 0]])  # (t, y, x)
        colors = np.where(visible.reshape(-1, 1), [[1, 0, 0, 1]], [[1, 0.6, 0, 0.5]])
        viewer.add_points(points, name="cotracker (orange = occluded)", face_color=colors, size=4)
        # one path per frame through the points, root to tip
        paths = [np.column_stack([np.full(n_points, first + t), tracks[t, :, 1], tracks[t, :, 0]])
                 for t in range(n_frames)]
        viewer.add_shapes(paths, shape_type="path", edge_color="red", edge_width=1,
                          name="cotracker line")

    napari.run()


if __name__ == "__main__":
    main(*sys.argv[1:3])
