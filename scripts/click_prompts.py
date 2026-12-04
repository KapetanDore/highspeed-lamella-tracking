"""Place prompts in napari; saved to analysis/<session>/prompts.json on close.

Layers (napari points are (t, y, x)):
  edge  - clicks on the front edge, any frames (SAM 2 object 1)
  face  - clicks on the blurred face, any frames (SAM 2 object 2)
  track - points along the front edge (CoTracker queries); may be on several frames,
          with the same number of points and the same direction (root->tip or
          tip->root) on each

A text overlay shows how many track points the current frame has and how many are
still needed; each track point is labelled with its order on its frame.
The required count is `n_points`, or else the largest count on any frame.

Usage: .venv/bin/python scripts/click_prompts.py CCW_snap1 [n_points]
"""

import json
import sys
from collections import Counter

from common import analysis_dir, load_jpgs

import napari
import numpy as np

LAYERS = {"edge": "yellow", "face": "dodgerblue", "track": "red"}  # layer name -> colour


def track_status(track_frames: np.ndarray, current: int, n_points: int | None) -> str:
    """Return the overlay text: track point count on the current frame and on all frames.

    `track_frames` holds the frame of every track point, `current` is the frame shown.
    """
    counts = Counter(track_frames.tolist())  # frame -> number of track points
    if n_points:
        target = n_points
    else:
        target = max(counts.values(), default=0)
    here = counts.get(current, 0)

    if not counts:
        lines = [f"frame {current}: no track points yet"]
    elif len(counts) == 1 and n_points is None and here:
        lines = [f"frame {current}: {here} track points (first frame sets the count)"]
    elif here == target:
        lines = [f"frame {current}: {here} / {target} track points - complete"]
    elif here < target:
        lines = [f"frame {current}: {here} / {target} track points - {target - here} more"]
    else:
        lines = [f"frame {current}: {here} / {target} track points - {here - target} TOO MANY"]

    if counts:
        marks = []
        for frame, count in sorted(counts.items()):
            if count == target:
                marks.append(f"{frame}:{count}")
            else:
                marks.append(f"{frame}:{count} (!)")
        lines.append("frames  " + "  ".join(marks))
    return "\n".join(lines)


def point_order(track_frames: np.ndarray) -> np.ndarray:
    """Return the order of every track point on its own frame (1, 2, 3, ...).

    napari keeps points in the order they were added, so this is the click order.
    """
    order = np.zeros(len(track_frames), dtype=int)
    seen = Counter()  # frame -> points counted so far
    for index, frame in enumerate(track_frames):
        seen[frame] += 1
        order[index] = seen[frame]
    return order


def prompts_to_napari(points: list) -> np.ndarray:
    """Convert stored [[t, x, y], ...] to a napari (N, 3) array of (t, y, x)."""
    rows = []
    for t, x, y in points:
        rows.append([t, y, x])
    # reshape keeps the (0, 3) shape when there are no points
    return np.array(rows).reshape(-1, 3)


def napari_to_prompts(data: np.ndarray) -> list:
    """Convert a napari (N, 3) array of (t, y, x) to [[t, x, y], ...] with an int frame."""
    points = []
    for t, y, x in data:
        points.append([int(round(t)), float(x), float(y)])
    return points


def main(session: str, n_points: int | None = None):
    """Open napari with saved prompts of `session`; save all layers to prompts.json on close."""
    out_dir = analysis_dir(session)
    frames = load_jpgs(session)
    prompts_path = out_dir / "prompts.json"
    if prompts_path.exists():
        saved = json.loads(prompts_path.read_text())
    else:
        saved = {}

    viewer = napari.Viewer(title=f"prompts: {session}")
    viewer.add_image(frames, name="frames")
    for name, color in LAYERS.items():
        data = prompts_to_napari(saved.get(name, []))
        viewer.add_points(data, name=name, face_color=color, size=6, ndim=3)

    track = viewer.layers["track"]
    overlay = viewer.canvas.overlays.text
    overlay.visible = True
    overlay.font_size = 12

    def update(event=None):
        """Refresh the order labels and the overlay text (called by napari on every change)."""
        track_frames = np.round(track.data[:, 0]).astype(int)
        track.features = {"order": point_order(track_frames)}
        current_frame = viewer.dims.current_step[0]
        overlay.text = track_status(track_frames, current_frame, n_points)

    update()  # features must exist before the text that uses them
    track.feature_defaults = {"order": 0}
    track.text = {"string": "{order}", "color": "white", "size": 9, "anchor": "upper_left"}
    # connect: call update whenever the points change or the shown frame changes
    track.events.data.connect(update)
    viewer.dims.events.current_step.connect(update)
    napari.run()  # blocks until the window is closed

    prompts = {}
    for name in LAYERS:
        prompts[name] = napari_to_prompts(viewer.layers[name].data)

    track_frames = []
    for t, x, y in prompts["track"]:
        track_frames.append(t)
    counts = Counter(track_frames)
    if len(set(counts.values())) > 1:
        print(f"WARNING: track point counts differ between frames {dict(sorted(counts.items()))}; "
              "run_cotracker.py will refuse them")
    prompts_path.write_text(json.dumps(prompts, indent=1))

    sizes = {}
    for name, points in prompts.items():
        sizes[name] = len(points)
    print(sizes, "->", prompts_path)


if __name__ == "__main__":
    arguments = sys.argv[1:]
    session = arguments[0]
    n_points = None
    if len(arguments) > 1:
        n_points = int(arguments[1])
    main(session, n_points)
