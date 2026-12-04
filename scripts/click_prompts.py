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

LAYERS = {"edge": "yellow", "face": "dodgerblue", "track": "red"}


def track_status(track_frames: np.ndarray, current: int, n_points: int | None) -> str:
    counts = Counter(track_frames.tolist())
    target = n_points or max(counts.values(), default=0)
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
        marks = [f"{t}:{c}{'' if c == target else ' (!)'}" for t, c in sorted(counts.items())]
        lines.append("frames  " + "  ".join(marks))
    return "\n".join(lines)


def main(session: str, n_points: int | None = None):
    out_dir = analysis_dir(session)
    frames = load_jpgs(session)
    prompts_path = out_dir / "prompts.json"
    saved = json.loads(prompts_path.read_text()) if prompts_path.exists() else {}

    viewer = napari.Viewer(title=f"prompts: {session}")
    viewer.add_image(frames, name="frames")
    for name, color in LAYERS.items():
        # stored as (t, x, y); napari wants (t, y, x)
        data = np.array([[t, y, x] for t, x, y in saved.get(name, [])]).reshape(-1, 3)
        viewer.add_points(data, name=name, face_color=color, size=6, ndim=3)

    track = viewer.layers["track"]
    overlay = viewer.canvas.overlays.text
    overlay.visible = True
    overlay.font_size = 12

    def update(event=None):
        track_frames = np.round(track.data[:, 0]).astype(int)
        order, seen = np.zeros(len(track_frames), dtype=int), Counter()
        for i, t in enumerate(track_frames):  # napari keeps points in the order they were added
            seen[t] += 1
            order[i] = seen[t]
        track.features = {"order": order}
        overlay.text = track_status(track_frames, viewer.dims.current_step[0], n_points)

    update()  # features must exist before the text that uses them
    track.feature_defaults = {"order": 0}
    track.text = {"string": "{order}", "color": "white", "size": 9, "anchor": "upper_left"}
    track.events.data.connect(update)
    viewer.dims.events.current_step.connect(update)
    napari.run()

    prompts = {}
    for name in LAYERS:
        prompts[name] = [[int(round(t)), float(x), float(y)] for t, y, x in viewer.layers[name].data]
    counts = Counter(t for t, _, _ in prompts["track"])
    if len(set(counts.values())) > 1:
        print(f"WARNING: track point counts differ between frames {dict(sorted(counts.items()))}; "
              "run_cotracker.py will refuse them")
    prompts_path.write_text(json.dumps(prompts, indent=1))
    print({k: len(v) for k, v in prompts.items()}, "->", prompts_path)


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0], *(int(a) for a in args[1:2]))
