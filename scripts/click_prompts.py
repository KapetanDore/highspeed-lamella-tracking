"""Klikanje točk v napari; ob zaprtju okna se shranijo v analysis/<seja>/prompts.json.

Plasti (točke v napari so (t, y, x)):
  edge  - kliki na sprednji rob, na poljubnih posnetkih (objekt 1 za SAM 2)
  face  - kliki na zamegljeno ploskev, na poljubnih posnetkih (objekt 2 za SAM 2)
  track - točke vzdolž sprednjega roba (poizvedbe za CoTracker); lahko so na več posnetkih,
          na vsakem z enakim številom točk in v isti smeri (koren->konica ali
          konica->koren)
  bg    - kliki na drobir ali ozadje, ki ga SAM 2 ne sme dati ne robu ne ploskvi (negativni)
  root  - en klik: koren lamele (vpetje), na sredini debeline roba, za calibrate.py
  floor - dva klika na črto tal, levo in desno, za calibrate.py (naklon tal)

Napis na sliki pokaže, koliko točk track ima trenutni posnetek in koliko jih še manjka;
vsaka točka track ima oznako s svojim zaporedjem na svojem posnetku.
Zahtevano število je `n_points`, sicer največje število na katerem koli posnetku.

Uporaba: .venv/bin/python scripts/click_prompts.py CCW_snap1 [n_points]
"""

import json
import sys
from collections import Counter

from common import analysis_dir, load_jpgs

import napari
import numpy as np

# ime plasti -> barva
LAYERS = {
    "edge": "yellow",
    "face": "dodgerblue",
    "track": "red",
    "bg": "gray",
    "root": "white",
    "floor": "lime",
}


def track_status(track_frames: np.ndarray, current: int, n_points: int | None) -> str:
    """Vrne besedilo napisa: število točk track na trenutnem posnetku in na vseh posnetkih.

    `track_frames` vsebuje posnetek vsake točke track, `current` je prikazani posnetek.
    """
    counts = Counter(track_frames.tolist())  # posnetek -> število točk track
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
    """Vrne zaporedje vsake točke track na njenem posnetku (1, 2, 3, ...).

    napari hrani točke v vrstnem redu dodajanja, zato je to vrstni red klikov.
    """
    order = np.zeros(len(track_frames), dtype=int)
    seen = Counter()  # posnetek -> do zdaj preštete točke
    for index, frame in enumerate(track_frames):
        seen[frame] += 1
        order[index] = seen[frame]
    return order


def prompts_to_napari(points: list) -> np.ndarray:
    """Pretvori shranjene [[t, x, y], ...] v tabelo napari (N, 3) z (t, y, x)."""
    rows = []
    for t, x, y in points:
        rows.append([t, y, x])
    # reshape ohrani obliko (0, 3), ko točk ni
    return np.array(rows).reshape(-1, 3)


def napari_to_prompts(data: np.ndarray) -> list:
    """Pretvori tabelo napari (N, 3) z (t, y, x) v [[t, x, y], ...] s celoštevilskim posnetkom."""
    points = []
    for t, y, x in data:
        points.append([int(round(t)), float(x), float(y)])
    return points


def main(session: str, n_points: int | None = None):
    """Odpre napari s shranjenimi kliki seje `session`; ob zaprtju shrani vse plasti v prompts.json."""
    out_dir = analysis_dir(session)
    frames = load_jpgs(session)
    prompts_path = out_dir / "prompts.json"
    if prompts_path.exists():
        saved = json.loads(prompts_path.read_text(encoding="utf-8"))
    else:
        saved = {}

    print("Click tool: pick a layer on the left, P = add points, S = select, Delete = remove.")
    print("  edge  : front edge, on 2-3 frames (lying, lifting, standing)")
    print("  face  : blurred dark face next to the edge")
    print("  bg    : debris or background that must be neither (negative clicks)")
    print("  root  : where the strip is attached to the floor (calibrate.py)")
    print("  floor : two clicks on the floor line, far apart (calibrate.py)")
    print("Close the window to save the clicks.")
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
        """Osveži oznake zaporedja in napis (napari jo pokliče ob vsaki spremembi)."""
        track_frames = np.round(track.data[:, 0]).astype(int)
        track.features = {"order": point_order(track_frames)}
        current_frame = viewer.dims.current_step[0]
        overlay.text = track_status(track_frames, current_frame, n_points)

    update()  # features morajo obstajati, preden jih uporabi besedilo
    track.feature_defaults = {"order": 0}
    track.text = {"string": "{order}", "color": "white", "size": 9, "anchor": "upper_left"}
    # connect: pokliči update ob vsaki spremembi točk ali prikazanega posnetka
    track.events.data.connect(update)
    viewer.dims.events.current_step.connect(update)
    napari.run()  # čaka, dokler okno ni zaprto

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
    prompts_path.write_text(json.dumps(prompts, indent=1), encoding="utf-8")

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
