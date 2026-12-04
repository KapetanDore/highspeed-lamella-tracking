"""Sledenje točk `track` vzdolž sprednjega roba s CoTracker3 (online).

Model online hkrati drži le okno 16 posnetkov, zato poraba pomnilnika ni odvisna od dolžine
videa (model offline naloži cel video in je porabil ~20 GB).

Točke `track` so lahko na več posnetkih. Skupina na vsakem posnetku mora imeti enako
število točk, urejenih od korena do konice. Vsaka skupina se sledi naprej in nazaj
(nazaj = model online na obrnjenih posnetkih); vsak izhodni posnetek vzame skupino,
katere posnetek s kliki je najbližji.
Izhod: analysis/<seja>/cotracker.npz s `tracks` (T, N, 2) kot (x, y) px,
`visible` (T, N) bool, `group_frames`, `source_group` (T,) in `first_frame`.

Uporaba: .venv/bin/python scripts/run_cotracker.py CCW_snap1 [first_frame last_frame]
"""

import sys
import time

from common import (  # pred torch
    MODELS,
    MemoryGuard,
    analysis_dir,
    load_frame_range,
    load_prompts,
    torch_device,
)

import numpy as np
import torch
from cotracker.predictor import CoTrackerOnlinePredictor

CHECKPOINT = MODELS / "cotracker3_online.pth"


def video_window(frames: np.ndarray, start: int, stop: int, device: str) -> torch.Tensor:
    """Vrne posnetke od start do stop-1 kot float tenzor (1, t, 3, H, W) na `device`.

    Na napravo se prenese samo to okno, ne cel video.
    """
    window = torch.from_numpy(frames[start:stop]).to(device).float()  # (t, H, W)
    window = window[None, :, None]  # doda osi za paket in kanal: (1, t, 1, H, W)
    # expand 3-krat ponovi sivi kanal brez kopiranja pomnilnika: (1, t, 3, H, W)
    return window.expand(-1, -1, 3, -1, -1)


def track_from_first_frame(model, frames: np.ndarray, xy: np.ndarray, device: str):
    """Sledi točkam, podanim na frames[0], skozi vse posnetke, okno za oknom.

    `xy` je (N, 2) kot (x, y). Vrne tracks (T, N, 2) in visible (T, N) bool.
    """
    n_frames = len(frames)
    # Poizvedba za CoTracker je (posnetek, x, y); vse točke začnejo na posnetku 0.
    start_frames = np.zeros(len(xy))
    queries = np.column_stack([start_frames, xy]).astype(np.float32)
    queries = torch.from_numpy(queries)[None].to(device)  # doda os za paket: (1, N, 3)

    first_window = video_window(frames, 0, model.step * 2, device)
    model(video_chunk=first_window, is_first_step=True, queries=queries)
    # Model se premakne za `step` posnetkov in vedno vidi okno 2 x step posnetkov.
    for window_start in range(0, max(n_frames - model.step, 1), model.step):
        window = video_window(frames, window_start, window_start + model.step * 2, device)
        tracks, visible = model(video_chunk=window)

    tracks = tracks[0, :n_frames].cpu().numpy()
    visible = visible[0, :n_frames].cpu().numpy().astype(bool)
    return tracks, visible


def track_group(model, frames: np.ndarray, t0: int, xy: np.ndarray, device: str):
    """Sledi eni skupini, postavljeni na posnetek t0 (indeks v frames), naprej in nazaj.

    Vrne tracks (T, N, 2) in visible (T, N) za vse posnetke.
    """
    forward_tracks, forward_visible = track_from_first_frame(model, frames[t0:], xy, device)
    # posnetki t0, t0-1, ..., 0; copy(), ker torch ne zna uporabiti obrnjenega pogleda numpy
    reversed_frames = frames[t0::-1].copy()
    backward_tracks, backward_visible = track_from_first_frame(model, reversed_frames, xy, device)
    # Rezultati nazaj tečejo od t0 do 0, zato jih obrnemo; posnetek t0 vzamemo iz prehoda nazaj.
    tracks = np.concatenate([backward_tracks[::-1], forward_tracks[1:]])
    visible = np.concatenate([backward_visible[::-1], forward_visible[1:]])
    return tracks, visible


def collect_groups(prompts: dict, first: int, last: int) -> dict:
    """Združi točke track v posnetkih od first do last po posnetkih.

    Vrne {indeks posnetka glede na `first`: [(x, y), ...]} v vrstnem redu klikov.
    """
    groups = {}
    for t, x, y in prompts.get("track", []):
        if first <= t <= last:
            groups.setdefault(t - first, []).append((x, y))
    return groups


def nearest_group(n_frames: int, group_frames: np.ndarray) -> np.ndarray:
    """Za vsak posnetek vrne indeks skupine, katere posnetek s kliki je najbližji.

    Ob enaki razdalji zmaga zgodnejša skupina (argmin vrne prvi minimum).
    """
    source = []
    for frame in range(n_frames):
        distances = np.abs(frame - group_frames)
        source.append(np.argmin(distances))
    return np.array(source)


def main(session: str, first: int | None = None, last: int | None = None):
    """Sledi točkam `track` seje `session` v posnetkih od first do last; shrani cotracker.npz."""
    out_dir = analysis_dir(session)
    prompts = load_prompts(session)
    frames, first, last = load_frame_range(session, first, last)

    groups = collect_groups(prompts, first, last)
    if not groups:
        sys.exit(f"no track points in frames {first}-{last}")
    sizes = {}  # absolutni posnetek -> število točk
    for t, points in groups.items():
        sizes[t + first] = len(points)
    if len(set(sizes.values())) > 1:
        sys.exit(f"every frame needs the same number of track points, got {sizes}")

    group_frames = np.array(sorted(groups))
    device = torch_device()
    model = CoTrackerOnlinePredictor(checkpoint=str(CHECKPOINT)).to(device)
    start = time.time()
    results = []  # en (tracks, visible) na skupino
    with MemoryGuard(), torch.inference_mode():  # inference_mode: brez gradientov, manj pomnilnika
        for t0 in group_frames:
            xy = np.array(groups[t0], np.float32)
            results.append(track_group(model, frames, t0, xy, device))

    # Vsak posnetek uporabi skupino, katere posnetek s kliki je najbližji.
    source = nearest_group(len(frames), group_frames)
    tracks_per_frame = []
    visible_per_frame = []
    for t, group in enumerate(source):
        group_tracks, group_visible = results[group]
        tracks_per_frame.append(group_tracks[t])
        visible_per_frame.append(group_visible[t])
    tracks = np.stack(tracks_per_frame)
    visible = np.stack(visible_per_frame)

    np.savez_compressed(out_dir / "cotracker.npz", tracks=tracks, visible=visible,
                        group_frames=group_frames + first, source_group=source, first_frame=first)
    print(f"{len(frames)} frames, {len(group_frames)} group(s) x {tracks.shape[1]} points "
          f"in {time.time() - start:.0f} s; visible fraction = {visible.mean():.2f}")


if __name__ == "__main__":
    arguments = sys.argv[1:]
    session = arguments[0]
    first = None
    last = None
    if len(arguments) > 1:
        first = int(arguments[1])
    if len(arguments) > 2:
        last = int(arguments[2])
    main(session, first, last)
