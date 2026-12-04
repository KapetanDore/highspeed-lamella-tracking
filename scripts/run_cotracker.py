"""CoTracker3 (online) tracking of the `track` points along the front edge.

The online model only holds a 16-frame window, so memory stays constant with video
length (the offline model loads the whole video and used ~20 GB).

`track` points may be placed on several frames. Each frame's group must have the same
number of points, ordered root to tip. Every group is tracked forward and backward
(backward = online model on reversed frames); each output frame takes the group whose
prompt frame is nearest.
Output: analysis/<session>/cotracker.npz with `tracks` (T, N, 2) as (x, y) px,
`visible` (T, N) bool, `group_frames`, `source_group` (T,) and `first_frame`.

Usage: .venv/bin/python scripts/run_cotracker.py CCW_snap1 [first_frame last_frame]
"""

import sys
import time

from common import (  # before torch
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
    """Return frames start..stop-1 as a float tensor (1, t, 3, H, W) on `device`.

    Only this window is moved to the device, not the whole video.
    """
    window = torch.from_numpy(frames[start:stop]).to(device).float()  # (t, H, W)
    window = window[None, :, None]  # add batch and channel axes: (1, t, 1, H, W)
    # expand repeats the grey channel 3 times without copying memory: (1, t, 3, H, W)
    return window.expand(-1, -1, 3, -1, -1)


def track_from_first_frame(model, frames: np.ndarray, xy: np.ndarray, device: str):
    """Track points given on frames[0] through all frames, one window at a time.

    `xy` is (N, 2) as (x, y). Returns tracks (T, N, 2) and visible (T, N) bool.
    """
    n_frames = len(frames)
    # A CoTracker query is (frame, x, y); all points start on frame 0.
    start_frames = np.zeros(len(xy))
    queries = np.column_stack([start_frames, xy]).astype(np.float32)
    queries = torch.from_numpy(queries)[None].to(device)  # add batch axis: (1, N, 3)

    first_window = video_window(frames, 0, model.step * 2, device)
    model(video_chunk=first_window, is_first_step=True, queries=queries)
    # The model moves on by `step` frames and always sees a window of 2 x step frames.
    for window_start in range(0, max(n_frames - model.step, 1), model.step):
        window = video_window(frames, window_start, window_start + model.step * 2, device)
        tracks, visible = model(video_chunk=window)

    tracks = tracks[0, :n_frames].cpu().numpy()
    visible = visible[0, :n_frames].cpu().numpy().astype(bool)
    return tracks, visible


def track_group(model, frames: np.ndarray, t0: int, xy: np.ndarray, device: str):
    """Track one group placed on frame t0 (index into frames) forward and backward.

    Returns tracks (T, N, 2) and visible (T, N) for all frames.
    """
    forward_tracks, forward_visible = track_from_first_frame(model, frames[t0:], xy, device)
    # frames t0, t0-1, ..., 0; copy() because torch cannot use a reversed numpy view
    reversed_frames = frames[t0::-1].copy()
    backward_tracks, backward_visible = track_from_first_frame(model, reversed_frames, xy, device)
    # Backward results run t0 -> 0, so reverse them; frame t0 is taken from the backward pass.
    tracks = np.concatenate([backward_tracks[::-1], forward_tracks[1:]])
    visible = np.concatenate([backward_visible[::-1], forward_visible[1:]])
    return tracks, visible


def collect_groups(prompts: dict, first: int, last: int) -> dict:
    """Group the track points in frames first..last by frame.

    Returns {frame index relative to `first`: [(x, y), ...]} in click order.
    """
    groups = {}
    for t, x, y in prompts.get("track", []):
        if first <= t <= last:
            groups.setdefault(t - first, []).append((x, y))
    return groups


def nearest_group(n_frames: int, group_frames: np.ndarray) -> np.ndarray:
    """For every frame, return the index of the group whose prompt frame is nearest.

    On a tie the earlier group wins (argmin returns the first minimum).
    """
    source = []
    for frame in range(n_frames):
        distances = np.abs(frame - group_frames)
        source.append(np.argmin(distances))
    return np.array(source)


def main(session: str, first: int | None = None, last: int | None = None):
    """Track the `track` points of `session` in frames first..last; save cotracker.npz."""
    out_dir = analysis_dir(session)
    prompts = load_prompts(session)
    frames, first, last = load_frame_range(session, first, last)

    groups = collect_groups(prompts, first, last)
    if not groups:
        sys.exit(f"no track points in frames {first}-{last}")
    sizes = {}  # absolute frame -> number of points
    for t, points in groups.items():
        sizes[t + first] = len(points)
    if len(set(sizes.values())) > 1:
        sys.exit(f"every frame needs the same number of track points, got {sizes}")

    group_frames = np.array(sorted(groups))
    device = torch_device()
    model = CoTrackerOnlinePredictor(checkpoint=str(CHECKPOINT)).to(device)
    start = time.time()
    results = []  # one (tracks, visible) per group
    with MemoryGuard(), torch.inference_mode():  # inference_mode: no gradients, less memory
        for t0 in group_frames:
            xy = np.array(groups[t0], np.float32)
            results.append(track_group(model, frames, t0, xy, device))

    # Each frame uses the group whose prompt frame is nearest.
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
