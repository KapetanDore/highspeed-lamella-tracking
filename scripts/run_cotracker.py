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

import json
import sys
import time
from collections import defaultdict

from common import MODELS, MemoryGuard, analysis_dir, load_jpgs  # before torch

import numpy as np
import torch
from cotracker.predictor import CoTrackerOnlinePredictor

CHECKPOINT = MODELS / "cotracker3_online.pth"


def device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def track_from_first_frame(model, frames: np.ndarray, xy: np.ndarray, dev: str):
    """Track points given on frames[0] through all frames, one window at a time."""
    n_frames = len(frames)

    def chunk(a, b):  # uint8 (t, H, W) -> float (1, t, 3, H, W) on device, only this window
        return torch.from_numpy(frames[a:b]).to(dev).float()[None, :, None].expand(-1, -1, 3, -1, -1)

    queries = torch.from_numpy(np.column_stack([np.zeros(len(xy)), xy]).astype(np.float32))
    model(video_chunk=chunk(0, model.step * 2), is_first_step=True, queries=queries[None].to(dev))
    for ind in range(0, max(n_frames - model.step, 1), model.step):
        tracks, visible = model(video_chunk=chunk(ind, ind + model.step * 2))
    return tracks[0, :n_frames].cpu().numpy(), visible[0, :n_frames].cpu().numpy().astype(bool)


def track_group(model, frames, t0, xy, dev):
    """Track one group placed on frame t0 (index into frames) forward and backward."""
    fwd_tracks, fwd_vis = track_from_first_frame(model, frames[t0:], xy, dev)
    bwd_tracks, bwd_vis = track_from_first_frame(model, frames[t0::-1].copy(), xy, dev)
    tracks = np.concatenate([bwd_tracks[::-1], fwd_tracks[1:]])
    visible = np.concatenate([bwd_vis[::-1], fwd_vis[1:]])
    return tracks, visible


def main(session: str, first: int | None = None, last: int | None = None):
    out_dir = analysis_dir(session)
    prompts = json.loads((out_dir / "prompts.json").read_text())
    frames = load_jpgs(session)
    first = 0 if first is None else first
    last = len(frames) - 1 if last is None else last
    frames = frames[first : last + 1]

    groups = defaultdict(list)  # prompt frame (relative to `first`) -> [(x, y)] root to tip
    for t, x, y in prompts.get("track", []):
        if first <= t <= last:
            groups[t - first].append((x, y))
    if not groups:
        sys.exit(f"no track points in frames {first}-{last}")
    sizes = {t + first: len(pts) for t, pts in groups.items()}
    if len(set(sizes.values())) > 1:
        sys.exit(f"every frame needs the same number of track points, got {sizes}")

    group_frames = np.array(sorted(groups))
    dev = device()
    model = CoTrackerOnlinePredictor(checkpoint=str(CHECKPOINT)).to(dev)
    start = time.time()
    results = []
    with MemoryGuard(), torch.inference_mode():
        for t0 in group_frames:
            results.append(track_group(model, frames, t0, np.array(groups[t0], np.float32), dev))

    # each frame uses the group whose prompt frame is nearest
    source = np.abs(np.arange(len(frames))[:, None] - group_frames[None]).argmin(axis=1)
    tracks = np.stack([results[g][0][t] for t, g in enumerate(source)])
    visible = np.stack([results[g][1][t] for t, g in enumerate(source)])

    np.savez_compressed(out_dir / "cotracker.npz", tracks=tracks, visible=visible,
                        group_frames=group_frames + first, source_group=source, first_frame=first)
    print(f"{len(frames)} frames, {len(group_frames)} group(s) x {tracks.shape[1]} points "
          f"in {time.time() - start:.0f} s; visible fraction = {visible.mean():.2f}")


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0], *(int(a) for a in args[1:3]))
