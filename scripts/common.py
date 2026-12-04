"""Shared helpers: session paths, frame loading, prompts and memory limits.

Import this module BEFORE torch: it sets the MPS environment variables.
The machine has 18 GB unified RAM (see CLAUDE.md, HARDWARE LIMITS).
"""

import _thread
import json
import os
import re
import threading
from pathlib import Path

# MPS raises an out-of-memory error instead of swapping the whole system.
# setdefault only sets a variable when it is not set yet.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.4")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.3")  # must be <= high
# Operations that MPS does not support run on the CPU instead.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import imageio.v3 as iio
import numpy as np
import psutil
import tifffile

ROOT = Path(__file__).resolve().parent.parent  # project folder
MODELS = ROOT / "models"
SESSION_PREFIX = "h5_w1_air_0-5Hz"
# Frame files end with a 6-digit frame number, e.g. img_S0001000123.tif -> 000123.
FRAME_RE = re.compile(r"(\d{6})\.tif$")
MEMORY_LIMIT_GB = 7.0


def session_dir(session: str) -> Path:
    """Return the raw data folder of a session.

    Takes 'CCW_snap1' or the full folder name 'h5_w1_air_0-5HzCCW_snap1'.
    Raises FileNotFoundError when the folder does not exist.
    """
    if session.startswith("h5_"):
        folder_name = session
    else:
        folder_name = SESSION_PREFIX + session
    path = ROOT / folder_name
    if not path.is_dir():
        raise FileNotFoundError(path)
    return path


def short_name(session: str) -> str:
    """Return the short session name, e.g. 'CCW_snap1'."""
    folder_name = session_dir(session).name
    return folder_name.replace(SESSION_PREFIX, "")


def analysis_dir(session: str) -> Path:
    """Return analysis/<short name>/ for a session; create it when missing."""
    path = ROOT / "analysis" / short_name(session)
    path.mkdir(parents=True, exist_ok=True)
    return path


def frame_number(path: Path) -> int:
    """Return the trailing 6-digit frame number of a frame file as an int."""
    match = FRAME_RE.search(path.name)
    return int(match.group(1))


def frame_files(session: str) -> list[Path]:
    """Return the frame TIFFs of a session, sorted by frame number.

    The file name prefixes differ between sessions, so we sort by the number, not the name.
    """
    files = []
    for path in session_dir(session).glob("*.tif"):
        if FRAME_RE.search(path.name):
            files.append(path)
    return sorted(files, key=frame_number)


def load_stack(session: str) -> np.ndarray:
    """Return the raw 12-bit frames as a (T, H, W) uint16 array (~100 MB per session)."""
    frames = []
    for path in frame_files(session):
        frames.append(tifffile.imread(path))
    return np.stack(frames)


def to_uint8(stack: np.ndarray, lo_pct=0.5, hi_pct=99.5) -> np.ndarray:
    """Contrast-stretch a stack to uint8 with one percentile range for the whole session.

    Pixels at the `lo_pct` percentile become 0, pixels at `hi_pct` become 255.
    The percentiles are estimated from about 50 evenly spaced frames.
    """
    step = max(1, len(stack) // 50)
    sample = stack[::step]
    low, high = np.percentile(sample, [lo_pct, hi_pct])
    scaled = (stack.astype(np.float32) - low) / (high - low)
    # Clip and multiply in place (out=..., *=), so no extra copy of the whole stack is made.
    np.clip(scaled, 0, 1, out=scaled)
    scaled *= 255
    return scaled.astype(np.uint8)


def jpg_files(session: str) -> list[Path]:
    """Return the exported JPEG frames of a session (analysis/<session>/jpg/), sorted."""
    jpg_dir = analysis_dir(session) / "jpg"
    return sorted(jpg_dir.glob("*.jpg"))


def load_jpgs(session: str) -> np.ndarray:
    """Return the exported 8-bit frames as a (T, H, W) uint8 array (~40 MB per session)."""
    frames = []
    for path in jpg_files(session):
        frames.append(iio.imread(path))
    return np.stack(frames)


def load_frame_range(session: str, first: int | None, last: int | None):
    """Load the exported frames `first`..`last` (both included).

    None means the first or the last frame of the session.
    Returns (frames, first, last) with first and last as frame numbers.
    """
    frames = load_jpgs(session)
    if first is None:
        first = 0
    if last is None:
        last = len(frames) - 1
    return frames[first : last + 1], first, last


def load_prompts(session: str) -> dict:
    """Return the clicks from analysis/<session>/prompts.json: {layer name: [[t, x, y], ...]}."""
    prompts_path = analysis_dir(session) / "prompts.json"
    return json.loads(prompts_path.read_text())


def torch_device() -> str:
    """Return 'mps' (Apple GPU) when available, otherwise 'cpu'."""
    import torch  # imported here so the light scripts do not load torch

    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def used_memory_gb() -> float:
    """Return the memory used by this process in GB.

    That is the process RSS plus the memory held by the MPS driver (unified memory).
    """
    used = psutil.Process().memory_info().rss
    try:
        import torch

        if torch.backends.mps.is_available():
            used += torch.mps.driver_allocated_memory()
    except ImportError:
        pass
    return used / 1e9


class MemoryGuard:
    """Watch memory while a heavy job runs; use it as `with MemoryGuard(): ...`.

    A background thread measures memory every `interval_s` seconds and keeps the peak.
    Above `limit_gb` it stops the main thread, and leaving the `with` block raises
    MemoryError. Otherwise the peak memory is printed at the end.
    """

    def __init__(self, limit_gb: float = MEMORY_LIMIT_GB, interval_s: float = 0.5):
        self.limit_gb = limit_gb
        self.interval_s = interval_s
        self.peak_gb = 0.0
        self.exceeded = False
        self._stop = threading.Event()

    def _watch(self):
        """Measure memory until stopped; interrupt the main thread above the limit."""
        # wait() returns False after the timeout and True once _stop is set.
        while not self._stop.wait(self.interval_s):
            used = used_memory_gb()
            self.peak_gb = max(self.peak_gb, used)
            if used > self.limit_gb:
                self.exceeded = True
                # Raises KeyboardInterrupt in the main thread, which stops the job.
                _thread.interrupt_main()
                return

    def __enter__(self):
        """Start the watching thread (daemon: it does not keep Python alive)."""
        watcher = threading.Thread(target=self._watch, daemon=True)
        watcher.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        """Stop watching; raise MemoryError if the limit was exceeded, else print the peak."""
        self._stop.set()
        if self.exceeded:
            raise MemoryError(f"memory above {self.limit_gb} GB, job aborted")
        print(f"peak memory ~{self.peak_gb:.1f} GB (limit {self.limit_gb} GB)")
