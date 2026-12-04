"""Shared helpers: session paths, frame loading and memory limits.

Import this module BEFORE torch: it sets the MPS environment variables.
The machine has 18 GB unified RAM (see CLAUDE.md, HARDWARE LIMITS).
"""

import _thread
import os
import re
import threading
from pathlib import Path

# MPS raises OOM instead of swapping the whole system; CPU fallback for missing MPS ops.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.4")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.3")  # must be <= high
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import imageio.v3 as iio
import numpy as np
import psutil
import tifffile

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
FRAME_RE = re.compile(r"(\d{6})\.tif$")
MEMORY_LIMIT_GB = 7.0


def session_dir(session: str) -> Path:
    """Accept 'CCW_snap1' or the full folder name."""
    name = session if session.startswith("h5_") else f"h5_w1_air_0-5Hz{session}"
    path = ROOT / name
    if not path.is_dir():
        raise FileNotFoundError(path)
    return path


def short_name(session: str) -> str:
    return session_dir(session).name.replace("h5_w1_air_0-5Hz", "")


def analysis_dir(session: str) -> Path:
    path = ROOT / "analysis" / short_name(session)
    path.mkdir(parents=True, exist_ok=True)
    return path


def frame_files(session: str) -> list[Path]:
    """Frame TIFFs sorted by the trailing 6-digit frame number (prefixes differ)."""
    files = [p for p in session_dir(session).glob("*.tif") if FRAME_RE.search(p.name)]
    return sorted(files, key=lambda p: int(FRAME_RE.search(p.name).group(1)))


def load_stack(session: str) -> np.ndarray:
    """Raw 12-bit frames as a (T, H, W) uint16 array (~100 MB per session)."""
    return np.stack([tifffile.imread(p) for p in frame_files(session)])


def to_uint8(stack: np.ndarray, lo_pct=0.5, hi_pct=99.5) -> np.ndarray:
    """Contrast-stretch with one global percentile range for the whole session."""
    lo, hi = np.percentile(stack[:: max(1, len(stack) // 50)], [lo_pct, hi_pct])
    out = (stack.astype(np.float32) - lo) / (hi - lo)
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def jpg_files(session: str) -> list[Path]:
    return sorted((analysis_dir(session) / "jpg").glob("*.jpg"))


def load_jpgs(session: str) -> np.ndarray:
    """Exported 8-bit frames as a (T, H, W) uint8 array (~40 MB per session)."""
    return np.stack([iio.imread(p) for p in jpg_files(session)])


def used_memory_gb() -> float:
    """Process RSS plus memory held by the MPS driver (unified memory)."""
    used = psutil.Process().memory_info().rss
    try:
        import torch

        if torch.backends.mps.is_available():
            used += torch.mps.driver_allocated_memory()
    except ImportError:
        pass
    return used / 1e9


class MemoryGuard:
    """Sample memory in a thread; abort the main thread above `limit_gb`; record the peak."""

    def __init__(self, limit_gb: float = MEMORY_LIMIT_GB, interval_s: float = 0.5):
        self.limit_gb, self.interval_s = limit_gb, interval_s
        self.peak_gb = 0.0
        self.exceeded = False
        self._stop = threading.Event()

    def _run(self):
        while not self._stop.wait(self.interval_s):
            used = used_memory_gb()
            self.peak_gb = max(self.peak_gb, used)
            if used > self.limit_gb:
                self.exceeded = True
                _thread.interrupt_main()
                return

    def __enter__(self):
        threading.Thread(target=self._run, daemon=True).start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        if self.exceeded:
            raise MemoryError(f"memory above {self.limit_gb} GB, job aborted")
        print(f"peak memory ~{self.peak_gb:.1f} GB (limit {self.limit_gb} GB)")
