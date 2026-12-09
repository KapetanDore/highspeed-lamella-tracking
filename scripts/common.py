"""Skupne pomožne funkcije: poti sej, branje posnetkov, kliki in omejitev pomnilnika.

Ta modul uvozi PRED torch: nastavi okoljske spremenljivke za MPS.
Računalnik ima 18 GB skupnega RAM-a (glej CLAUDE.md, HARDWARE LIMITS).

Okoljske spremenljivke (vse neobvezne):
    STRAIGHTAIR_DATA        mapa s surovimi sejami (privzeto mapa projekta)
    STRAIGHTAIR_PREFIX      predpona imen map sej (privzeto 'h5_w1_air_0-5Hz')
    STRAIGHTAIR_MEMORY_GB   meja RAM-a za MemoryGuard v GB (privzeto 7)
    STRAIGHTAIR_ANALYSIS    mapa z izhodi (privzeto <projekt>/analysis; testi uporabijo svojo)
Seja je lahko kratko ime ('CCW_snap1'), celo ime mape ali pot do mape.
Izhodi so v <STRAIGHTAIR_ANALYSIS>/<kratko ime>/.
"""

import _thread
import json
import os
import re
import sys
import threading
from pathlib import Path

# Windows: izpis v datoteko ali cev sicer uporabi kodno stran cp1252, ki nima č, š, ž (UnicodeEncodeError).
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

# MPS javi napako zaradi pomanjkanja pomnilnika, namesto da bi ves sistem začel swapati.
# setdefault nastavi spremenljivko samo, če še ni nastavljena.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.4")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.3")  # mora biti <= high
# Operacije, ki jih MPS ne podpira, tečejo na CPU.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import imageio.v3 as iio
import numpy as np
import psutil
import tifffile

ROOT = Path(__file__).resolve().parent.parent  # mapa projekta
MODELS = ROOT / "models"
DATA_DIR = Path(os.environ.get("STRAIGHTAIR_DATA", str(ROOT)))  # mapa s surovimi sejami
SESSION_PREFIX = os.environ.get("STRAIGHTAIR_PREFIX", "h5_w1_air_0-5Hz")
ANALYSIS_DIR = Path(os.environ.get("STRAIGHTAIR_ANALYSIS", str(ROOT / "analysis")))  # mapa z izhodi
# Datoteke posnetkov se končajo s 6-mestno številko posnetka, npr. img_S0001000123.tif -> 000123.
FRAME_RE = re.compile(r"(\d{6})\.tif$")
MEMORY_LIMIT_GB = float(os.environ.get("STRAIGHTAIR_MEMORY_GB", "7.0"))


def session_dir(session: str) -> Path:
    """Vrne mapo s surovimi podatki seje.

    Sprejme pot do mape, celo ime mape v DATA_DIR ('h5_w1_air_0-5HzCCW_snap1')
    ali kratko ime ('CCW_snap1', doda se SESSION_PREFIX).
    Sproži FileNotFoundError, če mapa ne obstaja.
    """
    # Pot iz trenutne mape pride zadnja, da npr. analysis/CCW_snap1 ne prevlada nad surovo sejo.
    candidates = [DATA_DIR / (SESSION_PREFIX + session), DATA_DIR / session, Path(session)]
    for path in candidates:
        if path.is_dir():
            return path.resolve()
    raise FileNotFoundError(f"seja '{session}' ni najdena; iskano: {[str(path) for path in candidates]}")


def short_name(session: str) -> str:
    """Vrne kratko ime seje, npr. 'CCW_snap1' (ime mape brez SESSION_PREFIX)."""
    folder_name = session_dir(session).name
    if folder_name.startswith(SESSION_PREFIX):
        return folder_name[len(SESSION_PREFIX):]
    return folder_name


def analysis_dir(session: str) -> Path:
    """Vrne analysis/<kratko ime>/ za sejo; mapo ustvari, če manjka."""
    path = ANALYSIS_DIR / short_name(session)
    path.mkdir(parents=True, exist_ok=True)
    return path


def frame_number(path: Path) -> int:
    """Vrne 6-mestno številko posnetka s konca imena datoteke kot int."""
    match = FRAME_RE.search(path.name)
    return int(match.group(1))


def frame_files(session: str) -> list[Path]:
    """Vrne TIFF posnetke seje, urejene po številki posnetka.

    Predpone imen se med sejami razlikujejo, zato urejamo po številki, ne po imenu.
    """
    files = []
    for path in session_dir(session).glob("*.tif"):
        if FRAME_RE.search(path.name):
            files.append(path)
    return sorted(files, key=frame_number)


def load_stack(session: str) -> np.ndarray:
    """Vrne surove 12-bitne posnetke kot tabelo (T, H, W) uint16 (~100 MB na sejo)."""
    frames = []
    for path in frame_files(session):
        frames.append(tifffile.imread(path))
    return np.stack(frames)


def to_uint8(stack: np.ndarray, lo_pct=0.5, hi_pct=99.5) -> np.ndarray:
    """Raztegne kontrast posnetkov v uint8 z enim razponom percentilov za celo sejo.

    Piksli na percentilu `lo_pct` postanejo 0, piksli na `hi_pct` postanejo 255.
    Percentila sta ocenjena iz okoli 50 enakomerno razporejenih posnetkov.
    """
    step = max(1, len(stack) // 50)
    sample = stack[::step]
    low, high = np.percentile(sample, [lo_pct, hi_pct])
    scaled = (stack.astype(np.float32) - low) / (high - low)
    # Rezanje in množenje na mestu (out=..., *=), da ne nastane še ena kopija vseh posnetkov.
    np.clip(scaled, 0, 1, out=scaled)
    scaled *= 255
    return scaled.astype(np.uint8)


def jpg_files(session: str) -> list[Path]:
    """Vrne izvožene JPEG posnetke seje (analysis/<seja>/jpg/), urejene."""
    jpg_dir = analysis_dir(session) / "jpg"
    return sorted(jpg_dir.glob("*.jpg"))


def load_jpgs(session: str) -> np.ndarray:
    """Vrne izvožene 8-bitne posnetke kot tabelo (T, H, W) uint8 (~40 MB na sejo)."""
    frames = []
    for path in jpg_files(session):
        frames.append(iio.imread(path))
    return np.stack(frames)


def load_frame_range(session: str, first: int | None, last: int | None):
    """Naloži izvožene posnetke od `first` do `last` (oba vključena).

    None pomeni prvi oziroma zadnji posnetek seje.
    Vrne (frames, first, last), kjer sta first in last številki posnetkov.
    """
    frames = load_jpgs(session)
    if first is None:
        first = 0
    if last is None:
        last = len(frames) - 1
    return frames[first : last + 1], first, last


def load_prompts(session: str) -> dict:
    """Vrne klike iz analysis/<seja>/prompts.json: {ime plasti: [[t, x, y], ...]}."""
    prompts_path = analysis_dir(session) / "prompts.json"
    return json.loads(prompts_path.read_text(encoding="utf-8"))


def torch_device() -> str:
    """Vrne 'cuda' (NVIDIA), 'mps' (Applov GPU) ali 'cpu', kar je na voljo (v tem vrstnem redu)."""
    import torch  # uvoz tukaj, da lahke skripte ne nalagajo torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def used_memory_gb() -> float:
    """Vrne pomnilnik, ki ga porablja ta proces, v GB.

    To je RSS procesa plus pomnilnik, ki ga drži gonilnik MPS (skupni pomnilnik na Macu).
    Pomnilnik grafične kartice NVIDIA je ločen od RAM-a in tu ni štet (glej MemoryGuard).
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
    """Spremlja pomnilnik med težkim opravilom; uporaba: `with MemoryGuard(): ...`.

    Nit v ozadju vsakih `interval_s` sekund izmeri pomnilnik in si zapomni vrh.
    Nad `limit_gb` ustavi glavno nit, ob izhodu iz bloka `with` pa sproži MemoryError.
    Sicer na koncu izpiše največjo porabo pomnilnika.
    """

    def __init__(self, limit_gb: float = MEMORY_LIMIT_GB, interval_s: float = 0.5):
        self.limit_gb = limit_gb
        self.interval_s = interval_s
        self.peak_gb = 0.0
        self.exceeded = False
        self._stop = threading.Event()

    def _watch(self):
        """Meri pomnilnik, dokler ni ustavljena; nad mejo prekine glavno nit."""
        # wait() vrne False po izteku časa in True, ko je _stop nastavljen.
        while not self._stop.wait(self.interval_s):
            used = used_memory_gb()
            self.peak_gb = max(self.peak_gb, used)
            if used > self.limit_gb:
                self.exceeded = True
                # V glavni niti sproži KeyboardInterrupt, kar ustavi opravilo.
                _thread.interrupt_main()
                return

    def __enter__(self):
        """Zažene nit za spremljanje (daemon: ne drži Pythona pri življenju)."""
        watcher = threading.Thread(target=self._watch, daemon=True)
        watcher.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        """Ustavi spremljanje; ob preseženi meji sproži MemoryError, sicer izpiše vrh."""
        self._stop.set()
        if self.exceeded:
            raise MemoryError(f"memory above {self.limit_gb} GB, job aborted")
        print(f"peak memory ~{self.peak_gb:.1f} GB (limit {self.limit_gb} GB)")
        gpu_peak_gb = cuda_peak_gb()
        if gpu_peak_gb is not None:
            print(f"peak GPU memory (CUDA) ~{gpu_peak_gb:.1f} GB")


def cuda_peak_gb():
    """Vrne največji pomnilnik grafične kartice NVIDIA, ki ga je zasedel torch (GB), ali None."""
    if "torch" not in sys.modules:
        return None  # torch ni uvožen: skripta ga ne uporablja
    import torch

    if not torch.cuda.is_available():
        return None
    return torch.cuda.max_memory_allocated() / 1e9
