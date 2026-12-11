# Skupne funkcije: nastavitve zbirk, seje, posnetki, vprašanja y/n, omejitev pomnilnika.
# Uvozi pred torch (nastavi MPS).

import _thread
import json
import os
import re
import subprocess
import sys
import threading
from functools import lru_cache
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
SAM2_MODEL_FILES = {  # ime -> (konfiguracija v paketu sam2, checkpoint)
    "tiny": ("configs/sam2.1/sam2.1_hiera_t.yaml", MODELS / "sam2.1_hiera_tiny.pt"),
    "small": ("configs/sam2.1/sam2.1_hiera_s.yaml", MODELS / "sam2.1_hiera_small.pt"),
}
DATASETS_DIR = ROOT / "datasets"
SELECTION_PATH = DATASETS_DIR / ".selection.json"
DEFAULT_OUTPUT_DIR = ROOT / "outputs"
# Datoteke posnetkov se končajo s 6-mestno številko posnetka, npr. img_S0001000123.tif -> 000123.
FRAME_RE = re.compile(r"(\d{6})\.tif$")
MEMORY_LIMIT_GB = float(os.environ.get("STRAIGHTAIR_MEMORY_GB", "7.0"))


# ---------- vprašanja v terminalu ----------

def is_interactive() -> bool:
    # Vrne True, ko skripta teče v terminalu z vnosom (ne v cevi, testu ali GitHub Actions).
    if os.environ.get("STRAIGHTAIR_NONINTERACTIVE") == "1":
        return False
    return sys.stdin is not None and sys.stdin.isatty()


def read_answer(prompt: str) -> str:
    # Prebere vrstico iz terminala; Ctrl-D ali Ctrl-C skripto čisto ustavi (brez izpisa napake).
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        sys.exit("Aborted.")


def ask_yes_no(question: str, default: bool) -> bool:
    # Vpraša y/n v terminalu in vrne True za y. Prazen vnos ali neinteraktivno = default.
    hint = "[y/N]"
    if default:
        hint = "[Y/n]"
    if not is_interactive():
        answer_text = "n"
        if default:
            answer_text = "y"
        print(f"{question} {hint} -> {answer_text} (non-interactive)")
        return default
    while True:
        answer = read_answer(f"{question} {hint} ").lower()
        if answer == "":
            return default
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("Please answer y or n.")


def ask_text(question: str, default: str = "") -> str:
    # Vpraša za besedilo v terminalu; prazen vnos ali neinteraktivno vrne default.
    if not is_interactive():
        return default
    hint = ""
    if default != "":
        hint = f" [{default}]"
    answer = read_answer(f"{question}{hint}: ")
    if answer == "":
        return default
    return answer


def run_step(script: str, arguments: list) -> int:
    # Požene drugo skripto iz scripts/ z istim Pythonom (vnos in izpis ostaneta v terminalu); vrne izhodno
    # kodo.
    command = [sys.executable, str(ROOT / "scripts" / script)] + [str(argument) for argument in arguments]
    print(f"\n$ python scripts/{script} {' '.join(str(argument) for argument in arguments)}")
    return subprocess.run(command).returncode


def open_file(path: Path):
    # Odpre datoteko s privzetim programom sistema (gif, png, mp4); brez terminala samo izpiše pot.
    if not is_interactive():
        print(f"see {path}")
        return
    if sys.platform.startswith("win"):
        os.startfile(str(path))  # samo na Windows
    elif sys.platform == "darwin":
        subprocess.run(["open", str(path)])
    else:
        subprocess.run(["xdg-open", str(path)])


def choose_frame_range(session: str, first, last):
    # Vrne (first, last) za SAM 2: podan razpon, sicer aktivni del iz motion.json (find_motion.py).
    if first is not None:
        return first, last
    motion_path = session_file(session, "motion.json")
    if not motion_path.exists():
        print("No frame range given and no motion.json (run find_motion.py): using the whole session.")
        return None, None
    motion = json.loads(motion_path.read_text(encoding="utf-8"))
    if motion["first"] is None or motion["first"] == 0:
        print("The lamella moves from the first frame (or no motion found): using the whole session.")
        return None, None
    if ask_yes_no(f"Use the active range {motion['first']}-{motion['last']} from find_motion.py?", True):
        return motion["first"], motion["last"]
    return None, None


def confirm_overwrite(path: Path, overwrite: bool):
    # Konča skripto, če `path` obstaja in uporabnik ne potrdi prepisa (--overwrite ali y).
    if not path.exists() or overwrite:
        return
    if ask_yes_no(f"{path} exists. Overwrite?", False):
        return
    sys.exit("Not overwritten. Use --out <name> for a new file or --overwrite.")


def require_checkpoint(path: Path, url: str):
    # Konča z navodilom za prenos, če datoteke z utežmi modela ni.
    if path.exists():
        return
    sys.exit(f"Model weights not found: {path}\nDownload: curl -L -o {path} {url}")


# ---------- mape ----------

@lru_cache(maxsize=1)
def load_selection() -> dict:
    if SELECTION_PATH.is_file():
        return json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
    return {}


@lru_cache(maxsize=1)
def load_config() -> dict:
    dataset = active_dataset()
    if dataset is not None:
        path = DATASETS_DIR / f"{dataset}.json"
        if not path.is_file():
            sys.exit(f"Dataset configuration '{dataset}' is missing. Run: python scripts/configure.py")
        return json.loads(path.read_text(encoding="utf-8"))
    for path in (DATASETS_DIR / "straightair.json", ROOT / "straightair.json"):
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    return {}


def active_dataset() -> str | None:
    return os.environ.get("LAMELLA_DATASET") or load_selection().get("dataset")


def config_value(key: str, environment_name: str, legacy_name: str):
    run_config = os.environ.get("LAMELLA_RUN_CONFIG")
    if run_config is not None:
        return json.loads(run_config).get(key)
    # Izbrana zbirka ima prednost. Brez izbire delujejo tudi okoljske nastavitve.
    if active_dataset() is not None:
        return load_config().get(key)
    for name in (environment_name, legacy_name):
        if name in os.environ:
            return os.environ[name]
    return load_config().get(key)


def find_sessions(folder: Path) -> list:
    # Vrne urejen seznam podmap, ki vsebujejo posnetke *NNNNNN.tif (ena podmapa = ena seja).
    sessions = []
    if not folder.is_dir():
        return sessions
    for subfolder in sorted(folder.iterdir()):
        if not subfolder.is_dir():
            continue
        for path in subfolder.glob("*.tif"):
            if FRAME_RE.search(path.name):
                sessions.append(subfolder)
                break
    return sessions


def data_dir() -> Path:
    # Vrne mapo s surovimi sejami.
    value = config_value("data_dir", "LAMELLA_DATA_DIR", "STRAIGHTAIR_DATA")
    if value is None:
        sys.exit("No data folder set. Run: python scripts/configure.py (or set LAMELLA_DATA_DIR).")
    return Path(value)


def output_root() -> Path:
    # Vrne mapo z izhodi (straightair.json output_dir, privzeto <projekt>/outputs).
    value = config_value("output_dir", "LAMELLA_OUTPUT_DIR", "STRAIGHTAIR_ANALYSIS")
    if value is None:
        return DEFAULT_OUTPUT_DIR
    return Path(value)


def session_prefix() -> str:
    # Vrne predpono imen map sej, ki se odreže (privzeto prazno).
    value = config_value("session_prefix", "LAMELLA_SESSION_PREFIX", "STRAIGHTAIR_PREFIX")
    if value is None:
        return ""
    return value


def session_dir(session: str | None) -> Path:
    # Vrne mapo s surovimi podatki seje.
    data_folder = data_dir()
    if session is None:
        session = load_selection().get("session")
        if session is None:
            sys.exit("No session selected. Run: python scripts/configure.py, or pass a session name.")
        path = data_folder / session
        if not path.is_dir():
            sys.exit(f"Selected session '{session}' is missing. Run: python scripts/configure.py")
        return path.resolve()
    prefix = session_prefix()
    # Pot iz trenutne mape pride zadnja, da npr. outputs/CCW_snap1 ne prevlada nad surovo sejo.
    candidates = [data_folder / (prefix + session), data_folder / session, Path(session)]
    for path in candidates:
        if path.is_dir():
            return path.resolve()
    available = []
    for found in find_sessions(data_folder):
        name = found.name
        if prefix != "" and name.startswith(prefix):
            name = name[len(prefix):]
        available.append(name)
    sys.exit(f"Session '{session}' not found in {data_folder}. Available: {', '.join(available)}")


def short_name(session: str | None) -> str:
    # Vrne kratko ime seje, npr. 'CCW_snap1' (ime mape brez predpone).
    folder_name = session_dir(session).name
    prefix = session_prefix()
    if prefix != "" and folder_name.startswith(prefix):
        return folder_name[len(prefix):]
    return folder_name


def analysis_dir(session: str) -> Path:
    # Vrne <output_dir>/<kratko ime>/ za sejo; mapo ustvari, če manjka.
    path = output_root() / short_name(session)
    path.mkdir(parents=True, exist_ok=True)
    return path


def session_file(session: str, name: str) -> Path:
    # Vrne pot izhodne datoteke seje z imenom seje spredaj: session_file("CW_snap2", "frames_fit2.csv")
    # -> <output_dir>/CW_snap2/CW_snap2_frames_fit2.csv; "checks/motion.png" -> checks/CW_snap2_motion.png.
    # Ime, ki se že začne z "<seja>_", ostane (npr. --out CW_snap2_test.npz). Podmapo ustvari, če manjka.
    short = short_name(session)
    relative = Path(name)
    file_name = relative.name
    if not file_name.startswith(short + "_"):
        file_name = f"{short}_{file_name}"
    folder = analysis_dir(session) / relative.parent
    folder.mkdir(parents=True, exist_ok=True)
    return folder / file_name


def frame_number(path: Path) -> int:
    # Vrne 6-mestno številko posnetka s konca imena datoteke kot int.
    match = FRAME_RE.search(path.name)
    return int(match.group(1))


def frame_files(session: str) -> list[Path]:
    # Vrne TIFF posnetke seje, urejene po številki posnetka.
    files = []
    for path in session_dir(session).glob("*.tif"):
        if FRAME_RE.search(path.name):
            files.append(path)
    return sorted(files, key=frame_number)


def load_stack(session: str) -> np.ndarray:
    # Vrne surove 12-bitne posnetke kot tabelo (T, H, W) uint16 (~100 MB na sejo).
    frames = []
    for path in frame_files(session):
        frames.append(tifffile.imread(path))
    return np.stack(frames)


def to_uint8(stack: np.ndarray, lo_pct=0.5, hi_pct=99.5) -> np.ndarray:
    # Raztegne kontrast posnetkov v uint8 z enim razponom percentilov za celo sejo.
    step = max(1, len(stack) // 50)
    sample = stack[::step]
    low, high = np.percentile(sample, [lo_pct, hi_pct])
    scaled = (stack.astype(np.float32) - low) / (high - low)
    # Rezanje in množenje na mestu (out=..., *=), da ne nastane še ena kopija vseh posnetkov.
    np.clip(scaled, 0, 1, out=scaled)
    scaled *= 255
    return scaled.astype(np.uint8)


def jpg_files(session: str) -> list[Path]:
    # Vrne izvožene JPEG posnetke seje (analysis/<seja>/jpg/), urejene.
    jpg_dir = analysis_dir(session) / "jpg"
    return sorted(jpg_dir.glob("*.jpg"))


def load_jpgs(session: str) -> np.ndarray:
    # Vrne izvožene 8-bitne posnetke kot tabelo (T, H, W) uint8 (~40 MB na sejo).
    frames = []
    for path in jpg_files(session):
        frames.append(iio.imread(path))
    return np.stack(frames)


def load_frame_range(session: str, first: int | None, last: int | None):
    # Naloži izvožene posnetke od `first` do `last` (oba vključena).
    frames = load_jpgs(session)
    if first is None:
        first = 0
    if last is None:
        last = len(frames) - 1
    return frames[first : last + 1], first, last


def load_prompts(session: str) -> dict:
    # Vrne klike iz analysis/<seja>/<seja>_prompts.json: {ime plasti: [[t, x, y], ...]}.
    prompts_path = session_file(session, "prompts.json")
    return json.loads(prompts_path.read_text(encoding="utf-8"))


def torch_device() -> str:
    # Vrne 'cuda' (NVIDIA), 'mps' (Applov GPU) ali 'cpu', kar je na voljo (v tem vrstnem redu).
    import torch  # uvoz tukaj, da lahke skripte ne nalagajo torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def used_memory_gb() -> float:
    # Vrne pomnilnik, ki ga porablja ta proces, v GB.
    used = psutil.Process().memory_info().rss
    try:
        import torch

        if torch.backends.mps.is_available():
            used += torch.mps.driver_allocated_memory()
    except ImportError:
        pass
    return used / 1e9


class MemoryGuard:
    # Spremlja pomnilnik med težkim opravilom; uporaba: `with MemoryGuard(): ...`.
    # Nad limit_gb prekine glavno nit in ob izhodu sproži MemoryError; sicer izpiše vrh.
    def __init__(self, limit_gb: float = MEMORY_LIMIT_GB, interval_s: float = 0.5):
        self.limit_gb = limit_gb
        self.interval_s = interval_s
        self.peak_gb = 0.0
        self.exceeded = False
        self._stop = threading.Event()

    def _watch(self):
        # Meri pomnilnik, dokler ni ustavljena; nad mejo prekine glavno nit.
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
        # Zažene nit za spremljanje (daemon: ne drži Pythona pri življenju).
        watcher = threading.Thread(target=self._watch, daemon=True)
        watcher.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        # Ustavi spremljanje; ob preseženi meji sproži MemoryError, sicer izpiše vrh.
        self._stop.set()
        if self.exceeded:
            raise MemoryError(f"memory above {self.limit_gb} GB, job aborted")
        print(f"peak memory ~{self.peak_gb:.1f} GB (limit {self.limit_gb} GB)")
        gpu_peak_gb = cuda_peak_gb()
        if gpu_peak_gb is not None:
            print(f"peak GPU memory (CUDA) ~{gpu_peak_gb:.1f} GB")


def cuda_peak_gb():
    # Vrne največji pomnilnik grafične kartice NVIDIA, ki ga je zasedel torch (GB), ali None.
    if "torch" not in sys.modules:
        return None  # torch ni uvožen: skripta ga ne uporablja
    import torch

    if not torch.cuda.is_available():
        return None
    return torch.cuda.max_memory_allocated() / 1e9
