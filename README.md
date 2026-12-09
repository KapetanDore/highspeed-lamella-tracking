# sledenje sprednjemu robu lamele

## 1. Inštalacija

macOS / Linux:

```bash
git clone https://github.com/kuncgregor/highspeed-lamella-tracking.git
cd highspeed-lamella-tracking
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Windows z NVIDIA grafično kartico (CUDA)

CUDA toolkita ni treba nameščati, PyTorch ima CUDA že v sebi. Potrebuješ:

- **gonilnik NVIDIA**: `nvidia-smi` v PowerShellu mora zgoraj desno pokazati `CUDA Version: 13.2` ali več, sicer posodobi gonilnik (aplikacija NVIDIA ali nvidia.com/drivers);
- **Python 3.12** s python.org (ob namestitvi obkljukaj *Add python.exe to PATH*);
- **Git for Windows** (SAM 2 se namesti neposredno z GitHuba).

V PowerShellu:

```powershell
git clone https://github.com/kuncgregor/highspeed-lamella-tracking.git
cd highspeed-lamella-tracking
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1     # če zavrne: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

# 1. torch s CUDA, PRED requirements.txt
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 2. ostalo, brez prevajanja CUDA dodatka SAM 2
$env:SAM2_BUILD_CUDA = "0"
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

- Prvi `python -c` mora izpisati `True` in ime kartice. Če izpiše `False`, je problem v gonilniku.
- Zadnji mora izpisati `2.15.0+cu132 True`. Če piše `+cpu` ali `False`, ponovi korak 1 z `--force-reinstall --no-deps`.
- `SAM2_BUILD_CUDA=0` preskoči neobvezen CUDA dodatek SAM 2, ki bi ga sicer moral prevesti z Visual Studiom. Ta dodatek samo čisti majhne luknje v maskah, rezultati so uporabni tudi brez njega.
- Skripte same izberejo GPU: `cuda` na Windows, `mps` na Macu, sicer `cpu`.

### Brez NVIDIA kartice (samo CPU)

Na Windows z grafiko Intel ali AMD (in na starejšem Macu z Intelom) vse teče na procesorju. Namestitev je enaka kot zgoraj, samo **korak 1 izpustiš**:

```powershell
git clone https://github.com/kuncgregor/highspeed-lamella-tracking.git
cd highspeed-lamella-tracking
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
$env:SAM2_BUILD_CUDA = "0"
pip install -r requirements.txt
```

Rezultati so enaki, samo SAM 2 je počasnejši. Izmerjeno na procesorju Apple M (model `tiny`): ~1,6 s na posnetek, ~1,5 GB pomnilnika. Na običajnem prenosniku računaj nekaj sekund na posnetek, za aktivni del seje (~200 posnetkov) torej 10 do 20 minut. Ostale skripte so lahke in hitrost grafične kartice nanje ne vpliva.

### Uteži modela

Uteži (~150 MB) v mapo `models/` (v PowerShellu napiši `curl.exe` namesto `curl`):

```bash
mkdir models
curl -L -o models/sam2.1_hiera_tiny.pt https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
```

## 2. Konfiguracija

```bash
python scripts/configure.py
```

Vpraša za:

- **mapo s podatki**;
- **mapo za outpute:** Enter = `outputs/`
- **predpono imen map:** ni nujno.

Odgovore shrani v `straightair.json`. `python scripts/configure.py --status` pozneje pokaže, kaj je za katero sejo narejeno, in seznam referenc.

## 3. Vsaka seja (`S=ime_seje`)

|     |                                                                                                    | output                                                    | User                           |
| --- | -------------------------------------------------------------------------------------------------- | --------------------------------------------------------- | ------------------------------ |
| 1   | `python scripts/export_frames.py $S`                                                               | TIFF v JPEG                                               |                                |
| 2   | `python scripts/find_motion.py $S`                                                                 | aktivni del seje                                          |                                |
| 3   | `python scripts/run_sam2_ref.py $S`                                                                | maske roba in ploskve brez user inputov oznak na sliki    | referenca, aktivni del, prepis |
| 3a* | `python scripts/click_prompts.py $S`                                                               | kliki `edge` in `face` na 2 do 3 posnetkih (namesto 3)    | kliki v oknu                   |
| 3b* | `python scripts/run_sam2.py $S`                                                                    | maske roba in ploskve iz klikov (namesto 3)               | aktivni del, prepis            |
| 4   | `python scripts/check_masks.py $S`                                                                 | preveri maske                                             | ob napaki vodi skozi popravek  |
| 5   | `python scripts/calibrate.py $S`                                                                   | čas, koren, tla, merilo, zrcaljenje                       | merilo px/mm                   |
| 6   | `python scripts/refine2.py $S`                                                                     | model traku: konica, koti, ukrivljenost, stik s tlemi, QC |                                |
| 7   | `python scripts/overlay.py $S --tag fit2`                                                          | video in gif za pregled                                   |                                |
| 8*  | `python scripts/make_reference.py $S --frames <leži> <dviga> <stoji> --name <ime> --note "<opis>"` | nova referenca `references/<ime>.npz`                     | opis                           |

`*` = samo enkrat, ko delaš novo referenco (razdelek 5): namesto koraka 3 koraka 3a\* in 3b\*, na koncu še 8\*.

Odgovori so `y` ali `n`

**Rezultat:** `outputs/<seja>/frames_fit2.csv`, ena vrstica na posnetek:

- čas `t_ms`;
- konica v mm in px z negotovostjo;
- kot tetive in kot konice;
- največja ukrivljenost;
- konec stika s tlemi;
- `qc_ok` in `qc_note`.

Celotne središčnice (50 točk na posnetek) so v `centerlines_fit2.npz`.

## 4. Ko maske ne štimajo

`check_masks.py` izpiše NOT OK in po vrsti vpraša:

1. / odpre sliko sumljivih posnetkov;
2. / odpre orodje za klike: klikneš `edge` in `face` na 2 do 3 posnetkih in zapreš okno;
3. / požene SAM 2 iz klikov potem maske preveri seenkrat

## 5. Nova referenca (kalibracija) (enkrat na sejo meritev)

Ce imas drugacno lamelo ki zgleda drugace, svetlobo ali povečavo, za katero priložena referenca CCW_snap1 ne da dobrih mask. (najprej preveri z referenco ce dela ce ne pa to uporabis)

1. Eno sejo obdelaš po razdelku 3 s koraki z `*`: 1, 2, 3a\*, 3b\*, 4 do 7, nato 8\*.
2. Vse ostale seje te postavitve gredo brez klikov (razdelek 3, koraki 1 do 7). Pri koraku 3 izbereš to referenco s seznama.
