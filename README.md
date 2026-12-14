# sledenje sprednjemu robu lamele

## 1. Inštalacija

### Windows (samo CPU)

Rabis:

- **Python 3.12**;
- **Git for Windows** (SAM 2 se namesti z GitHuba).

V PowerShellu:

```powershell
git clone https://github.com/kuncgregor/highspeed-lamella-tracking.git
cd highspeed-lamella-tracking
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1     # če zavrne: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
$env:SAM2_BUILD_CUDA = "0"
pip install -r requirements.txt
```

Brez CUDA traja analiza za del kjer se premika priblizno 20min na sejo posnetka.

### macOS / Linux

```bash
git clone https://github.com/kuncgregor/highspeed-lamella-tracking.git
cd highspeed-lamella-tracking
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Windows z NVIDIA grafično kartico (CUDA)

CUDA toolkita ni treba nameščati, PyTorch ima CUDA že v zraven.

Rabis:

- **driver NVIDIA**: `nvidia-smi` v PowerShellu mora zgoraj desno pokazati `CUDA Version: 13.2` ali več
- **Python 3.12**;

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

Izberi številko obstoječe zbirke ali `0` za novo zbirko. `python scripts/configure.py --new` odpre vnos nove zbirke neposredno. Vpiši enolično ime, nadrejeno mapo podatkov, mapo za izhode (Enter = `output/` v mapi podatkov) in po želji predpono imen sej. Nastavitve se samodejno shranijo v `datasets/<ime>.json`.

Iz oštevilčene tabele izberi sejo. Skripte nato uporabijo izbrano zbirko in sejo, tudi v novem terminalu. Uporabiš lahko tudi izrecno ime seje, kot v spodnji tabeli. `python scripts/configure.py --status` pokaže vse seje izbrane zbirke in označi aktivno sejo z `*`.

Za menjavo seje brez pozivov uporabi številko s tega seznama, npr. `python scripts/configure.py --session 3`.

### Samodejna obdelava sej

```bash
python scripts/auto_run.py
python scripts/auto_run.py --dataset straightair --ref references/CCW_snap1.npz --fps 9000 --scale 60
python scripts/auto_run.py --dataset straightair --sessions CCW_snap1 CW_sweep2
python scripts/auto_run.py --fps 9000 --scale 60 --snap-skip-frame 1 --sweep-skip-frame 10
```

Če v terminalu izpustiš `--sessions`, ukaz izpiše oštevilčene seje izbrane zbirke. Vpiši številke, ločene s presledki ali vejicami (npr. `1 3 5`), ali pritisni Enter za vse seje. Izbor po številkah deluje tudi z možnostmi `--dataset`, `--ref` in `--overwrite`.

Z `--sessions` lahko pri zagonu brez poziva izbereš seje po imenih iz `configure.py --status`. Pri izboru po številkah ali imenih se v izhodno mapo shrani poročilo `auto_run_review_selected.csv`.

Po izboru ukaz izvede korake 1–7 za vsako sejo brez dodatnih vprašanj, vse do videa MP4 in GIF-a. Obstoječe maske po privzetem znova preveri. Če jih želiš izdelati na novo, dodaj `--overwrite`. Če maske ne prestanejo preverjanja ali kateri od korakov odpove, ukaz označi sejo v poročilu in nadaljuje z naslednjo.

Zagon uporablja isto zbirko, izhodno mapo in kopijo reference do konca. Med obdelavo lahko v drugem terminalu izbereš drugo zbirko.

`--fps` poda snemalno frekvenco kamere, `--scale` pa merilo v pikah na milimeter. Brez `--fps` kalibracija prebere snemalno frekvenco iz `.cihx`. Brez `--scale` uporabi privzeto približno merilo in ga označi za pregled.

Če je bil shranjen vsak N-ti posnetek, nastavi `--snap-skip-frame N` za seje z oznako `snap` v imenu in `--sweep-skip-frame N` za seje z oznako `sweep`. Za ostale seje lahko podaš skupni `--skip-frame N`. Če intervala ne podaš, kalibracija uporabi vrednost iz `.cihx`, ob podanem `--fps` pa privzeto 1. Interval velja za izračun časa med shranjenimi posnetki.

Za model SAM 2.1 Small dodaj `--model small` in shrani uteži v `models/sam2.1_hiera_small.pt`. Privzeti model je `tiny`. Možnost deluje tudi pri `run_sam2.py` in `run_sam2_ref.py`.

Za zagon vseh sej v izhodni mapi zbirke odpri `auto_run_review.csv`. V stolpcu `status` poišči `review` (obdelano z opozorili) in `failed` (korak se je ustavil, obdelava drugih sej se je nadaljevala). Poročilo vsebuje razloge, število posnetkov, označenih pri preverjanju mask in prileganja, ter pot do dnevnika. Za pregled posameznih posnetkov uporabi `<seja>_mask_qc.csv`, sliko `checks/<seja>_mask_qc.png` ali stolpca `qc_ok` in `qc_note` v `<seja>_frames_fit2.csv`.

## 3. Vsaka seja (`S=ime_seje`)

Če si sejo izbral v `configure.py`, lahko `$S` izpustiš.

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
| 7   | `python scripts/overlay.py $S --tag fit2`                                                          | video in gif `<seja>_overlay_fit2.mp4/.gif`               |                                |
| 8*  | `python scripts/make_reference.py $S --frames <leži> <dviga> <stoji> --name <ime> --note "<opis>"` | nova referenca `references/<ime>.npz`                     | opis                           |

`*` = samo enkrat, ko delaš novo referenco (razdelek 5): namesto koraka 3 koraka 3a\* in 3b\*, na koncu še 8\*.

Odgovori so `y` ali `n`

Vse datoteke seje imajo ime seje spredaj (npr. `CW_snap2_frames_fit2.csv`), da se ve, katera seja je, tudi ko
datoteko kopiraš drugam (izjema je mapa `jpg/`, ki jo bere SAM 2).

**Rezultat:** `outputs/<seja>/<seja>_frames_fit2.csv`, ena vrstica na posnetek:

- čas `t_ms`;
- konica v mm in px z negotovostjo;
- kot tetive in kot konice;
- največja ukrivljenost;
- konec stika s tlemi;
- dolžina lamele `length_mm` na posnetek: privzeto se L prilega na vsakem posnetku (zglajena v času, največ ±5 %),
  zato konica sledi vrhu maske; ob hitrem dvigu se navidezna L spremeni za nekaj %. Z `--length fixed` (ali
  `LENGTH_MODE = "fixed"` na vrhu `refine2.py`) je L ena za celo sejo;
- `qc_ok` in `qc_note` (`poor_fit`, `tip_jump` = kot konice skoči glede na sosednje posnetke, `root_region_estimated`).

Celotne središčnice (50 točk na posnetek) so v `<seja>_centerlines_fit2.npz`.

## 4. Ko maske ne štimajo

Če želiš obdržati referenco in dodati popravke, odpri `click_prompts.py` za ciljno sejo, dodaj klike `edge`, `face` ali `bg` na problematičnih posnetkih in zapri okno. Nato ponovno poženi SAM 2 z isto referenco in možnostjo `--use-prompts`. Izbrani razpon mora vsebovati posnetke s kliki.

```bash
python scripts/run_sam2_ref.py CCW_snap1 --ref references/CCW_snap1.npz --use-prompts --out sam2_corrected.npz
python scripts/check_masks.py CCW_snap1 --file sam2_corrected.npz
```

Popravljene maske so v ločeni datoteki. Za zapis v običajno datoteko mask uporabi `--overwrite` brez `--out`.

`check_masks.py` izpiše NOT OK in po vrsti vpraša:

1. / odpre sliko sumljivih posnetkov;
2. / odpre orodje za klike: klikneš `edge` in `face` na 2 do 3 posnetkih in zapreš okno;
3. / požene SAM 2 iz klikov potem maske preveri seenkrat

## 5. Nova referenca (kalibracija) (enkrat na sejo meritev)

Ce imas drugacno lamelo ki zgleda drugace, svetlobo ali povečavo, za katero priložena referenca CCW_snap1 ne da dobrih mask. (najprej preveri z referenco ce dela ce ne pa to uporabis)

1. Eno sejo obdelaš po razdelku 3 s koraki z `*`: 1, 2, 3a\*, 3b\*, 4 do 7, nato 8\*.
2. Vse ostale seje te postavitve gredo brez klikov (razdelek 3, koraki 1 do 7). Pri koraku 3 izbereš to referenco s seznama.

## 6. Rezultati 16 sej (10. 12. 2026)

Seje `h5_w1_air_0-5Hz{CW,CCW}_{snap,sweep}{1..4}` (9000 fps, magnet 0,5 Hz), obdelane z referenco CCW_snap1 in
`refine2.py` s prosto dolžino. Merilo je približno (60 px/mm), tla privzeta vodoravna.

- `analysis/<seja>/`: `<seja>_frames_fit2.csv`, `<seja>_centerlines_fit2.npz`, `<seja>_calibration_fit2.json`.
- Videi in gifi vseh sej (`<seja>_overlay_fit2.mp4/.gif`) so zaradi velikosti v GitHub Release
  [`results-2026-12-10`](https://github.com/kuncgregor/highspeed-lamella-tracking/releases/tag/results-2026-12-10).

## 7. Povprečne trajektorije

```bash
python scripts/average_trajectories.py
```

Ukaz uporabi trenutno izbrano zbirko iz `configure.py` in prebere rezultate prileganja
`<seja>_centerlines_fit2.npz` ter `<seja>_frames_fit2.csv` iz njenih izhodnih podmap sej.
Grafe PNG in PDF ter tabeli CSV zapiše v `analysis/` znotraj izhodne mape zbirke.
Če je bil model shranjen z drugo oznako, podaj isto oznako z `--tag`.

- Ločene skupine so CW snap, CCW snap, CW sweep in CCW sweep. Za vsako sejo je čas nič prvi
  prehod konice čez polovico pokončne referenčne dolžine, navzgor pri snapu in navzdol pri sweepu.
  Za posamezno vrsto gibanja se uporabi presek časovnih območij vseh sej v obeh smereh.
- `average_shapes` prikazuje povprečne središčnice pri izbranih časih in pot konice v mm.
  Točke središčnic se ujemajo po deležu dolžine loka. Elipse na sredini in na konici kažejo
  en vzorčni standardni odklon v glavnih smereh raztrosa.
- `average_kinematics` prikazuje kot konice, velikost kotne hitrosti, predznačen kotni pospešek
  in relativno navidezno dolžino `100 × (L(t) / L_standing − 1)`. Odvoda kota se izračunata
  za vsako sejo posebej z lokalnim kubičnim prileganjem. Okni za odvajanje
  nastaviš z `--snap-window-ms` in `--sweep-window-ms` (privzeto približno 3,33 in 33,33 ms).
- Posnetki z `qc_ok = 0` so izločeni in pri interpolaciji ostanejo vrzeli. Pasovi na grafu
  označujejo ±1 vzorčni standardni odklon med ponovitvami. `average_kinematics.csv` vsebuje
  povprečje, standardni odklon in dejansko število ponovitev za vsako količino in čas, tudi za
  predznačeno kotno hitrost. `alignment.csv` vsebuje čas prehoda za vsako sejo pred poravnavo.
