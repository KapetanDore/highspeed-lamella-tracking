# sledenje sprednjemu robu lamele

## 1. Inštalacija

```bash
git clone https://github.com/kuncgregor/StraightAir.git
cd StraightAir
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Na Windows najprej namestiš torch s podporo CUDA, nato `$env:SAM2_BUILD_CUDA = "0"` in šele potem `requirements.txt`

Uteži modela (~150 MB) v mapo `models/`:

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

| #   | Ukaz                                                                                               | output                                                    | User input                     |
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

1. ali odpre sliko sumljivih posnetkov;
2. ali odpre pregled v napari;
3. ali odpre orodje za klike: klikneš `edge` (rob) in `face` (ploskev) na 2 do 3 posnetkih in zapreš okno;
4. ali požene SAM 2 iz klikov; nato maske samo preveri znova.

## 5. Nova referenca (kalibracija) (enkrat na sejo meritev)

Ce imas drugacno lamelo ki zgleda drugace, svetlobo ali povečavo, za katero priložena referenca CCW_snap1 ne da dobrih mask. (najprej preveri z referenco ce dela ce ne pa to uporabis)

1. Eno sejo obdelaš po razdelku 3 s koraki z `*`: 1, 2, 3a\*, 3b\*, 4 do 7, nato 8\*.
2. Vse ostale seje te postavitve gredo brez klikov (razdelek 3, koraki 1 do 7). Pri koraku 3 izbereš to referenco s seznama.
