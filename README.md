# StraightAir: sledenje sprednjemu robu lamele

Tako orodje uporablja kdorkoli, ki dobi dostop do repozitorija.

## Kaj potrebuješ

- Dostop do zasebnega repozitorija `kuncgregor/StraightAir` na GitHubu.
- Python 3.12.
- Grafično kartico NVIDIA (Windows) ali Mac z Apple Silicon. Na samem CPU SAM 2 teče ~13 s na posnetek, kar je ~50 min za eno snap sejo.
- Posnetke kamere Photron: ena mapa na sejo, v njej TIFF posnetki (ime se konča s 6-mestno številko) in datoteka `.cihx`.

## 1. Namestitev (enkrat)

```bash
git clone https://github.com/kuncgregor/StraightAir.git
cd StraightAir
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Na Windows najprej namestiš torch s podporo CUDA, nato `$env:SAM2_BUILD_CUDA = "0"` in šele potem `requirements.txt` (navodila so v datoteki).

Uteži modela (~150 MB) v mapo `models/`:

```bash
mkdir models
curl -L -o models/sam2.1_hiera_tiny.pt https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
```

## 2. Izbira map (enkrat)

```bash
python scripts/configure.py
```

Vpraša za:

- **mapo s podatki:** preveri jo in izpiše najdene seje;
- **mapo za izhode:** Enter = `outputs/` v klonu;
- **predpono imen map:** neobvezno.

Odgovore shrani v `straightair.json`. `python scripts/configure.py --status` pozneje pokaže, kaj je za katero sejo narejeno, in seznam referenc.

## 3. Vsaka seja (`S=ime_seje`)

| # | Ukaz | Kaj naredi | Kaj vpraša |
| --- | --- | --- | --- |
| 1 | `python scripts/export_frames.py $S` | TIFF v JPEG | |
| 2 | `python scripts/find_motion.py $S` | aktivni del seje | |
| 3 | `python scripts/run_sam2_ref.py $S` | maske roba in ploskve brez klikov | referenca, aktivni del, prepis |
| 4 | `python scripts/check_masks.py $S` | preveri maske | ob napaki vodi skozi popravek |
| 5 | `python scripts/calibrate.py $S` | čas, koren, tla, merilo, zrcaljenje | merilo px/mm |
| 6 | `python scripts/refine2.py $S` | model traku: konica, koti, ukrivljenost, stik s tlemi, QC | |
| 7 | `python scripts/overlay.py $S --tag fit2` | video in gif za pregled | ali odpre gif |

Odgovori so `y` ali `n`, Enter vzame privzeti odgovor. Vsak korak na koncu izpiše ukaz za naslednjega.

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

## 5. Nova postavitev (enkrat na postavitev)

Pomeni drugo lamelo, svetlobo ali povečavo, za katero priložena referenca CCW_snap1 ne da dobrih mask.

1. Eno sejo obdelaš s kliki: koraki 1 in 2, nato `click_prompts.py` in `run_sam2.py` namesto koraka 3, nato koraki 4 do 7.
2. Iz nje narediš referenco:

   ```bash
   python scripts/make_reference.py <seja> --frames <leži> <dviga> <stoji> --name <ime> --note "<opis>"
   ```

3. Vse ostale seje te postavitve gredo brez klikov. Pri koraku 3 izbereš to referenco s seznama.

## Stanje preverjanja

- Celotna veriga je preizkušena na Macu (umetne seje in prave seje).
- Na Windows je preizkušena (21/21 preverb, 9. 12. 2026), razen `click_prompts.py` in `review.py` (okna napari), ki ju samodejni test ne more odpreti.
