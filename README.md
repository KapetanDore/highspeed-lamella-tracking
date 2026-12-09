# StraightAir: front-edge tracking of a magnetic elastomer lamella

Per-frame geometry of the lamella's front edge from Photron high-speed video: centerline in mm,
tip position and angle, curvature, floor contact, with QC flags and uncertainties.

Each step is a separate command-line script in `scripts/`. Steps write their outputs to
`analysis/<session>/`, and the next step reads them. Every step can be rerun on its own.
Two QC steps (`check_masks.py`, then the QC columns of `refine2.py`) tell you when automatic
segmentation cannot be trusted and what to click to fix it.

Comments and docstrings in the code are in Slovene; identifiers are in English.

## Install

Python 3.12, from the project folder:

```
python -m venv .venv
```

| | macOS | Windows (PowerShell) |
|---|---|---|
| activate | `source .venv/bin/activate` | `.venv\Scripts\Activate.ps1` |
| torch | in `requirements.txt` (MPS) | first the CUDA build from pytorch.org, see `requirements.txt` |
| SAM 2 build | as is | `$env:SAM2_BUILD_CUDA = "0"` before `pip install` |

```
pip install -r requirements.txt
```

Model weights go to `models/` (not in git):

```
models/sam2.1_hiera_tiny.pt    https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
models/sam2.1_hiera_small.pt   https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt
```

The device is chosen automatically: CUDA, then MPS, then CPU (`common.torch_device`).
`ffmpeg` is not needed: GIFs use the binary bundled with `imageio-ffmpeg` if none is on `PATH`.

## Data

A session is one folder of Photron frames: 12-bit packed TIFFs whose names end in a 6-digit
frame number (`*000123.tif`), plus the `.cihx` metadata file (frame rate, skip factor, trigger frame).

| Environment variable | Default | Meaning |
|---|---|---|
| `STRAIGHTAIR_DATA` | project folder | folder that contains the session folders |
| `STRAIGHTAIR_PREFIX` | `h5_w1_air_0-5Hz` | prefix stripped from folder names (`h5_w1_air_0-5HzCCW_snap1` -> `CCW_snap1`) |
| `STRAIGHTAIR_MEMORY_GB` | `7` | RAM limit; heavy steps abort above it (`MemoryGuard`) |
| `STRAIGHTAIR_ANALYSIS` | `<project>/analysis` | output folder |

Every script takes the session as a short name, a full folder name or a path.
Outputs go to `<STRAIGHTAIR_ANALYSIS>/<short name>/`. Raw folders are only read, never written.

Rotation direction and mirroring: in a `CCW` session the lying lamella is left of the root.
`calibrate.py` detects the side from the masks. `run_sam2_ref.py` reads `CW`/`CCW` from the
session names. If a name contains neither, pass `--mirror yes|no`.

## Pipeline

```
S=CCW_sweep1                     # PowerShell: $S = "CCW_sweep1"

python scripts/export_frames.py $S            # 12-bit TIFF -> analysis/$S/jpg/00000.jpg ... (8-bit, one contrast stretch per session)
python scripts/find_motion.py $S              # prints the active frame range, checks/motion.png

# masks, no clicks: a verified reference session is used as SAM 2 memory
python scripts/run_sam2_ref.py $S [first last] [--ref CCW_snap1] [--ref-frames 130 195 338]
python scripts/check_masks.py $S              # exit code 0 = masks OK, 2 = see "When a check fails"

python scripts/calibrate.py $S [--px-per-mm 60]   # time, root, floor, scale, mirroring -> calibration.json
python scripts/refine2.py $S                  # strip model fit -> centerlines_fit2.npz, frames_fit2.csv
python scripts/overlay.py $S --tag fit2       # overlay_fit2.mp4 / .gif for a visual check
```

Frame numbers in the scripts (`first last`, `--ref-frames`) are indices of the exported JPEGs (0-based).
They are not camera frame numbers. Time is in `t_ms` of the output.

Snap sessions: run SAM 2 only on the active range from `find_motion.py`. Most frames are still, so
this saves time and avoids drift. Sweep sessions (every 10th frame saved) move from the start, so
run them whole.

### What each step does

| Script | Method | Output |
|---|---|---|
| `run_sam2_ref.py` | SAM 2.1 video predictor. 3 frames of the reference session (lying, lifting, standing) with their verified masks are prepended and given as `add_new_mask` conditioning frames, then propagated through the target. The reference is shifted so that its root meets the target's root. The target root comes from a short probe pass on the first and last 8 frames. CW/CCW pairs are mirrored about the root. | `sam2_labels.npz`: `labels` (T, H, W) uint8, 0 background, 1 front edge, 2 blurred face |
| `check_masks.py` | per-frame checks on the edge mask (below) | `mask_qc.csv`, `checks/mask_qc.png` |
| `calibrate.py` | time from `.cihx`. Root = base of the standing strip in the masks, otherwise `root` clicks on the floor, otherwise the CoTracker still point. Floor from `floor` clicks, otherwise horizontal. Mirroring from masks. | `calibration.json` (every value with its `*_source`) |
| `refine2.py` | Strip of constant length L and thickness 2h, clamped at the root perpendicular to the floor. Tangent angle φ(s) is a cubic spline over 8 knots. Robust least squares (soft L1) on the signed distance of both sides to the mask edge, plus tip, mask-coverage, smoothness and free-tip terms. L and h are fitted on near-vertical frames, then fixed. Savitzky-Golay (window 5) in time on the knot angles, per run of valid frames. θ(s), κ(s) = dθ/ds and the tip angle come analytically from the spline. Tip σ comes from the Jacobian. | `centerlines_fit2.npz`, `frames_fit2.csv`, `calibration_fit2.json` |
| `overlay.py --tag fit2` | camera + mask + model outline, shape in mm, tip angle vs time | `overlay_fit2.mp4`, `overlay_fit2.gif` |

Older steps, kept for comparison: `run_sam2.py` (SAM 2 from clicks), `run_cotracker.py`,
`centerline.py` (skeleton centerline, v1) and `refine.py` (strip model v1, root half a thickness
above the floor; use `calibrate.py --v1-root` for these).

## When a check fails

### `check_masks.py` (exit code 2)

| Flag | Meaning | Default limit |
|---|---|---|
| `empty` | no edge mask | |
| `area` | area differs from the session median | ±30 % (`--area-tolerance`) |
| `jump` | area differs from the median of 9 neighbouring frames (cap or dropout at the tip) | ±7 % (`--max-area-jump`) |
| `pieces` | largest connected piece < 97 % of the mask (debris, torn mask) | |
| `root` | mask farther than this from the root (wrong object) | 30 px (`--max-root-distance`) |
| `iou` | intersection over union with the previous frame | < 0.7 (`--min-iou`) |

The session fails when more than 2 % of frames are flagged (`--max-flagged`). The script prints
the flagged frames and the next steps:

1. Look at `checks/mask_qc.png`, or `python scripts/review.py $S` (napari), to confirm the mask is wrong.
2. `python scripts/click_prompts.py $S`: on 2 or 3 flagged frames, click `edge` (front edge) and
   `face` (blurred face), and `bg` on debris. Close the window to save `prompts.json`.
3. `python scripts/run_sam2.py $S first last` (masks from clicks), then `check_masks.py` again.

A session fixed this way becomes a reference for the other sessions of the same setup:
`run_sam2_ref.py <other session> --ref $S --ref-frames <lying> <lifting> <standing>`.
For a new setup (other lamella, light or camera position), do this once on one session. Then
run the other sessions with `--ref` pointing to it.

### `run_sam2_ref.py` stops with "Lamela na začetku ali koncu seje ne stoji"

The reference shift is estimated from frames where the lamella stands. If neither the first nor
the last 8 frames show it standing, give the shift yourself: `--shift DX DY` (px, reference minus
target root position). Or use a clicked session (above).

### `calibrate.py`

- **"Ni korena"**: there are no masks and no clicks. Run SAM 2 first, or click `root`.
- **Lamella never stands** (`root_source` is not `estimated_base_of_standing_strip`): click `root`
  (where the strip is attached, on the floor) and two `floor` points in `click_prompts.py`.
- **"Zrcaljenja ni mogoče določiti"**: pass `--mirror yes` if the lying lamella is left of the root.
- The scale `--px-per-mm` is a parameter (default 60, approximate). Set it from a known length in the frame.

### `refine2.py` QC columns (`frames_fit2.csv`)

| Column | Meaning |
|---|---|
| `qc_ok` | 0 = do not use this frame (`no_mask` or `poor_fit`) |
| `qc_note` | `poor_fit`: RMS of the sides vs the mask edge > 3 px on the free part. `root_region_estimated`: bend > 30° within s/L < 0.15, where the inner bend is dark and missing from the mask, so the model is extrapolated there (the frame stays valid). `no_mask`: no mask. |
| `fit_rms_px`, `root_rms_px` | side-to-mask-edge RMS on the free part / root part |
| `tip_sigma_px` | 1σ of the tip position from the fit Jacobian (plain squares, no robust weights) |

Many `poor_fit` frames, or `L` (printed at the end) more than ~5 % off the same lamella in other
sessions, mean the masks are wrong in a way `check_masks.py` missed. Look at `overlay_fit2.gif`.

## Outputs (`analysis/<session>/`)

`frames_fit2.csv`, one row per frame:

| Column | Unit | |
|---|---|---|
| `frame`, `t_ms` | -, ms | JPEG index; `frame` × skipFrame / recordRate (from `.cihx`) |
| `tip_x_mm`, `tip_y_mm` | mm | origin at the root, x along the lying lamella, y up from the floor |
| `tip_x_px`, `tip_y_px`, `tip_sigma_px` | px | image coordinates |
| `theta_chord_deg` | ° | root-to-tip chord vs the floor |
| `theta_tip_deg` | ° | tangent angle at the tip θ(L) |
| `kappa_max_per_mm` | 1/mm | max abs curvature along the strip |
| `contact_end_s_mm` | mm | arc length of the farthest point still on the floor (peel front); `nan` when lifted off |
| `root_bend_deg` | ° | bend within s/L < 0.15 |

`centerlines_fit2.npz`: `xy_mm`, `xy_px` (T, 50, 2), `theta_rad`, `kappa_per_mm` (T, 50), `s_mm` (50),
`t_s`, `L_mm`, `half_width_mm`, raw and smoothed knot angles, fit options.

## Test

```
python tests/run_pipeline_test.py [--skip-sam2]
```

It renders two synthetic sessions with a known shape, as Photron-like TIFFs with `.cihx`
(`tests/make_synthetic_session.py`):
- `syn_CCW_A`: 120 frames, CCW;
- `syn_CW_B`: 120 frames, CW, different camera crop.

Then it runs the pipeline and compares the results with the truth:
- **Session A** uses the true masks. Checks: `check_masks` passes on them and fails on deliberately
  broken masks; root, mirroring, L and tip error from `calibrate` and `refine2`; `overlay` writes
  the mp4 and GIF.
- **Session B** runs `run_sam2_ref.py` with A as the reference. This covers mirroring and the
  reference shift. Checks: mask IoU against the truth, then the same checks as for A.

Outputs go to `tests/_work/`. The project's `analysis/` is not touched.

The shape family is the model's own (8-knot spline), so this tests the pipeline, not the model bias.

Result on macOS (M-series, MPS), 2026-12-09:
- **A:** tip error median 0.20 px, max 2.6 px; L exact.
- **B:** SAM 2 IoU ≥ 0.97; reference shift dx -11 px, as constructed; tip error median 0.47 px, max 2.5 px.
- 255 s in total.

GitHub Actions (`.github/workflows/pipeline-test.yml`) runs the same test on `windows-latest`
(CPU) on every push to `main` that changes `scripts/`, `tests/` or `requirements.txt`. The CSV,
JSON and GIF outputs are uploaded as an artifact.

First Windows run, 2026-12-09: 19/19 checks passed, with the same numbers as on macOS. The test
took 36 min in total; SAM 2 alone took 35 min, about 13 s per frame on the CPU. Use an NVIDIA GPU
(CUDA) for real sessions: on the CPU a 220-frame snap session takes about 50 min.

## Resources

- RAM: heavy steps print their peak. `run_sam2_ref.py` (tiny model): ~3.4 GB and ~7 min for ~220
  frames on an M-series Mac with `--pause 0.3`. Use `--pause 0` on a dedicated GPU. `refine2.py`:
  ~0.4 GB, ~15 s per session.
- Run one heavy model at a time.
