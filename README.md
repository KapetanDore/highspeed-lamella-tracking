# StraightAir: front-edge tracking of a magnetic elastomer lamella

Per-frame geometry of the lamella's front edge from Photron high-speed video: centerline in mm,
tip position and angle, curvature, floor contact, with QC flags and uncertainties.

Each step is a separate command-line script in `scripts/`. Steps write their outputs to
`<outputs>/<session>/`, and the next step reads them. Every step can be rerun on its own.
Two QC steps (`check_masks.py`, then the QC columns of `refine2.py`) tell you when automatic
segmentation cannot be trusted, and walk you through fixing it.

Everything runs in the terminal. Questions are answered with `y` (yes) or `n` (no); Enter takes
the default shown in capitals (`[Y/n]`, `[y/N]`). A window opens only to click points or to view
masks (napari), and on request to show a picture or GIF. Without a terminal (pipes, CI, or
`STRAIGHTAIR_NONINTERACTIVE=1`), scripts take the default answers and never wait.

Comments and docstrings in the code are in Slovene; identifiers and terminal output are in English.

## Install

Python 3.12, from the cloned folder:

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

Model weights go to `models/` (not in git). A script that needs them prints the download command if they are missing:

```
models/sam2.1_hiera_tiny.pt    https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
models/sam2.1_hiera_small.pt   https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt
```

The device is chosen automatically: CUDA, then MPS, then CPU (`common.torch_device`).
`ffmpeg` is not needed: GIFs use the binary bundled with `imageio-ffmpeg` if none is on `PATH`.

Check the install (about 4 min on a Mac; 0 failed checks expected):

```
python tests/run_pipeline_test.py
```

## Folders

```
python scripts/configure.py
```

It asks for:
- **data folder**: one subfolder per session, each with Photron frames (12-bit TIFFs whose names end
  in a 6-digit frame number, `*000123.tif`) and the `.cihx` metadata file;
- **output folder**: Enter = `outputs/` in the cloned folder;
- **prefix**: optional, stripped from session folder names (`h5_w1_air_0-5HzCCW_snap1` -> `CCW_snap1`).

It saves the answers to `straightair.json` (local, not in git) and prints the sessions it found,
with the steps already done. `python scripts/configure.py --status` shows only the status. If no
data folder is set, the first script you run asks for it.

Every script takes the session as a short name, a full folder name or a path. Raw folders are
only read, never written.

Environment variables override `straightair.json` (used by the test): `STRAIGHTAIR_DATA`,
`STRAIGHTAIR_ANALYSIS` (outputs), `STRAIGHTAIR_PREFIX`, `STRAIGHTAIR_MEMORY_GB` (RAM limit, default 7;
heavy steps abort above it), `STRAIGHTAIR_NONINTERACTIVE=1`.

## References: masks without clicks

A reference bundle (`references/<name>.npz`) holds 3 frames of a checked session with their SAM 2
masks: lying, lifting and standing lamella. It also holds the root, the clicks (`prompts.json`)
the masks were made from, and a short note (lamella, light, setup). `references/<name>.png`
shows the frames. `run_sam2_ref.py` gives the frames and masks to SAM 2 as memory, so a new
session needs no clicks.

A reference works when the setup looks similar: same kind of lamella, light and magnification.
The camera crop may differ, and so may the side the lamella lies on (CW and CCW are mirrored
automatically). Keep one reference per setup:

```
python scripts/make_reference.py --list       # all references (also shown by configure.py --status)
python scripts/make_reference.py <checked session> --frames <lying> <lifting> <standing> --name <name> --note "<lamella, light, setup>"
```

`references/CCW_snap1.npz` comes with the repository: the IJS setup of December 2026, made from clicks on `CCW_snap1`.

Without `--ref`, `run_sam2_ref.py` lists the references and asks which one to use:

```
References (lies = side of the root where the lying lamella lies; mirrored automatically):
  #  name             source      frames        lies   size     created     note
  1  CCW_snap1        CCW_snap1   130 195 338   left   338x300  2026-12-09  w1 lamella in air, ...
  2  my_setup         run3_a      12 80 160     right  400x320  2027-01-15  thicker lamella, LED ring
Reference number [1]:
```

Without a terminal it takes `CCW_snap1`. To choose directly, use `--ref references/<name>.npz`.
`--ref <session>` reads the frames from a processed session instead of a bundle.

To make a reference for a new setup:
1. Click one session (`click_prompts.py`).
2. Run `run_sam2.py` on it.
3. Check it: `check_masks.py`, and look at the overlay GIF.
4. Run `make_reference.py` on that session.

## Pipeline

```
S=CCW_sweep1                     # PowerShell: $S = "CCW_sweep1"

python scripts/export_frames.py $S            # 12-bit TIFF -> <outputs>/$S/jpg/00000.jpg ... (8-bit, one contrast stretch per session)
python scripts/find_motion.py $S              # active frame range -> motion.json, checks/motion.png
python scripts/run_sam2_ref.py $S             # masks without clicks (asks: reference, active range)
python scripts/check_masks.py $S              # OK, or guides you through clicking (y/n)
python scripts/calibrate.py $S                # time, root, floor, scale (asks), mirroring -> calibration.json
python scripts/refine2.py $S                  # strip model fit -> centerlines_fit2.npz, frames_fit2.csv
python scripts/overlay.py $S --tag fit2       # overlay_fit2.mp4 / .gif (asks to open it)
```

Each script ends with the command for the next step.

Frame numbers in the scripts (`first last`, `--frames`) are indices of the exported JPEGs (0-based).
They are not camera frame numbers. Time is in `t_ms` of the output.

Range: without `first last`, `run_sam2_ref.py` and `run_sam2.py` use the active range from
`find_motion.py`. They ask first, and take the whole session when the lamella moves from the
first frame (sweeps, every 10th frame saved).

Existing outputs are overwritten only after a `y`, or with `--overwrite`.

### What each step does

| Script | Method | Output |
|---|---|---|
| `run_sam2_ref.py` | SAM 2.1 video predictor. The 3 frames of the reference bundle (lying, lifting, standing) with their verified masks are prepended and given as `add_new_mask` conditioning frames, then propagated through the target. The reference is shifted so that its root meets the target's root. The target root comes from a short probe pass on the first and last 8 frames. CW/CCW pairs are mirrored about the root. | `sam2_labels.npz`: `labels` (T, H, W) uint8, 0 background, 1 front edge, 2 blurred face |
| `check_masks.py` | per-frame checks on the edge mask (below) | `mask_qc.csv`, `mask_qc.json`, `checks/mask_qc.png` |
| `calibrate.py` | time from `.cihx`. Root = base of the standing strip in the masks, otherwise `root` clicks on the floor, otherwise the CoTracker still point. Floor from `floor` clicks, otherwise horizontal. Mirroring from masks. | `calibration.json` (every value with its `*_source`) |
| `refine2.py` | Strip of constant length L and thickness 2h, clamped at the root perpendicular to the floor. Tangent angle φ(s) is a cubic spline over 8 knots. Robust least squares (soft L1) on the signed distance of both sides to the mask edge, plus tip, mask-coverage, smoothness and free-tip terms. L and h are fitted on near-vertical frames, then fixed. Savitzky-Golay (window 5) in time on the knot angles, per run of valid frames. θ(s), κ(s) = dθ/ds and the tip angle come analytically from the spline. Tip σ comes from the Jacobian. | `centerlines_fit2.npz`, `frames_fit2.csv`, `calibration_fit2.json` |
| `overlay.py --tag fit2` | camera + mask + model outline, shape in mm, tip angle vs time | `overlay_fit2.mp4`, `overlay_fit2.gif` |

`run_sam2.py` makes masks from clicks (first session of a new setup, or a fix). Older steps, kept
for comparison: `run_cotracker.py`,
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

The session fails when more than 2 % of frames are flagged (`--max-flagged`). The script then
lists the flagged frames and asks, step by step:

```
Open the picture of flagged frames (mask_qc.png)? [Y/n]
Open the masks in napari to look through all frames (review.py)? [y/N]
Open the click tool now (click `edge` and `face`, e.g. on frames 137, 168, 182)? [y/N]
Run SAM 2 from the clicks on frames 118-338 now (overwrites sam2_labels.npz)? [Y/n]
```

In the click tool, click the front edge (`edge`), the blurred face (`face`) and debris (`bg`)
on 2 or 3 frames. Close the window to save `prompts.json`. SAM 2 then runs from the clicks
(`run_sam2.py`) and the masks are checked again. A session fixed this way can be made into a
reference for the other sessions of the same setup (see above).

### `run_sam2_ref.py`

- **Shift not estimated**: the shift is estimated from frames where the lamella stands. If it
  stands in neither the first nor the last 8 frames, the script asks for `DX DY` (px, reference
  root minus this session's root), or use `--shift DX DY`. Or click the session (above).
- **No CW/CCW in the session name**: it asks whether the lying lamella lies left of its root, and
  offers to open the first frame. Or use `--mirror yes|no`.

### `calibrate.py`

- **No root**: the lamella never stands in the masks and there are no clicks. It offers the click
  tool for `root` (where the strip is attached, on the floor) and two `floor` points.
- **Mirroring not detected**: it asks whether the lying lamella lies left of the root (`--mirror yes|no`).
- **Scale**: it asks for px/mm (Enter = 60, approximate), or use `--px-per-mm`. Measure it from a known length in the frame.
- **No `.cihx`**: it asks for the frame rate and skip factor (`--fps`, `--skip-frame`).

### `refine2.py` QC columns (`frames_fit2.csv`)

| Column | Meaning |
|---|---|
| `qc_ok` | 0 = do not use this frame (`no_mask` or `poor_fit`) |
| `qc_note` | `poor_fit`: RMS of the sides vs the mask edge > 3 px on the free part. `root_region_estimated`: bend > 30° within s/L < 0.15, where the inner bend is dark and missing from the mask, so the model is extrapolated there (the frame stays valid). `no_mask`: no mask. |
| `fit_rms_px`, `root_rms_px` | side-to-mask-edge RMS on the free part / root part |
| `tip_sigma_px` | 1σ of the tip position from the fit Jacobian (plain squares, no robust weights) |

Many `poor_fit` frames, or `L` (printed at the end) more than ~5 % off the same lamella in other
sessions, mean the masks are wrong in a way `check_masks.py` missed. Look at `overlay_fit2.gif`.

## Outputs (`<outputs>/<session>/`)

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
- **Session B**: a reference bundle is made from A (`make_reference.py`), and `run_sam2_ref.py`
  runs with it on the active range from `find_motion.py`. This covers mirroring and the reference
  shift. Checks: mask IoU against the truth, then the same checks as for A.

Outputs go to `tests/_work/`; your output folder is not touched. The scripts run without questions.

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
