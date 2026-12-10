# Project 3: Tripod-Bracketed HDR (Nikon D5200)

Classical HDR pipeline for raw NEF brackets from a Nikon D5200 on a tripod.
The noise model measured on this camera in Project 1 weights the merge.

![Single 1 s frame vs the shipped HDR render (bracket_02_night)](validation/readme_before_after.jpg)

*Left: the middle (1 s) frame of the night demo bracket, rendered with the same colour
path. Right: the 12-frame merge with the shipped Durand tone map. Bottom: 100 % crops; the
lamp-lit wall clips in the single frame and keeps its texture in the merge. Regenerate with
`python scripts/fig_readme.py`.*

## Problem

A single raw frame from this camera holds about 14 stops (Project 1). A lamp-lit room at
night spans more: the brightest LEDs (about 10⁶ DN/s) are roughly 10⁵ times brighter than the
darkest corners (about 6 DN/s), more than 17 stops. Bracketing the shutter time and merging the frames into one radiance map
recovers both ends, but only if the frames are aligned, their actual exposure times are
known, and clipped or noisy samples are weighted correctly.

![Pipeline](validation/pipeline.png)

*Orange steps use measurements of this camera. Source: `report/pipeline_tikz.tex` (build `report/pipeline_standalone.tex`).*

## Method

1. **Load and calibrate.** Each NEF becomes an RGGB mosaic (black level 0, checked by the
   linearity intercepts to about 1 DN). Saturation is measured per channel from the histogram
   pile-up (R/B 16383 DN, Gr/Gb 16199 DN, not the metadata 16383); a defect mask covers
   16,569 hot or dead sites.
2. **Align.** Every frame is measured against one session target with tiled, upsampled phase
   correlation on the Gr plane; untrusted or blurred frames are flagged; frames are warped per
   colour plane (bilinear).
3. **Estimate the actual shutter times** from adjacent-pair ratios on the data, anchored at 1 s.
   EXIF times are wrong by up to 8.7 % (15 and 30 s run long), which would cost 2.3 points of
   error (M3e).
4. **Merge on the mosaic** (M3): an inverse-variance weighted average of x/t with weights
   t²/(K·t·Φ̃ + σ_r²) from the Project 1 noise model (K = 0.4423 DN/e⁻, σ_r² = 1.01 DN²),
   cutting samples below `lo` = 10 DN or above `hi` = 0.85·S on the predicted value. The
   operating point was tuned on bracket A and frozen. Because the cuts sit on a prediction
   smoothed from a joint-clipped first pass, a moving object's ghost is almost free of false
   colour (10 pixels vs 55 for per-channel hat cuts); M3j, which drops whole 2×2 blocks, removes
   the rest.
5. **Demosaic and colour** once: Malvar–He–Cutler, bilinear near extreme contrast; white
   balance from a wall patch in the scene; Project 1's colour matrix.
6. **Tone map** with Durand–Dorsey (bilateral base/detail on log luminance; shipped) or
   extended Reinhard.

**Evaluation.** A many-frame tripod reference (four stacks: 1/60 s, 1/4 s, 4 s, 30 s; median
residual noise per site 1.18, 1.06, 0.35 and 0.32 %) scores each method by the noise-corrected
relative RMS error e(p) over 14 flat patches, against a single frame (B1), the best single frame
per patch (B2), and equal-weight (B3) and hat-weighted (M1) merges tuned on the same grid.

## What the evaluation found

- **The labelled shutter times are wrong, not the sensor.** 15 and 30 s run 8.4–8.7 % long and
  the short stops are powers of two; with the measured times the raw response is linear within
  about 1 % and the black level is right to about 1 DN. Using the EXIF times would cost more
  error (+2.3 points) than any other choice in the pipeline.
- **Weighting matters; the choice of weights does not.** Any weighted merge has 0.7 % error,
  half of an equal-weight merge's and a fifth of a single frame's; the noise-optimal weights tie
  the textbook hat weights.
- **Consecutive captures differ by more than noise** (about 0.6 % of the signal, 2 % at 30 s),
  which caps the merge's measured SNR near 150. Its cause was not identified.
- **Exposure fusion (Mertens) looks brighter** than the shipped Durand tone map, but it never
  forms radiance; Durand is a display of the measured radiance map, so it ships.

## Captures

All frames: Nikon D5200, AF-S DX 18–55 mm f/3.5–5.6G VR at 18 mm (VR off, manual focus,
taped), manual mode, **f/8, ISO 100** (auto ISO off), Active D-Lighting and long-exposure NR
off, raw NEF (+JPEG), heavy tripod, remote shutter release. There was no tether cable, so the
shutter time was changed by hand on the camera between frames; each touch could move the camera
slightly (up to about 1.5 px on the evaluation set, about 4.7 px during `bracket_02_night`), which
is why every frame is aligned before merging. Focus was checked at 100 % on the first and
last frame of every bracket. NEFs are not committed; each set's `capture_log.md`, `set.yaml`
and `rename_map.csv` are in `images/<set>/`.

| Set | Scene and light | Frames |
|---|---|---|
| `bracket_03_night_eval` (evaluation) | Closed room, LED lamps only, blackout curtains; one tripod setup | brackets A (tune) and B (test), 12 frames each, 1/60–30 s in 1-stop steps; reference stacks 20 × 1/60 s, 20 × 1/4 s, 23 × 4 s, 20 × 30 s; 4 × 1 s bookends; 7 × 2 s with a small object moved each frame; 2 × 30 s lens-cap darks |
| `bracket_02_night` (demo) | Lamp-lit room, coloured LED bulbs and strips, aquarium; blue LEDs clip even at 1/60 s | 34 frames, 1/60–30 s in 1/3-stop steps (12 whole stops merged), 4 bookends |
| `bracket_01_cloudy_day` (demo) | Dining room and window on a rainy day, plus room lamps; daylight fell up to 38 % at the window during the bracket | 34 frames, 1/60–30 s in 1/3-stop steps (12 whole stops merged), 4 bookends |

To reproduce with your own camera: shoot raw at fixed ISO and aperture, vary only the shutter
time (a tether or in-camera bracketing avoids touching the camera), keep 1 s bookends before and after the bracket, and write a `set.yaml` like the ones here.

## Results (headline)

Evaluation set `bracket_03_night_eval`, test bracket B, M3 at frozen
`lo=10` DN, `hi=0.85·S`. Tone map shipped: **Durand (local)** (decided on
`bracket_02_night`).

| Quantity | Value |
|---|---|
| e(p) bracket B, M3 (shipped) | 0.69 ± 0.29 % |
| e(p) bracket B, single frame (B1) | 3.8 ± 2.6 % |
| e(p) bracket B, hat-weighted merge (M1, tuned baseline) | 0.70 ± 0.29 % |
| e(p) bracket B, equal-weight merge (B3) | 1.38 ± 0.21 % |
| e(p) bracket B, M3 with EXIF times (M3e) | 2.99 ± 0.67 % |
| Paired M3 − M1 per patch | −0.011 pp, 95 % CI [−0.027, +0.006] (a tie, as predicted) |
| Measured noise, single frames (A−B) | 0.92–1.16 × the noise-model prediction |
| Measured SNR of the merge (A−B) | levels off at 140–155 (predicted up to about 300) |
| Dynamic range, merge vs single (SNR 1), predicted | 25.0 / 13.7 stops (≈24.1 with the measured 30 s dark noise) |
| End-to-end time, full res (11 frames, 6036×4020) | 37.1 ± 0.1 s |
| End-to-end time, 512² sample | 1.31 ± 0.08 s |
| Slowest stage (full res) | merge, 13.6 s (two weighted passes) |

## Environment

This folder does not ship a virtualenv. Create one yourself and install the
pinned packages:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

ExifTool must be on `PATH` (`PyExifTool` shells out to it).

## One-command reproduction

From this directory, after the environment above is active:

```bash
python scripts/reproduce.py --sample
```

That regenerates the sample figure from `sample/bracket.npz`.
For a processed set, `python scripts/reproduce.py --set bracket_02_night` (or `bracket_03_night_eval`) regenerates its tone-map, Mertens and demo figures from `outputs/` (run the Step 14 colour pass first; the NEFs are not in the repo).

Every figure in the report is regenerated by

```bash
python scripts/reproduce.py --report            # add --skip-raw without the NEFs
```

which runs `fig_linearity_times.py`, `fig_noise_ratio.py`, `fig_repeatability_report.py`,
`fig_joint_moving.py`, `fig_tonemap.py`, `fig_demo_pair.py`, `fig_failure_mertens_rings.py`
and `fig_failure_edge_fringe.py`. All but the joint-clipping and Mertens-ring figures (which
re-read the NEFs) use only the JSON and renders in `validation/` and `outputs/`. The pipeline
diagram is TikZ (`report/pipeline_tikz.tex`).

Run the pipeline on a set (default tone map: Durand local). The argument is a set
name under `images/` or any folder holding a `set.yaml` next to its NEFs; the merge
role comes from the `merge:` key, shifts from `validation/alignment_<set>.json` (else
`alignment.json`) and estimated times from `validation/shutter_times_<set>.json` (else
`shutter_times.json`). Without estimated times for the role it warns and falls back to
EXIF times, and `run.json` records which were used (`times_source`).

```bash
python -m hdr bracket_02_night --out validation/run
```

Or the committed sample crop:

```bash
python -m hdr sample --out validation/run_sample
```

## Layout

```
src/isp/           # vendored Project 2 ISP (demosaic, color, calibration)
src/imaging/       # vendored helpers (raw IO, EXIF, photon transfer)
src/hdr/           # HDR load, align, merge, tone map, evaluation, CLI
scripts/           # one script per figure, plus reproduce and latency
calibration/       # D5200 defaults and maps copied from Project 2
images/            # NEFs gitignored; set.yaml and capture_log.md committed
sample/            # committed 512×512 crop bracket (bracket.npz)
tests/             # unit and synthetic checks (98 pass)
validation/        # json outputs and figures
results3.template.json
report/            # LaTeX report, statement, resume line
```
