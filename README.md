# Project 3: Tripod-Bracketed HDR (Nikon D5200)

Classical HDR pipeline for raw NEF brackets from a tethered Nikon D5200 on a
tripod. The noise model measured on this camera in Project 1 weights the merge.

## Problem

```
NEF bracket ──► load + calibrate ──► align ──► estimate actual shutter times
            ──► merge to radiance mosaic (noise-model weights, joint clipping)
            ──► demosaic + color ──► linear radiance map (.hdr / .npy)
            ──► tone map (Durand local; Reinhard for comparison) ──► display PNG
```

## Results (headline)

Evaluation set `bracket_03_night_eval`, test bracket B, M3 at frozen
`lo=10` DN, `hi=0.85·S`. Tone map shipped: **Durand (local)** (decided on
`bracket_02_night`). Step 17 (time budget) skipped.

| Quantity | Value |
|---|---|
| e(p) bracket B, M3 (shipped) | 0.69 ± 0.29 % |
| e(p) bracket B, single frame (B1) | 3.8 ± 2.6 % |
| Dynamic range, merge vs single (SNR 1) | 25.0 / 13.7 stops |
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
tests/             # Step 20 checks (91 pass; budget prediction skipped)
validation/        # json outputs and figures
results3.template.json
report/            # LaTeX report, statement, resume line
```
