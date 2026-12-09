# Project 3: Tripod-Bracketed HDR (Nikon D5200)

Classical HDR pipeline for raw NEF brackets from a tethered Nikon D5200 on a
tripod. The noise model measured on this camera in Project 1 weights the merge.

## Problem

```
NEF bracket ──► load + calibrate ──► align ──► estimate actual shutter times
            ──► merge to radiance mosaic (noise-model weights, joint clipping)
            ──► demosaic + color ──► linear radiance map (.hdr / .npy)
            ──► tone map (global and local) ──► display PNG
```

## Results (headline)

Filled in after the night evaluation scene is scored. Until then every entry
is empty; the schema lives in `results3.template.json`.

| Quantity | Value |
|---|---|
| e(p) bracket B, M3 (shipped) | — |
| e(p) bracket B, single frame (B1) | — |
| Dynamic range, merge vs single | — / 14.0 stops |
| End-to-end time | — |
| Slowest stage | — |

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

That regenerates the sample figure once `sample/` holds a cropped bracket.
A full set is `python scripts/reproduce.py --set night`.

Run the pipeline on a bracket folder:

```bash
python -m hdr path/to/bracket --out validation/run
```

## Layout

```
src/isp/           # vendored Project 2 ISP (demosaic, color, calibration)
src/imaging/       # vendored helpers (raw IO, EXIF, photon transfer)
src/hdr/           # HDR load, align, merge, tone map, evaluation
scripts/           # one script per figure, plus reproduce and latency
calibration/       # D5200 defaults and maps copied from Project 2
images/            # NEFs gitignored; set.yaml and capture_log.md committed
sample/            # small committed crop bracket (added with the data)
tests/             # Step 20 checks
validation/        # json outputs and figures
results3.template.json
report/            # LaTeX report, statement, resume line
```
