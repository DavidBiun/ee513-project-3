# Project 3 Construction Guide: Tripod-Bracketed HDR Pipeline (Nikon D5200, Track A)

David R. Biun, EE 513. Revised from the Nov 24 proposal. Updated Dec 9 (evening) with the captures as shot and the Step 6 calibration results.

**Status (Dec 10):** Steps 0, 6–16, 13b, 18–21 done; **Step 17 skipped**. **Shipped tone map: Durand (local).** Step 13b: paired M3−M1 is a tie (−0.011 ± 0.008 pp); A−B repeatability checks the noise model over 6.3 stops (11–904 DN/s). Day set omitted. Evening / ND8 not shot.

---

# Part 1: Overview

## 1.1 What is being built

A classical HDR pipeline for raw NEF brackets from a tethered Nikon D5200 on a tripod:

```
NEF bracket ──► load + calibrate ──► align ──► estimate actual shutter times
            ──► merge to radiance mosaic (noise-model weights; joint clipping as a switch for motion)
            ──► demosaic + color ──► linear radiance map (.hdr / .npy)
            ──► tone map (global and local) ──► display PNG
```

It is evaluated against many-frame tripod-average references, compared with single-exposure and naive-merge baselines, and packaged as a command-line tool with timing.

## 1.2 The one-sentence story (use it in the report)

> The noise model measured on this camera in Project 1 predicts the noise of every bracket frame. Using it to weight the merge gives a cleaner radiance map than the textbook hat-weighted merge; joint clipping across color channels removes the false color the guidelines warn about when something moves, at a measurable noise cost when nothing does; and the same model answers a practical low-light question: with 30 seconds of light, should you take one long frame, a burst, or a bracket?

Ambition items carried by this story:

1. **Noise model reused and validated.** The Project 1 gain and read noise are checked against the temporal statistics of the new reference stacks, then used to predict the merged map's noise.
2. **Joint cross-channel weights.** If any channel of a 2×2 Bayer block clips in a frame, the whole block is dropped from that frame, so all channels average the same frames. This removes false color under motion (M2, M3j) but throws away the other channels' best samples where one channel nears clipping, so on a static scene it costs noise (Step 12: 14 % of bracket A's sites lose more than 10 % SNR at the frozen operating point). The shipped noise-optimal merge (M3) therefore cuts per site; M3j is the motion-safe switch, and the report shows the trade-off.
3. **Noise-optimal (inverse-variance) weights vs. hat weights.** Shown with an ablation table and an SNR-vs-radiance curve.
4. **Off-label: "How should you spend 30 seconds of light?"** In a dim scene, a single 30 s frame, a 15 × 2 s burst and a 15+8+4+2+1 s bracket (all 30 s in total) are compared. The noise model predicts which wins at each brightness, and the measurement checks it. A **photon-count map** (photoelectrons per second per pixel) is folded in. **Skipped (Dec 9):** not shot; report states the omission (Step 21). Deliverables rest on ambitions 1–3.

## 1.3 What changed from the proposal

| Proposal                                                 | This plan                                                                                                                                                                                           | Why                                                                                                                                                          |
| -------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Baseline: tuned Mertens fusion                           | Quantitative baselines: single metered frame, per-patch best single frame, equal-weight merge. Mertens kept as a **display-space** comparison with default parameters                               | Mertens outputs a display image, not radiance, so the radiance metric cannot score it, and there was no criterion to tune it against                         |
| Metric: std/mean in flat patches "against" the reference | Noise-corrected relative RMS error of merge minus reference, per patch, plus an SNR-vs-radiance curve and dynamic range in stops                                                                    | The old metric mixed within-patch texture with error vs. reference. Differencing against the reference cancels texture, so patches no longer need to be flat |
| One reference stack (20–30 frames)                       | Four reference stacks as shot (1/60, 1/4, 4, 30 s), about 20 frames each                                                                                                                            | A single exposure cannot give a reference across the whole dynamic range                                                                                     |
| "Tuned on one bracket, fixed on the rest" with one scene | Brackets A (tune) and B (test) of the night evaluation scene, plus the day and evening sets                                                                                                         | There must be a "rest"                                                                                                                                       |
| Alignment implied                                        | Alignment run and shifts reported (Step 7)                                                                                                                                                          | The guidelines require it                                                                                                                                    |
| No capture log                                           | Capture log per experiment (template in Step 1)                                                                                                                                                     | The guidelines require it                                                                                                                                    |
| No reference residual noise                              | Reported (Step 13)                                                                                                                                                                                  | The guidelines require it                                                                                                                                    |
| EXIF shutter times                                       | Times estimated from data and compared with EXIF (Step 8)                                                                                                                                           | Nominal times are not actual times                                                                                                                           |
| One evaluation scene, unspecified light                  | The evaluation scene is `bracket_03_night_eval` (lamps only, blackout curtains). The day set is a demonstration set: a rainy-day bracket at f/8 (`bracket_01_cloudy_day`), with no ND filter needed | The headline numbers must not depend on a filter or the weather                                                                                              |

## 1.4 Decisions already made (override any of them)

- **ISO 100 for every frame.** That is the ISO of the Project 1 calibration.
- **Merge on the raw CFA mosaic, then demosaic once** with Project 2's Malvar–He–Cutler. This keeps the merge and the metric independent of demosaicing. Near extreme contrast (the bulb) MHC rings, so bilinear is used there (Step 14).
- **Global tone map:** extended Reinhard on luminance. **Local tone map:** Durand–Dorsey bilateral base/detail on log luminance.
- **Mertens:** OpenCV defaults, compared only in display space. The proposal's "tuned weights" claim is dropped.
- **Evaluation scene:** `bracket_03_night_eval`**.** Lamplight behind blackout curtains is the steadiest light available and needs no filter. One untouched setup holds brackets A and B, the reference stacks, the moving-object bracket and the darks. All headline numbers come from it.
- **Shutter times:** estimated from the data. EXIF is the starting guess and an ablation row.
- **Ghost removal for brackets is out of scope.** The moving-object bracket is shown as a documented failure, with and without joint weights.
- **Day set:** `bracket_01_cloudy_day`, rainy day, **f/8**, 1/60–30 s in 1/3-stop steps with four 1 s bookends. On a rainy day the window stays unclipped at f/8, 1/60 s (peak 9,221 DN), so the planned f/22 stand-in was dropped. The **ND8 reshoot is optional** (Step 22), worth it only on a sunny day for a higher-contrast set.
- **Second night scene:** `bracket_02_night`, a demonstration set (one 1/3-stop bracket, no reference stacks) with the largest dynamic range: more than 17 stops, and a bulb that clips even at 1/60 s.
- **Every set is described by a config file** (`images/<set>/set.yaml`). Nothing scene-specific is hard-coded, so a new set is a new config plus one command.
- **Files are renamed** `<role>_t<ms>_<shutter>[_k<index>]_<DSC number>` (for example `ref_t30000ms_30s_k08_DSC_0085.NEF`), with `rename_map.csv` in each folder. The DSC number keeps the shot order.
- **Saturation is per channel, from the histogram pile-up:** R and B 16383 DN, **Gr and Gb 16199 DN**. The metadata white level (16383) is wrong for green, and a single threshold would turn blown highlights magenta.
- **Defect mask = Project 1 map OR above 32 DN in both 30 s lens-cap darks:** 16,569 sites (0.07%), almost all warm pixels from a warm sensor at the end of a long session.
- **Light dips are corrected, not reshot.** Eleven eval-session frames are uniformly dimmer (about 6% at 4 s, 4% at 30 s, 2% at 1/4 s). Per-frame gain normalization fixes reference averages and the noise-model fit. The per-frame effective exposure absorbs it in merges.

## 1.5 Guideline compliance map

| Requirement (guidelines and course deliverables) | Where |
|---|---|
| Bracket by shutter time, not ISO | 1.7, Step 1 |
| Verify linearity: signal vs. time is a line through the origin; check black level | Step 8 |
| Merge is the weighted average from lecture 14 | Steps 10–12 |
| Tone map globally and locally, and say which you would ship | Step 15 |
| Align before merging | Step 7 |
| Lock focus and exposure and verify both ends of the bracket | Steps 1, 5 |
| Capture log per experiment | Step 1 (template), Steps 2–4 |
| Say when something is moving and show it; bracket false color | Steps 2, 11, 18; failure crop |
| Reference is a many-frame tripod average; report its residual noise | Steps 2, 13 |
| A number vs. a named baseline, with uncertainty | Step 13 |
| Operating point tuned on one bracket and held fixed | Step 13 |
| Deployed artifact with timing (mean ± std, first run discarded, slowest stage named) | Step 19 |
| Tests, sample data, README, one-command reproduction, commit history | Steps 0, 20, 21 |
| Three failure crops and a fabrication paragraph | Step 21 |
| Single PDF: report, decisions-and-verification statement, repo URL | Step 21 |

## 1.6 Evaluation design

**Reference.** Each evaluation patch is assigned to the reference stack (short, mid or long) that records it between 10% and 70% of saturation. Its reference radiance is the stack mean divided by that stack's estimated exposure time:

```
R(p) = mean_k x_k(p) / t_ref        (DN/s; same time scale as the merge, see Step 8)
```

**Primary metric: noise-corrected relative RMS error** per patch p (64×64 mosaic pixels, at least 8 patches covering the radiance range, computed per color plane):

```
e(p) = sqrt( mean[(M − R)²] − mean[σ²_R] ) / mean(R)
σ²_R = per-pixel temporal variance of the stack / (N · t_ref²)    (the reference's own residual noise)
```

Report it as mean ± std over patches. Because M − R cancels scene texture, patches do not need to be flat, but low-texture patches are still preferred since any residual misalignment turns texture into error.

**Secondary measures:**

- An **SNR-vs-radiance curve**: pixels binned by reference radiance, SNR = mean(R) / corrected RMS(M − R). Overlay the noise-model prediction `1/sqrt(Σ w)` (Step 12).
- **Dynamic range in stops:** from the radiance where SNR = 1 (and SNR = 10, "usable") up to the brightest radiance unclipped in the shortest frame. Compare with the 14.0 stops of a single frame from Project 1. Where the reference cannot reach the SNR = 1 point, label the value as predicted.

**Methods compared (ablation ladder):**

| # | Method | Role |
|---|---|---|
| B1 | Single metered frame (middle of the bracket) | Baseline: no HDR |
| B2 | Per-patch best single frame (oracle) | Baseline: best possible without merging |
| B3 | Equal-weight merge (clipped and floor values excluded) | Baseline: naive merge |
| M1 | Hat weights, per-channel clipping | Textbook merge |
| M2 | Hat weights, joint clipping | Ambition 2 |
| M3 | Noise-optimal weights, cuts on the prediction `t·Φ̃`, per site | Ambition 3 (shipped for static scenes) |
| M3j | M3 with joint 2×2-block cuts (no dilation) | Ambitions 2 + 3: false-color-safe under motion, noisier on a static scene (Step 12) |
| M3e | M3 with EXIF times instead of estimated | Shows what shutter-time estimation buys (+6.6 % on bracket A) |

**Operating point:** low-signal threshold `lo` (DN) and clip threshold `hi` (fraction of empirical saturation). Tune them on bracket A to minimize mean e(p) for each method, then freeze them for bracket B and for all other sets.

## 1.7 Camera facts and gotchas (reference section)

### Calibration carried over from Project 1 / Project 2 (`project_2/calibration/d5200_defaults.json`)

| Quantity | Value |
|---|---|
| CFA | RGGB |
| Black level (metadata) | 0 DN (floor-clipped in camera) |
| White level (metadata) | 16383 DN (**measured:** R, B 16383; Gr, Gb 16199, see below) |
| Conversion gain K (ISO 100) | 0.4423 DN/e⁻ (spread of fitted ratios 0.030) |
| Read noise | 2.27 e⁻ = **1.01 DN** (clipped-Gaussian fit) |
| Full well / single-frame DR | 37 040 e⁻ / 14.0 stops |
| Dark current | < 0.007 e⁻/s (negligible even at 30 s: < 0.2 e⁻) |
| Defective pixels | 8 at a 32 DN threshold (Project 1). **Dec 9, 30 s darks after a long session:** 16,567 warm pixels above 32 DN in both darks |

Noise model in DN for a pixel with mean μ (black-subtracted):

```
Var[x] = K·μ + σ_r²       K = 0.4423,  σ_r² ≈ 1.01 DN²
```

### Black level: floor-clipped at 0

The D5200 subtracts its black offset in camera and clips negatives, so there is no pedestal. Consequences:

- **Low-signal values are biased upward.** Near 0, the negative half of the read noise is missing, so the mean of a dark region overestimates its true value and its variance underestimates the model. The bias becomes negligible once μ is above roughly 3–5 σ, where σ = sqrt(K·μ + σ_r²) (about 5–10 DN at ISO 100). This is why `lo` exists, and why the linearity fit (Step 8) only uses patch means of at least about 20 DN, as Project 1 did (28 DN).
- **The intercept test still works.** For unclipped patches, a fitted intercept consistent with 0 confirms that the camera's black subtraction is right. A large positive intercept would mean residual offset.
- **The noise-model check (Step 9) will deviate below about 5 DN.** That deviation is the floor-clip signature, not a failure of the model. Show it and say so.
- Assert `black_level_per_channel == [0,0,0,0]` for every loaded file, so a changed setting can't slip through.

### Saturation level: measure it, don't trust 16383

- Find it empirically per channel: in a frame with a clipped region, take a histogram of the top few percent of values. The pile-up is `S_emp`. Compare it with 16383 and report both.
- **Measured (Dec 9,** `validation/saturation.json`**):** R 16383, Gr 16199, Gb 16199, B 16383 DN on the eval set. The two demo sets give Gr/Gb 16209–16214 DN: a 15 DN spread between sessions, which is negligible at `hi` = 0.9·S. Use the pile-up code, not the maximum: a handful of green sites (0.02%) read above 16199.
- Test clipping on **raw values before white balance**. WB gains of 1.58 (R) and 2.96 (B) would otherwise push unclipped red and blue values past any threshold.
- `hi` is a fraction of `S_emp` (start at 0.90) and is part of the operating point.
- **Selection bias near thresholds.** If a frame is rejected because its own noisy value crossed `hi` or `lo`, the values that survive are biased: low near the clip, high near the floor. Fix: decide inclusion with the **predicted** value `t_i·Φ̃` from a smoothed first-pass estimate (Step 12), and still hard-reject any site that actually reached saturation. This is cheap and worth a sentence in the report, and it has a unit test (Step 20).
- NEF compression: **Lossy (type 2)** on every frame. Near the top of the range the codes are 5 DN apart, far below shot noise (σ ≈ 85 DN at 16 000 DN). Harmless; one sentence in the report.

### Light flicker

- Mains-powered lights (incandescent faintly, many LEDs and fluorescents strongly) flicker at 120 Hz in the US. Exposures much shorter than about 1/60 s catch random phases of that cycle.
- Rule: **every frame lit by lamps is 1/60 s or longer.** All sets so far start at 1/60 s. The lamps in the night sets are **LED**.
- **Not flicker, but related: light dips.** The eval session also showed slow, uniform dips (Step 8, "Light dips"). They last seconds, not milliseconds, so the 1/60 s floor doesn't prevent them; per-frame gain normalization does.
- 1/60 s is not fully safe either. If the shutter actually runs at 1/64 s (Step 8), the exposure covers about 1.9 flicker periods, and the leftover fraction of a period can change brightness by a few percent under a strongly modulated LED. **Measure it:** frame-to-frame jitter of the mean level in the 1/60 s reference stack under lamplight (Step 8). If lamp-lit patches jitter by more than about 1% at 1/60 s, raise the floor to 1/30 s for lamp-lit scenes, or report the jitter as a noise term.
- The noise-model fit in Step 9 includes a quadratic term `q·μ²`. Flicker and shutter jitter both add variance proportional to μ², so a nonzero `q` is their signature.

### Actual vs. nominal shutter times

- Nikon labels its 1-stop sequence 1/60, 1/30, 1/15, 1/8, 1/4, 1/2, 1, 2, 4, 8, 15, 30 s. The actual times are probably close to powers of two (1/64, 1/32, …, 16, 32 s), so the 15 s vs. 1 s ratio may be 16, not 15. That is a 6.7% radiance error, which shows up as a seam wherever the merge hands off between frames. Short mechanical exposures can also be off by more.
- The merge uses **estimated relative exposure times** from overlapping well-exposed pixels (Step 8). EXIF times are the initial guess and the M3e ablation row.
- **Linearity vs. shutter error diagnostic:** plot the fractional residual from the linear fit against t for every patch. If all patches share the same residual at a given t, it's the shutter. If the residual depends on signal level, it's the sensor.
- The reference stacks must use the **same** time scale as the merge, or a time error becomes metric error.

### Other camera settings that will bite

| Setting | Value | Why |
|---|---|---|
| Mode | M | Fixed aperture and time |
| Auto ISO sensitivity control | **OFF** | In M it can still float the ISO and silently break the bracket |
| ISO | 100 | Matches calibration |
| Lens VR switch | **OFF** | VR on a tripod can drift or shift the image between frames |
| Focus switch | **M** (manual) | A tethered capture can otherwise trigger AF |
| Focus and zoom rings | Taped after focusing | Zoom creep, accidental bumps |
| Active D-Lighting | OFF | Raw exposure must be exactly what was set |
| Long exposure NR | OFF | Dark-frame subtraction doubles capture time and changes the noise |
| Image quality | NEF (RAW), add a small JPEG only if you want previews | — |
| White balance | A fixed preset, never Auto (the day set used Cloudy) | Raw values don't change, but Auto changes the as-shot gains and the preview histogram from frame to frame |
| Exposure delay / mirror | Exposure delay mode if available, or shoot from live view (mirror already up) | Mirror slap blurs 1/15–1 s frames |
| Lens | Clean front element and filter | A smudge spreads glare over the dark regions |

## 1.8 Code reused from earlier projects

Vendor (copy) rather than import across projects, so the Project 3 repo runs on its own. Note the source commit in a header comment.

| From | Use |
|---|---|
| `project_2/src/isp/io.py` (`load_raw`, `load_rggb`, `align_to_rggb`, `as_shot_wb_gains`) | NEF loading in RGGB order |
| `project_2/src/isp/burst.py` (`align_mosaic_stack`, `residual_noise_dn`, `quarter_rgb`) | Alignment, reference residual noise |
| `project_2/src/isp/calibration.py` + `calibration/d5200_defaults.json`, `d5200_maps.npz` | Gain, read noise, CCM, WB, defect map, shading |
| `project_2/src/isp/pipeline.py` (demosaic, CCM, tone stages) | Demosaicing the merged mosaic, and rendering single frames for the Mertens baseline |
| `project_2/src/isp/noise.py` (`add_poisson_gaussian_dn`) | Synthetic brackets for tests |
| `project_2/src/imaging/photon_transfer.py` (`fit_ptc`, `clipped_gaussian`) | Noise-model validation |
| `project_2/src/imaging/exif.py` | Exposure time, ISO, f-number |
| `project_2/scripts/measure_latency.py` | Timing harness |

> **Watch out (Project 2 alignment):** `align_mosaic_stack` warps the full Bayer mosaic with bilinear interpolation. For any shift that isn't an even whole number of pixels, that mixes neighboring color sites. In Project 3, warp each color plane separately (quarter-resolution, shift `dx_g, dy_g`), or skip warping when every shift is under 0.1 px, which is likely on a tethered tripod.

## 1.9 Repo layout

The `project_3/` folder already has `calibration/ development/ images/ scripts/ src/ validation/`.

```
project_3/
├── README.md                 # problem, diagram, results table, one-command repro
├── pyproject.toml / uv.lock  # same uv setup as Project 2
├── .gitignore                # images/**/*.NEF|nef|JPG|jpg, latex_build/, validation/align_cache/
├── calibration/              # d5200_defaults.json, d5200_maps.npz (copied)
├── images/                   # NEF/JPG ignored; capture_log.md, set.yaml, rename_map.csv committed per set
│   ├── bracket_01_cloudy_day/  # day demo: rainy, f/8, 1/3-stop, 4 bookends (shot)
│   ├── bracket_02_night/       # night demo: 1/3-stop, >17 stops, no references (shot)
│   ├── bracket_03_night_eval/  # EVALUATION: brackets A/B, 4 ref stacks, moving, darks (shot)
│   ├── budget/                 # time-budget experiment (template only; shoot after dark)
│   ├── evening/                # optional (template only)
│   └── day_nd8/                # optional ND8 reshoot (template only)
├── sample/                   # small committed crop bracket (.npz, a few MB) + its EXIF table
├── src/
│   ├── isp/                  # vendored from Project 2
│   └── hdr/
│       ├── io.py             # bracket loading, EXIF table, assertions
│       ├── calib.py          # empirical saturation, defect + hot-pixel mask
│       ├── align.py          # one session target, tiled phase correlation, blur check, per-plane warp
│       ├── exposure.py       # actual-time estimation, bookend drift, jitter
│       ├── merge.py          # equal, hat, joint mask, optimal weights, predicted variance
│       ├── noise.py          # temporal PTC fit from stacks
│       ├── evaluate.py       # reference, patches, e(p), SNR curve, DR
│       ├── color.py          # Step 14: defect fill, demosaic (MHC + bilinear near extreme contrast), WB, highlight neutralize, CCM, save
│       ├── tonemap.py        # Reinhard, Durand–Dorsey, sRGB encode
│       ├── config.py         # load/validate images/<set>/set.yaml
│       ├── budget.py         # off-label: time-budget strategies, predictions, photon map
│       └── cli.py            # `python -m hdr`
├── scripts/                  # one script per figure/table + reproduce.py + measure_latency.py
├── tests/
├── validation/               # json outputs + figures
├── results3.template.json / results3.json
├── report/                   # LaTeX report, statement, failure crops
└── development/              # proposal, guidelines, this guide
```

---

# Part 2: Step-by-Step Build Guide

Captures come first: code can be written later, but a scene can't be photographed again after the fact. Steps 1–5 are capture steps. The rest can be done in order, and each produces a figure, table or test for the report.

**Order of work (status as of Dec 9 evening):**

1. ✅ Step 0 (repo, stubs, configs) and Step 1 (prep).
2. ✅ Day set (Step 3): `bracket_01_cloudy_day`.
3. ✅ Night demo: `bracket_02_night`. Shot as a single bracket before the full session was understood; kept as a demo set.
4. ✅ Night evaluation session (Step 2): `bracket_03_night_eval`.
5. ✅ Step 6 (loading and calibration).
6. ✅ Step 7 (alignment).
7. ✅ Steps 8–13 on `bracket_03_night_eval` (linearity and times, noise model, merges, evaluation; operating point frozen).
8. ⏭ **Time-budget experiment** (Step 4, Step 17): **skipped** (not shot).
9. ✅ Steps 14–16, 18–21. Demo `bracket_02_night` prepared; ship Durand; day set omitted.
10. ⏭ Step 18: prepare `bracket_02_night`, then the day set (alignment, effective times, Step 14), tone maps and Mertens on both, **ship decision**.
11. ⏭ Step 19: CLI and timing. Step 20: the two remaining tests (synthetic recovery; smoke on `sample/`). Step 21: figures, report, packaging.
12. ⏭ Step 17 skipped.
13. Optional: evening set; ND8 day reshoot (Step 22).

## Step 0: Repo setup (do it now, before shooting)

1. Write `.gitignore` **before the first commit**: `images/**/*.NEF`, `images/**/*.nef`, `images/**/*.JPG`, `images/**/*.jpg` (not all of `images/`: each set's `set.yaml`, capture log and rename map must be committed, or nobody can rerun the scripts), `*.npy` outside `sample/`, `latex_build/`, `.venv/`, `__pycache__/`, `.pytest_cache/`.
2. Copy `pyproject.toml` from Project 2 and trim it (no torch or onnx needed): numpy, scipy, rawpy, opencv-contrib-python, scikit-image, PyExifTool, matplotlib, pytest.
3. Vendor `project_2/src/isp` into `src/isp` and copy the calibration files.
4. Make the first commit and push to `github.com/DavidBiun/ee513-project-3`. The repo has no commits yet, and the course asks for commit history spread over the project, so commit after every step below.
5. **Per-set config** (`src/hdr/config.py`). Each set folder gets a `set.yaml`, and every script takes a set name rather than paths or coordinates:

```yaml
name: day_nd8
role: demo                 # eval | demo | budget
folder: images/day_nd8
aperture: 11               # asserted against EXIF
filter: ND8                # none | ND8; informational, appears in figures
frames:                    # roles from the capture log; files not listed are ignored
  bookend: [DSC_0101.NEF, DSC_0114.NEF]
  bracket_A: [DSC_0102.NEF, ..., DSC_0113.NEF]
wb_patch: [y0, x0, y1, x1] # neutral patch in mosaic coordinates, or "daylight"
crops:                     # named crops reused by every figure
  window_edge: [y0, x0, y1, x1]
  shadow: [y0, x0, y1, x1]
patches: null              # eval sets only: list of [y0, x0, y1, x1] + assigned ref stack
operating_point: validation/operating_point.json   # frozen after Step 13; shared by all sets
```

If the tripod stays in place between two sessions of the same scene, the crop boxes carry over unchanged.

`config.py` (as built) accepts `role` ∈ {eval, demo, budget}, and every key under `frames` must be a **non-empty** list. Notes about missing frames go in comments, not empty keys. Extra frame roles (`bracket_full`, `bracket_third`, `dim`, `warmup`, …) are allowed and carry the bookkeeping. In the two demo sets, bookend 3 doubles as the 1 s bracket step, because every 1 s frame there was shot as a bookend.

**File naming (after each capture):** `<role>_t<ms>_<shutter>[_k<index>]_<DSC number>.NEF` (and `.JPG`), for example `bracketA_t04000ms_4s_DSC_0010.NEF` or `ref_t30000ms_30s_k08_DSC_0085.NEF`. Shutter labels use a hyphen for the slash (`1-60s` = 1/60 s). `rename_map.csv` in each folder maps old → new and, for stacks, gives each frame's gain relative to its stack median.

## Step 1: Capture preparation

**Gear:** D5200 with the 18–55 VR, a heavy tripod, laptop with digiCamControl and a USB cable, gaffer tape, a lens cloth. An ND8 52 mm filter only for the optional sunny-day reshoot; nothing else is needed. Bring a spare battery, or run on AC: the reference stacks and the time-budget experiment are long.

**Camera:** apply the settings table in 1.7. Then:

1. Compose. Pick one focal length and tape the zoom ring.
2. In live view, magnify to 100% on the main subject, focus manually, and tape the focus ring.
3. Choose the aperture: **f/8** for every set (the rainy day included); **f/11 + ND8** only for an optional sunny-day reshoot. Keep it constant within a set.
4. **Tether test:** fire two frames from digiCamControl at different shutter times. Confirm that both NEFs land on the laptop, that the EXIF ExposureTime differs, and that ISO = 100 in both. Use digiCamControl's bracketing feature if you trust it, or set each time by hand in the app. Either way, the camera is never touched.
5. **Find the bracket range** (1-stop steps from this list: 1/60, 1/30, 1/15, 1/8, 1/4, 1/2, 1, 2, 4, 8, 15, 30 s):
   - Shortest: the brightest region you care about is not blinking in the highlight display. JPEG-based blinkies clip before the raw does, so this is conservative. Never shorter than 1/60 s.
   - Longest: the darkest region you care about is clearly above black on the histogram, or 30 s.
   - Write down any specular highlights (the sun, bare bulbs) that clip even in the shortest frame. They will be excluded and called out.

**Capture log template.** One per set, saved as `images/<set>/capture_log.md` and committed:

```markdown
# Capture log: <set name>
Date, start–end time:
Camera: Nikon D5200, AF-S DX 18–55 f/3.5–5.6G VR @ __ mm, VR OFF, MF (taped)
Control: digiCamControl v__ over USB, laptop __
Settings: M, ISO 100 (Auto ISO OFF), f/__, NEF (compression: __), ADL OFF, LENR OFF, WB Daylight
Filter: none / ND8 (brand, model)
Support: tripod __, exposure delay / live view: __
Scene: what is in frame; brightest region; darkest region; known clipped speculars
Light: sun / sky (clear, overcast) / lamps (type: incandescent, LED, fluorescent)
Moving: what moved, in which frames
Focus check: first frame ✓ / last frame ✓ (100% zoom), by: __
Frames:
| # | file | role (bookend / bracket A / ref-short / …) | nominal t | clock time |
Notes / anomalies:
```

## Step 2: Capture the evaluation scene

> **Shot Dec 9, 14:10–14:39, as** `bracket_03_night_eval` **(120 frames):** bookend → bracket A (12 whole stops) → bookend → reference stacks 20 × 1/60 s, 20 × 1/4 s, 23 × 4 s, 20 × 30 s → bookend → bracket B (12) → bookend → moving (7 × 2 s) → 2 × 30 s darks. **Four** reference stacks rather than three, because the scene spans more stops than three stacks 4 stops apart can cover. Everything has to come from **one untouched setup**: the reference is compared to the merge pixel by pixel.

**The evaluation scene is the night set**: lamps only, steady light, no filter needed. Choose a composition with real dynamic range: a lamp (shade or bulb) in frame, a lit tabletop, and a dark corner or a dark doorway. The lamps flicker, so keep every frame at 1/60 s or longer (1.7); the 1/60 s reference stack measures how much that matters. Bookends must agree within 0.5% (Step 5). If they don't (a lamp warming up, someone opening a door), find the cause and reshoot the bracket.

Sequence (same composition throughout, nothing touched):

1. **Bookend** frame at the middle exposure.
2. **Bracket A:** every step from shortest to longest.
3. **Bookend.**
4. **Reference stacks:** 20 frames each at exposures about 4 stops apart (as shot: 1/60 s, 1/4 s, 4 s, 30 s; adjust so every region of interest is between 10% and 70% of saturation in at least one stack). Include the 1/60 s stack even if it isn't strictly needed. Under lamplight it is the flicker measurement.
5. **Bookend.**
6. **Bracket B:** identical to A.
7. **Bookend.**
8. **Moving-object bracket:** 5–7 frames across the range, with something moving (a desk fan, a hand waving a colored card, a swinging object on a string). Log what moved and in which frames. In a still room, *you* make the change: what breaks a merge is a scene that differs **between frames**, so moving a colored object between shots works. Put it near the lamp, where channels clip at different exposures. Shoot it last, before the darks, so a bumped tripod can't spoil the stacks.
9. **Two lens-cap darks** at the longest exposure, for the hot-pixel mask.

## Step 3: Capture the day and evening sets

These are window scenes with indoor and outdoor light. If a day set will be reshot (ND8) or paired with an evening set, keeping the same tripod position makes the best side-by-side figures, and the `set.yaml` crop boxes carry over. Mark the leg positions with tape on the floor. For each set: bookend, bracket, bookend.

- **Day (shot,** `bracket_01_cloudy_day`**):** rainy day, f/8, WB Cloudy, 1/60–30 s in 1/3-stop steps (34 frames + four 1 s bookends). The 1/60 s frame peaks at 9,221 DN, so the window is unclipped. The bookends show the rainy light moving: 1.000, 0.921, 0.824, 0.865 (`validation/bookend_drift.json`, common mask), so down to −17.6% within two minutes. The per-frame effective exposure absorbs that (Step 8). DSC_0025 was deleted (camera touched); 1/8 s was shot twice.
- **Day ND8 reshoot (optional):** only on a sunny day. ND8 on, f/11. See Step 22.
- **Evening (dusk, today):** no filter, f/8. Light changes during the bracket. That's useful: the drift behaves like scene motion and is the natural demonstration for joint weights (Step 11). Shoot the bracket as quickly as digiCamControl allows, and keep the bookends.

## Step 4: Capture the time-budget experiment (off-label) [ON HOLD]

**On hold (Dec 9)** with Step 17; not shot. Kept as written in case there is time at the end.

**Question:** with a fixed 30 s of total exposure, which gives the cleanest image at each brightness: one long frame, a burst of short frames, or a bracket?

**Scene:** a **dim** room at night, much darker than the evaluation scene. For example, one small lamp turned away or shaded, or light from a doorway, so the frame spans three regimes:

- deep shadows that collect only tens of electrons in 30 s (read noise matters),
- midtones that are well exposed in 30 s,
- a bright region (the lamp or a lit wall) that **clips in a 30 s frame** but not in 1 s.

The same tripod, f/8 and ISO 100 throughout. Choose the room light level with a test 30 s frame: the bright region should clip, and the darkest region should be only a few DN above black.

**Strategies, each totalling 30 s nominal:**

| ID | Frames | Combined with |
|---|---|---|
| S1 single | 1 × 30 s | — |
| S2 burst | 15 × 2 s | Equal-weight average (clipped sites excluded) |
| S2b burst, more frames | 30 × 1 s | Equal-weight average |
| S3 bracket | 15 + 8 + 4 + 2 + 1 s | The shipped M3 merge |

S2b is optional but cheap. Two burst lengths give the read-noise penalty at two frame counts, which makes the prediction's slope testable.

**Reference** (must beat every strategy): 20 × 30 s (the dark and midtone regions) plus 20 × 1 s (the bright region). It's long; start it and leave the room. Then **repeat S1–S3 once more** for a repeatability check. Add a **1 s bookend** before S1 and after each repeat (light-level gains), and set the light so the darkest region reads about 1–3 DN at 30 s (see Step 17). Two lens-cap darks at 30 s complete the session. Capture log as usual, including the lamp type.

If the night evaluation scene already has shadows only a few DN above black at 30 s, the budget set can reuse its composition (just dim the room). Otherwise, recompose somewhere darker.

## Step 5: Check before leaving each scene

1. Open the first and last frames of every bracket at 100% on the laptop and confirm focus. This is the guidelines' check.
2. Confirm that ISO, f-number and focal length are identical across the set (a quick exiftool table).
3. Compute the bookend ratio (mean over a large unclipped region). If drift is over 0.5% on the night evaluation scene or the budget set, find the cause and reshoot. On the day and evening sets, just log the drift.
4. Confirm that the shortest frame has the highlights you care about unclipped.
5. Copy the NEFs off the laptop to a second location.

## Step 6: Loading and calibration

1. Write `images/<set>/set.yaml` for every set captured so far (Step 0 format). Every script from here on takes `--set <name>`.
2. `hdr/io.py`: load each NEF as a float32 RGGB mosaic (`raw_image_visible`, cropped to RGGB alignment as in Project 2), and build a frame table from EXIF: file, nominal t, ISO, f-number, focal length, `black_level_per_channel`, `white_level`, NEF compression. **Assert** ISO = 100, black = 0, constant f-number and focal length within a bracket, and f-number = the `aperture` in `set.yaml`. That last check catches a mislabeled folder.
3. `hdr/calib.py`:
   - **Empirical saturation** `S_emp` **per channel** (1.7). Save it to `validation/saturation.json` with a histogram figure.
   - **Defect mask** = the Project 1 defect map OR hot pixels from the lens-cap darks (above 32 DN, matching Project 1's threshold). Masked sites get weight 0 in every frame and are left at 0 by the merge; `calib.fill_defects` fills them from same-channel neighbours before any demosaic (Step 14). The demosaic does not fill them: MHC treats a 0 as data and makes coloured dots (Step 11).
4. Lens shading: it's multiplicative and identical in every frame, so it doesn't affect the merge. Apply the Project 1 shading correction once after merging, or leave it out and say so.

**Done (Dec 9).** As built:

- `io.load_bracket(config, role)`: (N, 4020, 6036) float32 RGGB with the EXIF assertions. `io.load_mosaic(path)`: one frame, black-level assertion only, no ExifTool, for pixel-only steps.
- `calib.py`: `empirical_saturation` / `saturation_from_frames` (pile-up per channel, most-clipped frame wins), `clip_mask` / `saturation_map` (per-channel thresholds), `defect_mask` (Project 1 OR hot in **every** dark), `defect_summary`.
- `scripts/run_calib.py` writes `validation/saturation.json` (plus a cross-check on the demo sets) and `validation/defect_mask.npz` / `.json`. `tests/test_calib.py`: 5 passing.
- **Results:** saturation R 16383, Gr 16199, Gb 16199, B 16383 DN. Defects: 16,567 hot in both 30 s darks + 2 more from Project 1 = 16,569 (0.07%). Another 17,495 sites exceed 32 DN in only one dark and are not masked. The hot pixels are spread evenly (not glow), repeat between darks (correlation 0.991), and sit on a 1 DN median background with a faint 2–3 DN edge gradient. Most likely cause: the darks came at the end of 30 minutes of long exposures, so the sensor was warm. Count vs threshold: 5,609 at 64 DN, 2,343 at 128 DN, 54 at 256 DN. Median excess 46 DN at 30 s (about 1.5 DN/s), which matters only in the darkest regions, so mask at 32 DN.

## Step 7: Alignment

1. Build **one target for the whole session**: the mean Gr radiance (DN/s) of a few steady long frames (here, six non-dim 4 s reference frames).
2. Measure **every frame of every role directly against that target**; never chain adjacent frames. Work in log DN on bright, textured, unclipped Gr tiles chosen for each frame's exposure, take the median shift over tiles, and keep the tile spread as a quality score. Frames with too few usable tiles or too much spread are not warped.
3. **Check for blur**: compare each frame's tile sharpness with frames of the same exposure. A blurred frame can't be fixed by a shift; list it under `blurred:` in `set.yaml` and leave it out.
4. **Warp per color plane** (see the warning in 1.8), and only for shifts of 0.1 px or more.
5. Output: a per-frame shift table (`validation/alignment.json`) for the report, and shifts that later steps look up by file name. Reporting it is the evidence that alignment was handled, not assumed.

**Done (Dec 9; reworked the same evening; ✅ complete).** As built:

- **One session target, no chaining.** `align.make_target` averages the Gr radiance of the first six non-dim `ref_4s` frames. `align.measure_frame` measures each frame of every role **directly** against it, so brackets A and B, the reference stacks and the moving bracket share one coordinate frame (the evaluation compares them pixel by pixel). The first version chained adjacent pairs and aligned each role to its own middle frame. Chaining adds the pair errors like a random walk (0.40 px of apparent drift in a 4 s stack that is really still to 0.06 px), and nothing tied the roles together.
- **Measurement:** scikit-image upsampled phase correlation (1/50 Gr px) in log DN, on up to 8 textured 192 px Gr tiles that are above 50 DN and below 70% of Gr saturation **at that frame's exposure** (`pick_tiles`, chosen once per exposure). Shift = median over tiles; `spread` = largest tile IQR. Trusted when there are at least 3 tiles and spread ≤ 1 px; untrusted frames are not warped. `cv2.phaseCorrelate` was rejected because its 5×5 centroid read a 2 px test shift as 0.8 px.
- **Blur check:** `flag_blur` compares tile sharpness (gradient energy / level²) with the frame's exposure group (median for 3+ frames, maximum for 2) and flags anything below 0.93. Blur can't be undone by a shift, and the first version read a blurred frame as a 3.67 px shift.
- `apply_shifts`, `warp_mosaic` (per plane; docstring direction fixed: content moves toward larger coordinates), `load_alignment` / `shifts_for` (recorded shifts by file name, for the merge steps), and `align_bracket` for in-memory stacks.
- `scripts/run_align.py` writes `validation/alignment.json`, caching per-frame records and the target in `validation/align_cache/` (git-ignored) so a stopped run resumes. `tests/test_align.py`: 8 passing (the 4 originals plus no random walk, blur flagged, dark frame untrusted, recorded-shift lookup).
- **Results (bracket_03_night_eval):** real motion over the 30-minute session is at most **1.49 px** (bracket A 1.49, B 1.25, 1/4 s stack 1.08, 30 s stack 0.88, 4 s stack 0.22, moving 1.00), so the merge warps. Applying the recorded shift cuts the edge mismatch against the target by **55–63%** on frames that moved; the opposite sign does not help. **25 frames are unmeasurable** and stay unwarped: every 1/60 s and 1/30 s frame (no 192 px tile reaches 50 DN in this dim scene) and the blurred A 1/4 s. Their weight sits in the lamp region; if lamp edges show a seam after merging, measure those frames on smaller tiles around the lamp.
- **Blurred, now listed as** `blurred:` **in** `set.yaml` **and excluded from merges, reference averages and the noise fit:** bracketA 1/4 s DSC_0006 (0.89, mirror slap or shutter shock in the 1/15–1/2 s danger zone), ref 4 s k23 DSC_0077 (0.74, an extra frame fired after a pause), ref 1/4 s k13 DSC_0047 (0.92), bookends 1 and 3 DSC_0001 and DSC_0098 (0.91, 0.78; shot after pauses between phases, but still fine for gain). Bracket A keeps a 2-stop gap at 1/4 s.
- **Reproducibility:** re-measured from scratch on a second machine (Windows with ExifTool, fresh cache via `--cache ..\validation\align_cache_fresh`). Every count, flag and maximum shift is identical to the first run (Linux, EXIF read with exifread). Delete any extra cache folder before committing; only `validation/align_cache/` is git-ignored.
- **Still open:** the residual motion isn't a pure translation (top tiles move about 0.8 px more than bottom ones). If Step 13 errors concentrate at edges, try `cv2.findTransformECC` with an affine model.

## Step 8: Linearity check and actual shutter times

**Linearity (the guidelines' required check):**

1. Choose at least 8 patches across the radiance range (shadow to highlight), per color plane.
2. For every frame, record the patch mean where 20 DN < mean < 0.7·S_emp.
3. Plot mean vs. t (linear axes, one line per patch) with two fits: through the origin, and with a free intercept. Report each intercept ± its standard error. Consistent with 0 means the black level is correct.
4. Plot the **fractional residual** vs. t for all patches overlaid. A shared pattern means shutter-time error; a pattern by signal level means sensor nonlinearity (1.7).

**Linearity done (Dec 9; fits reworked the same evening).** Shutter times are not estimated yet. As built:

- `exposure.choose_patches` / `linearity_patches`: eight 128 px boxes per plane, evenly spaced in log radiance, kept only when the best-exposed frame has std/mean ≤ 0.25. A lamp-edge tile fails that cut; its mean does not track time (short frames read several times the linear extrapolation) and it was pulling intercepts to +1000 DN.
- `scripts/run_linearity.py` on `bracket_A`, blurred 1/4 s frame dropped, recorded alignment shifts applied. Writes `validation/linearity.json`, `linearity_mean.png`, `linearity_residual.png`. `tests/test_linearity.py`: 5 passing.
- **Weighted fits.** Both the origin fit and the free-intercept fit are weighted by the inverse noise variance `1/(K·mean + σ_r²)` (Project 1 constants), with standard errors scaled by the weighted scatter, because timing error, not pixel noise, sets that scatter here. Shot noise grows with the signal, so an unweighted fit lets the brightest, longest frame set the intercept through its lever arm. The first version (unweighted) gave intercepts of −72 to −3 DN; a new test shows a 1% error on the brightest frame moving an unweighted intercept by about 12 DN and the weighted one by about 2.
- **Residual plot** (`linearity_residual.png`): log time axis, one color per channel, filled markers for patches whose fit includes a 15 s or 30 s frame and open markers for patches that clip before 15 s. Left panel nominal times, right panel the power-of-two reading. `diagnose_residuals` also reports the shared residual per time and the dark (< 60 DN) minus bright difference in the patch-to-patch part.
- **Results (weighted, nominal times):** intercepts −12.4 to −2.7 DN, 24 of 32 within 2 SE. The fractional residual is shared across patches (rms 0.048) rather than scattered between them (rms 0.018). It sits at −8 to −9% for 1/60–1/15 s, −4 to −5% for 1/8–8 s, and +2 to +3% for 15 and 30 s. On nominal times the residuals form two clusters: patches whose fit includes 15 or 30 s sit about 5% below patches that clip before 15 s, because the long frames anchor the slope. That clustering, not brightness, produced the apparent level correlation (0.59).
- **Results (power-of-two check, not the estimate):** reading 1/60, 1/30, 1/15, 15, 30 s as 1/64, 1/32, 1/16, 16, 32 s gives intercepts of **−3.6 to 0 DN, median |b| = 1.2 ± 1.1 DN, 27 of 32 within 2 SE**, so the black level is right to about 1 DN, the size of the read noise. Shared residual 0.011, patch-to-patch 0.008, dark minus bright +0.1%: **no brightness dependence above about 1%**. So **15 and 30 s exposed about 6.7% more than their labels** relative to 1–8 s (16/15, 32/30), and 1/60–1/15 s about 4–6% less. About 1–2% of timing error remains around 1/2–2 s (shared residual −1.3 to −1.9%), which the shutter-time estimate has to absorb. Redo the intercept test with the estimated times once they exist.

**Actual shutter times:**

1. For each adjacent pair (i, i+1), use all sites that are between about 200 DN and 0.7·S_emp in **both** frames and outside the defect mask. Estimate `r_i = Σ x_{i+1} / Σ x_i`. A ratio of sums is robust and unbiased by noise in the denominator. Do it per channel and check that the channels agree.
2. Chain the ratios into relative times, anchored at the 1 s frame. Only relative times matter for the merge.
3. Table: nominal t, estimated t, % difference, and the power-of-two hypothesis. Use the estimated times everywhere after this, **including for the reference stacks** (match each stack to the bracket frame at the same nominal setting, and confirm with the frame ratio that they match).

**Shutter times done (Dec 9; short frames reworked the same evening).** As built:

- `exposure.estimate_times` / `estimate_times_report` / `frame_ratio`: adjacent-pair ratio of sums, channel ratios **weighted by site count** (an equal mean let a few hundred blue lamp pixels pull the 1/8→1/2 jump by 9%). Anchored at 1 s. Used for frames of **0.1 s and longer**.
- **Frames shorter than 0.1 s:** `exposure.short_times_from_patches`**.** In this dim scene the only sites that overlap at 1/60 and 1/30 s are a few hundred **lamp-edge** pixels (zero smooth sites), and a sub-pixel shift moves those ratios by 2–2.5% (1/30→1/15 gave 2.023 with the alignment shifts applied and 1.975 without). Those frames can't be aligned either, so lamp-edge ratios give registration, not shutter time. The short times come instead from the eight even linearity patches per plane: each patch's slope is fitted on the frames of 0.1 s and longer (with their ratio-of-sums times), and a short frame's time is Σ mean / Σ slope over the patches in range. Flagged **low confidence** (1/60 s rests on two patches).
- `exposure.stack_jitter`: frame-to-frame relative std of a same-exposure stack (the flicker check).
- `scripts/run_shutter_times.py`: bracket A (blurred 1/4 s dropped), bracket B with the same method, reference stacks streamed one frame at a time (with jitter), and two linearity re-fits. `merge_times_s` in the JSON holds each bracket's own final times, which the merges use (B has light dips). `tests/test_exposure_time.py`: 5 passing (adds patch-based short times and jitter).
- **Final table (A; 1/4 s from B):**

| Nominal | Final | vs label | vs 2ⁿ | Source |
|---|---|---|---|---|
| 1/60 | 0.01537 s | −7.8% | −1.6% | patches (low) |
| 1/30 | 0.03077 s | −7.7% | −1.5% | patches (low) |
| 1/15 | 0.06246 s | −6.3% | −0.1% | patches (low) |
| 1/8 | 0.1247 s | −0.2% | −0.2% | ratio |
| 1/4 | 0.2517 s (B) | +0.7% | +0.7% | ratio, from B; its stack gives 0.2464 s |
| 1/2 … 8 | within 1.2% of label | | | ratio |
| 15 | **16.26 s** | +8.4% | +1.6% | ratio |
| 30 | **32.62 s** | +8.7% | +1.9% | ratio |

- **Checks:** B vs A within 0.65% everywhere except B's two dimmed frames (4 s −5.1%, 30 s −5.5%; DSC_0107 and DSC_0110, now under `dim:`). **B reproduces the patch-based short times within 0.6%** (−0.28%, +0.57%, −0.30%); the lamp-edge ratios had disagreed by up to 1.4%. The 4 s and 30 s stacks match A within 0.5%. The 1/60 s stack's lamp-site match (−3.3%) is the same registration artifact; give that stack the patch time. The 1/4 s stack, measured against A's 1 s frame on about 400k sites, gives 0.2464 s vs 0.2517 s from B's chain, so the 1/4 s setting is known to about 2%.
- **Flicker:** frame-to-frame jitter is 0.35% (1/60 s), 0.28% (1/4 s), 0.33% (4 s), 0.16% (30 s). There's no flicker problem at 1/60 s, and the 1/60 s floor stands.
- **Linearity re-fits:** with the ratio times, intercepts −2.7 to +0.7 DN (independent of the patches above 0.1 s; −7.4/−2.9/−2.5% left at 1/60/1/30/1/15 s). With the final times, −1.3 to +1.1 DN, 25/32 within 2 SE, shared rms 0.003 (circular below 0.1 s, since the patches set those times).
- **Interpretation:** 15 and 30 s are long; the short stops are power-of-two to about 1.5%. From 2 s up each stop is about 0.6% more than ×2 in both brackets, which can't be told apart from mild nonlinearity at high signal; it doesn't matter to the merge.

**Shutter times vs. effective exposures (daylight sets):** under changing daylight, the ratio-of-sums estimate measures the *effective* exposure of each frame (shutter time × light level at that moment), not the shutter time. That's what the merge needs, because it absorbs light drift that is uniform across the frame. But it isn't a shutter calibration. **Measure the shutter times on the night set only** (steady lamps) and report them from there. In the day and evening sets, the estimated effective exposure divided by the night-measured shutter time is the light-drift curve; plot it against the bookends. The correction assumes the drift is the same everywhere in the frame. That holds for daylight-only regions, but not where lamplight and daylight mix, so mixed regions keep some residual error (show a crop if visible).

**Light dips (eval session, found Dec 9):** 11 frames are uniformly dimmer than their stack. They're listed under `dim:` in `set.yaml`, with gains in `rename_map.csv`.

| Stack | Dip |
|---|---|
| 4 s | −6% (6 of 23 frames) |
| 30 s | −4% (3 of 20) |
| 1/4 s | two levels about 2% apart |
| Bracket B | 4 s and 30 s frames |
| Moving | one frame |

The ratio is the same in every image block and in R, G and B (spread < 0.5%), so it's a global change. Its depth depends on exposure length, which points to dimming episodes lasting several seconds (an LED driver, or another load on the circuit) rather than aperture flicker. Handling:

- **Reference stacks:** scale each frame by `1/gain` (gain = frame mean / stack median over unclipped sites) before averaging, or drop the `dim:` frames. Both leave at least 17 frames per stack.
- **Noise model (Step 9):** drop frames in a dip of more than 2 % and normalize the other gains before computing temporal variance, or the dips appear as a fake `q·μ²` term (a large dip is not uniform, so one gain does not remove it).
- **Merges:** nothing extra. The per-frame effective exposure absorbs a uniform gain.
- **Bookends:** the eval set's bookend 1 is 4.5% low (warm-up or a dip); bookends 2–4 agree within 0.7%.

**Drift and jitter:**

- Bookend drift per set: ratio − 1. **Done:** `bookend_level` / `bookend_ratios` / `bookend_drift` in `exposure.py`; `scripts/fig_bookend_drift.py` writes `validation/bookend_drift.json` and `.png`. All ratios over **one common mask** per set (sites below 0.7·S in every bookend, outside the defect mask): a per-frame mask drops a brighter frame's brightest sites and keeps them in a dimmer one, which had pulled the day ratios toward 1 (−16% instead of −17.6%); `test_common_mask_keeps_a_light_change_exact` covers it. Night eval: 0.955, 1.007, 1.002, 0.998 (median ref; bookend 1 −4.5%, warm-up or a dip; bookends 2–4 span 0.83%, over the 0.5% target, which the per-frame effective exposures absorb). Night demo: 0.950, 1.000, 1.004, 1.000. Day: 1.000, 0.921, 0.824, 0.865 (first ref; down to −17.6%).
- Shutter repeatability and flicker: in each reference stack, the per-frame mean over a large region varies frame to frame. Subtract the tiny expected photon-noise contribution; what's left is shutter jitter plus flicker. Report it for the 1/60 s stack (lamp-lit vs. daylit regions, if the scene has both) and for the longer stacks. Apply the 1% rule from 1.7. **Done:** 0.16–0.35% in all four stacks (`stack_jitter`), well under 1%.

## Step 9: Validate the noise model (ambition 1) — done

1. For each reference stack, stream the frames and compute the per-pixel temporal mean and variance (N − 1), per color plane. Drop blurred frames and frames taken during a light dip (gain more than 2 % from the stack median); divide the remaining frames by their gain from `frame_ratio`.
2. Keep only **low-gradient pixels**: mask by the gradient magnitude of the mean image. Sub-pixel tripod vibration turns texture into variance on edges.
3. Bin by mean (log-spaced bins) and take the **mean** variance per bin (the median of a sample variance is about 3 % low at 20 frames). Fit `Var = K·μ + σ_r² + q·μ²` on bins with mean ≥ about 5σ and below 0.7·S_emp, with **q held at the stack's Step 8 jitter²**: over one stack's range of means, a free q trades against K.
4. Compare with Project 1: K vs. 0.4423 ± 0.030. Take the uncertainty on K from the spread over stacks, frame halves and gradient cuts, not from one fit's standard error. σ_r² is not constrained this far above the clipped floor; keep Project 1's read noise from darks.
5. Plot it: measured bins, the Project 1 model line, and the ratio to it with the jitter term removed. Point out the low-end deviation (black floor clipping) and explain it.
6. **Decision rule:** if K agrees within uncertainty, keep Project 1's values (an independent confirmation, which is a nice line in the report). Otherwise use the new fit and say why.

**Done (**`hdr/noise.py`**,** `scripts/run_noise_model.py`**,** `validation/noise_model.json` **+** `.png`**):**

- Stacks streamed (one frame in memory) and left **unwarped** (session warps interpolate and pull K down). Moments cached in `validation/noise_cache/` (git-ignored); `--roles ref_4s --moments-only` builds one stack per call.
- Gains from `frame_ratio` against the middle frame (the `rename_map` gains were off by up to 1.8 % on the 1/4 s stack). Six 4 s frames and three 30 s frames sit in a 6 % light dip; one global gain does not remove it (the light change is not uniform over the scene), and with them in, the 4 s K reads 0.46. Without them the free-q fit gives q = 1.2e-5, matching the 4 s jitter² of 1.1e-5.
- **Decision stacks 1/4 s and 4 s** with q fixed at jitter² (0.28 %, 0.33 %): K = 0.4211 ± 0.0042 and 0.4453 ± 0.0037. Over 8 fits (two stacks × full frame, top half, bottom half, 2 % gradient cut) K spans 0.396–0.447. **K = 0.433 ± 0.026** (half-range; statistical ± 0.004), −2.1 % from Project 1: **keep Project 1** (K = 0.4423, σ_r² = 1.01).
- The free-q K moves with the fit range (4 s full frame: 0.428 free vs 0.467 at q = 0), which is why q is fixed.
- Per channel, greens read 0.41–0.43 and R/B 0.45–0.50 in both stacks; this channel split, not noise, drives the 4 s χ²/dof of 3.8. One K is kept: the merge weights compare a channel only with itself across exposures, so a per-channel scale barely changes them.
- 1/60 s (μ ≲ 30 DN, no slope) and 30 s (χ²/dof ≈ 158: slow drift and lamp-edge motion) are reported as diagnostics only.
- Low-end bins fall below the model (black-floor clipping); excluded by the 5σ cut and called out on the figure.
- `test_noise_model` (7) passes, including mean-binned K unbiased within 1 % (median-binned 1–6 % low) and the fixed-q fit recovering K under 1 % gain jitter.

## Step 10: Merge v1, the baselines and hat weights (M1, B1–B3) — done

All merges in `hdr/merge.py` work on the aligned, defect-masked mosaic stack `x_i` (shape N×H×W) with estimated times `t_i`. Each frame's radiance estimate is `x_i / t_i`. The merge is

```
M = Σ_i w_i · (x_i / t_i) / Σ_i w_i
```

- **B1:** the metered middle frame, `x_mid / t_mid`.
- **B2:** the per-patch best frame: for each patch, the single frame with the lowest error vs. the reference (an oracle; it's allowed to see the answer).
- **B3 equal weights:** `w_i = 1` where `lo ≤ x_i ≤ hi`, else 0.
- **M1 hat:** `w_i = h(x_i)`, a triangle that is 0 at `lo` and `hi` and 1 at their midpoint. Clipping is tested **per site** (per channel).

Mark any site with zero total weight and exclude it from all metrics. Usually it's a specular above `hi` even in the shortest frame: fill it from the shortest frame (x/t; a lower bound if that frame is clipped too). A dark site below `lo` even in the longest frame is filled from the longest frame instead. Mark sites at saturation as `clipped` too, including B1's, so Step 13 can report B1 with and without them.

**Done (**`hdr/merge.py`**,** `scripts/run_merge_v1.py`**,** `tests/test_merge_v1.py`**):**

- `WeightedMerge` adds one frame at a time (two float32 accumulators plus the shortest and longest frames), so memory does not grow with N: the bracket A run peaks at 2.0 GB instead of about 10 GB. `merge_weighted` / `merge_equal` / `merge_hat` / `merge_single` accept a stack or any iterable of frames; `io.bracket_rows` runs the EXIF checks without loading pixels and `io.iter_mosaics` streams them. `MergeResult` carries `radiance`, `weight_sum`, `filled` and `clipped` (≥ 0.999·S). M2 is Step 11; M3 is Step 12.
- Bracket A: blurred 1/4 s dropped, session shifts applied per frame, times from `merge_times_s.bracket_A`. Middle = 1 s. Provisional operating point `lo=20` DN, `hi_fraction=0.7` → `validation/operating_point.json` (freeze in Step 13).
- Coverage 99.932 %: exactly the 16,569 defect sites. **41** sites have zero weight, all at the lamp bulb: **26** are clipped even at 1/60 s (lower bounds), 15 are only above `hi`. No dark fills. B1 has **944** clipped sites (1,400 above `hi`), now marked.
- Check of the times inside the merge: on smooth sites each frame's x/t agrees with M1 within 0.5 % from 1/2 s to 30 s (1.2 % for 1/15 and 1/8 s on a few thousand sites). M1/B1 = 1.0025 where the 1 s frame is 500–8000 DN; B3/M1 = 1.0026. Median radiance 180 DN/s.
- Predicted SNR at 40 DN/s (Project 1 noise model, hat weights on expected values): B1 9.2, M1 75.7. Measured in Step 13; the preview is too small to show noise.
- B2 is implemented per patch (`oracle_patch`; a frame is scored only if half the patch is in range). Here it is scored against M1, which is circular (it picks the 8–30 s frames by construction): a smoke check only. Step 13 scores it against the reference stacks.
- Preview `merge_v1.png` shows 2×2-block means, downsampled (rendering the full mosaic drew the Bayer pattern and cost about 0.8 GB per panel). `validation/*.npz` is git-ignored except the defect mask: `merge_v1.npz` is 265 MB, over GitHub's 100 MB limit.
- `test_merge_v1` (12) passes: the first 7 plus dark fill from the longest frame, clipped flags (merge and B1), defect sites at zero weight, streamed = stacked, and M1 less noisy than B1 on Poisson–Gaussian frames.
- **Rerun at the frozen operating point** (`lo` = 10 DN, `hi` = 0.85·S, after Step 13; the numbers above are at the provisional `lo` = 20, `hi` = 0.7): 31 zero-weight bulb sites (25 clipped even at 1/60 s, 6 only above `hi`), no dark fills; B1 944 clipped (1,281 above `hi`); median 179.7 DN/s; predicted SNR at 40 DN/s B1 9.2, M1 76.1.

## Step 11: Merge v2, joint cross-channel clipping (ambition 2) — done

1. For each frame, compute a per-2×2-block clip flag: the block is clipped if **any** of its four non-defect sites is at or above `hi` (or `S_emp`); a hot pixel is not a highlight. Dilate it by one block, because the demosaic draws from neighbors.
2. Set `w_i = 0` for all four sites of flagged blocks. The low threshold can stay per site.
3. **Demonstrate it** with per-channel (M1) vs. joint (M2) crops:
   - **Moving-object bracket:** M1 shows false color on the moving part (the guidelines' warning); M2 shows a neutral ghost. The ghost remains, which is honest: ghost removal is out of scope.
   - **Evening set:** light drift during the bracket produces color fringes on colored highlights under M1, and much smaller ones under M2.
   - **Static evaluation scene:** quantify hue error vs. the reference on a saturated colored highlight (for example a colored lampshade or an orange or red object near clipping), M1 vs. M2.

**Done (**`joint_clip_mask`**,** `hat_weight_joint`**,** `merge_hat_joint`**;** `calib.fill_defects`**;** `scripts/run_merge_v2.py`**;** `tests/test_joint_false_color.py`**):**

- Block OR of per-channel `x ≥ hi` over non-defect sites, dilated 3×3 on the block grid, expanded to all four Bayer sites. Low cut stays per site inside the hat.
- Figures and metrics: defect sites (zero weight, left at 0 by the merge) are filled with the median of their same-channel neighbours before demosaic, and crops are demosaiced with a 16 px margin. Without this every crop had scattered colored dots. Step 14 needs the same fill.
- False color is counted per pixel: the index max(0, B − max(R,G)) + max(0, min(R,B) − G) on demosaiced camera RGB, relative to the mean of R, G, B; pixels above 20 % count. (A crop mean is dominated by a few pixels: the first version reported "228×" from means of 1.01 and 0.004.)
- **Moving bracket** (6 × 2 s, dim frame dropped; 320 × 320 crop): **90 → 3** false-color pixels (M1 → M2); M1 and M2 differ on only 469 sites. The ghost remains, neutral: the object mixed with the darker background, not a filled hole (3 filled sites). `validation/merge_v2_moving.png`.
- **Static highlight** (bracket A vs the 1/4 s stack at its Step 8 time, 0.2464 s): **no false color** in M1, M2 or the reference (0 pixels); chroma error vs the reference 0.0130 (M1) vs 0.0132 (M2). Expected: with aligned frames and correct times each channel's estimate is unbiased, so joint clipping has nothing to remove; it only changes 12 % of the crop's sites. `merge_v2_highlight.png`.
- **Cost of M2 on bracket A** (Project 1 noise model on the measured frames): it removes 35 % of the 30 s frame's hat weight and 13 % of the 15 s frame's; 21 % of sites lose more than 10 % predicted SNR (16 % lose more than 25 %; median loss there 30 %). Most of it comes from the one-block dilation around near-clip blocks in the long frames. **Step 12 decision:** keep the dilation (needed for demosaic consistency); soft predicted cuts already recover most of the cost.
- **Evening:** not shot (template only). Day window is unclipped at 1/60 s, so it is a weak joint-clip demo.
- Bracket A fills: M1 41 sites, M2 245 (the bulb's neighbours). `test_joint_false_color` (5) passes: the original 3, plus a hot pixel not triggering the mask and the defect fill.
- **Rerun at the frozen operating point** (`lo` = 10, `hi` = 0.85): moving-crop false-color pixels **55 → 2** (M1 → M2), M1 ≠ M2 on 335 sites; static highlight still 0 / 0 / 0 px, chroma error 0.0129 / 0.0131; M2's cost falls with the higher `hi`: 31 % of the 30 s and 6 % of the 15 s hat weight removed, **18 %** of sites lose more than 10 % predicted SNR (median loss there 30 %); fills M1 31, M2 196.

## Step 12: Merge v3, noise-optimal weights (ambition 3) — done

Inverse-variance weighting using the Step 9 model. The variance of `x_i/t_i` is `(K·t_i·Φ + σ_r²)/t_i²`, so

```
w_i = t_i² / (K · t_i · Φ̃ + σ_r²)          (0 where predicted < lo or ≥ hi, saturated, or defective)
Var[M] ≈ 1 / Σ_i w_i                           (predicted noise map, in (DN/s)²)
```

1. **Φ̃ is the first-pass M2 result, smoothed** with a 3×3 box on each color plane (quarter resolution), leaving defect sites (zeros in M2) out of the average. The weights must not depend on the pixel's own noisy value, or the bright-noise draws get down-weighted and the result is biased low.
2. Thresholds use the **predicted** value `t_i·Φ̃` (selection-bias fix, 1.7), **per site**. Sites that actually saturated are still rejected. Joint 2×2-block cuts are a switch (M3j), not the default: they cost noise on a static scene (below).
3. Save `Var[M]` with the radiance map. It gives the predicted SNR curve in Step 13 and lets the day and evening sets have predicted noise maps even without a reference.

The intuition, worth one sentence in the report: hat weights treat a short frame and a long frame equally when their raw values are equal, but the long frame collected more photons per unit radiance, so the optimal weights trust it more. That's the source of the gain.

**Done (**`smooth_phi`**,** `optimal_weights(joint="none"|"block"|"dilated")`**,** `merge_optimal` **/** `merge_optimal_exif`**;** `MergeResult.variance`**;** `scripts/run_merge_v3.py`**;** `tests/test_optimal_beats_hat.py`**,** `test_selection_bias.py`**):**

- Two streamed passes on bracket A: M1 + M2 → Φ̃ (3×3 per plane, defects left out) → M3 (per-site cuts), M3j (joint blocks, no dilation), M3e (M3 with EXIF times). Peak 2.9 GB, about 1.5 min.
- **Joint-clipping decision: per site by default.** Predicted SNR compared site by site (Project 1 model on the measured frames; a uniform-radiance table cannot see joint cuts):
  | | M1 | M2 | M3 | M3j | M3 with M2's dilation (first version) |
  |---|---|---|---|---|---|
  | median predicted SNR | 156 | 131 | **160** | 136 | 133 |
  | sites > 10 % worse than M1 | — | — | **0.1 %** | 16.6 % | 19.7 % |
  | moving-crop false-color px | 90 | 3 | 10 | **0** | 0 |

  Joint cuts drop red's and blue's long-frame samples wherever green nears `hi` under the lamps; most of the cost is the joint cut itself, not the dilation. They pay off only under motion. M3 is better than M1 by > 5 % on 28 % of sites. The report shows both: M3 as the noise-optimal merge, M3j as the false-color-safe one.
- Bracket A: median radiance M1/M2/M3/M3j ≈ 179.4–179.7 DN/s; M3e (EXIF times) reads **6.6 % high** (15 and 30 s run 8.4–8.7 % long and carry the weight). M3 fills 30 sites (M1 41, M2 245, M3j 64). Median predicted σ̃ = 1.11 DN/s. `Var[M] = 1/Σw` is shot and read noise only; at SNR 130–160 (0.6–0.8 %) the ~0.5 % time errors are the same size, so Step 13's measured errors will sit above it in the bright half.
- **Selection bias is small at these thresholds:** a pixel whose long frame sits at 0.99·`hi` is biased −0.05 % by a hard own-value cut (B3) and −0.02 % by hat weights; M3 removes it. Worth one line in the report, not a headline.
- `test_optimal_beats_hat` (5) and `test_selection_bias` (2) pass: synthetic M3 RMS beats M1; smoothing ignores defect zeros; per-site cuts keep the other channels where joint blocks drop them; M3 removes B3's selection bias near `hi`; a noisy draw above `hi` still gets weight when `t·Φ̃` is in range. (`test_selection_bias`'s first test checks the statistics only, not library code.)
- Outputs: `validation/merge_v3.json`, `merge_v3.npz` (git-ignored, ~600 MB), `merge_v3.png` (M3 preview and the site-by-site SNR-ratio histogram).
- **Rerun at the frozen operating point** (`lo` = 10, `hi` = 0.85): median predicted SNR M1 162, M2 138, **M3 163**, M3j 142; M3 > 10 % worse than M1 on 0.1 % of sites, > 5 % better on 25 %; **M3j > 10 % worse on 14 %** (16.6 % at `hi` = 0.7). Moving crop: M1 55, M2 2, M3 10, M3j 0 false-color px. Fills M1 31, M2 196, M3 29, M3j 64, M3e 30; M3e reads 6.6 % high; median σ̃ 1.11 DN/s.

## Step 13: Evaluation, tuning and the headline numbers — done

Score every method on patches against the reference stacks, tune `lo`/`hi` on bracket A, freeze them, then score bracket B. Methods: B1, B2, B3, M1, M2, M3, M3j, M3e (table in 1.6).

**Done (**`hdr/evaluate.py`**,** `scripts/run_eval.py`**,** `tests/test_evaluate.py`**;** `run_merge_v1.py` **no longer overwrites a frozen operating point). Rerun after review:** the first version's patches and its bracket B headline (all methods ≈ 3.2 %) did not measure the merges; see "What changed in the review" below.

1. **References** (warped, cached under `validation/eval_cache/`): blurred and dip frames dropped (6 of the 4 s stack, 3 of the 30 s), the rest divided by their gain, `t_ref` from `reference_match[].estimated_s`. Median relative residual: 1/60 s 1.18 %, 1/4 s 1.06 %, 4 s 0.35 %, 30 s 0.32 %.
2. **Light level and scene changes between captures** (`change_mask`, from the 1 s frames: each bracket's 1 s anchor and the sharp bookends 2 and 4, against bracket A's 1 s frame):
   - The references share bracket A's time scale (Step 8 matched them to A), but each bracket's times are anchored at its own 1 s frame, and the light drifted: B's 1 s frame got **1.4 %** less light than A's (bookend 2, before the references, 1.1 %; bookend 4 1.9 %). Each bracket's merge is divided by this gain before scoring; without it B's e(p) roughly doubles (M3 0.69 → 1.74 %).
   - The light *pattern* also drifts: B's 1 s frame differs from A's by a median 0.8 % per 32 px block (p90 3.5 %), while bookend 2 differs by only 0.2 %. The 30 s reference stack matches B better than A, so the pattern changed during the reference stacks. Blocks off by more than 5 % (a real change, such as the one patch the first version used, −13 % in B) are excluded, dilated by one block: 24 % of the frame. The smaller drift is an error floor for B, reported, not masked.
3. **Patches** (`choose_patches`), chosen **per colour plane**: the first version measured texture and the 10–70 % band on the mixed mosaic, where raw R/G/B under the lamps differ by large factors, so a flat wall scored about 30 % "texture", nothing passed and the fallback took any window. Now texture is the mean `|∇R|/R` per plane pixel (misregistration of δ plane px gives about δ·texture), at most 4 %; ≥ 90 % of the plane's sites in band (the 30 s stack down to 2 % of S for the shadows); windows never touch. Result: **14 plane-patches** in 14 windows, texture 0.9–1.6 %, 6 from the 4 s stack and 8 from the 30 s, **26–996 DN/s**. The 1/60 s and 1/4 s stacks have no flat in-band window (at 1/4 s that needs over about 2000 DN/s; only the lamps are that bright, and they are edges or changed), so highlights are not scored on this scene.
4. **Cross-check** of adjacent stacks, per plane, low-texture windows: 4 s/30 s median ratio 0.996 (p16–p84 0.992–1.002, n = 664), a **0.40 %** time-scale offset. The 1/60 s↔1/4 s and 1/4 s↔4 s pairs have no window where both are well exposed, so the 1/4 s stack cannot be cross-checked here.
5. **Tuning on A** (crops, 25 grid points): the surface is flat. For M1/M3 all 25 points are within one standard error of the best (M3's spread 0.012 percentage points). Rule: the near-best point closest to the centre of the near-best set in (log `lo`, `hi`). Frozen: **M3** `lo` **= 10 DN,** `hi` **= 0.85·S** (and the same for M1, M2, M3j, M3e; B3 `lo` = 50). The first version's "prefer the lowest `lo`" rule picked `lo` = 2 from noise-level differences with no shadow patches.
6. **Bracket B** (frozen point, B's light-level gain divided out; B1 = the 1 s frame on both brackets, so A and B are comparable):

| Method | e(p), bracket B | bias | scatter | e(p), bracket A (tuning) |
|---|---|---|---|---|
| B1 | 3.80 ± 2.58 % | -0.12 % | 3.70 % | 3.99 % |
| B2 | 1.92 ± 1.77 % | -0.54 % | 1.55 % | 2.57 % |
| B3 | 1.38 ± 0.21 % | -0.34 % | 1.25 % | 1.40 % |
| M1 | 0.70 ± 0.29 % | -0.14 % | 0.61 % | 0.88 % |
| M2 | 0.75 ± 0.31 % | -0.19 % | 0.64 % | 0.91 % |
| M3 | 0.69 ± 0.29 % | -0.17 % | 0.60 % | 0.88 % |
| M3j | 0.75 ± 0.32 % | -0.23 % | 0.63 % | 0.92 % |
| M3e | 2.99 ± 0.67 % | +2.78 % | 0.78 % | 4.98 % |

- M3 ≈ M1 on these patches (26–996 DN/s), as Step 12 predicted; joint clipping (M2, M3j) costs a little; M3e is biased +2.8 % (on A +4.9 %; B's dipped 30 s frame partly cancels EXIF's error).
- M3's scatter 0.60 % vs a predicted 0.44 % (with the warp factor): the excess is the light-pattern drift and residual misregistration, and the measured SNR curve flattens near 150–200 above about 200 DN/s.
- **Unwarped check** on the four flattest windows (no interpolation, f = 1): measured scatter 0.50, 0.41, 0.68, 0.50 % vs predicted 0.46, 0.40, 0.65, 0.48 %: the noise model predicts the merge's noise within 2–7 %. This is the cleanest validation of ambition 1.

7. **SNR curve** (`eval_snr.png`): B1 measured lies on its prediction; M3 lies between its predictions with and without warp smoothing up to about 200 DN/s, then flattens at the drift floor. Right panel: per-patch bias and scatter.
8. **Dynamic range, predicted** (noise model, no warp smoothing, `lo` = 0 at the shadow end): B1 (1 s frame) **13.7** stops at SNR = 1, 8.4 at SNR = 10 (Project 1 measured 14.0); M3 **25.0** / **20.2** stops. Not measured on the patches alone: they span 26–996 DN/s.
9. Outputs: `validation/eval.json`, `eval_snr.png`, frozen `operating_point.json`, `results3.json` (+ template), `decision.tex`. Caches in `validation/eval_cache/` (git-ignored): the four warped references, `light_and_change.npz` (rebuilt when the change threshold changes), and the bracket crops (rebuilt when the patch windows change). `test_evaluate` (9) passes.

### Step 13b: measured A−B noise and paired M3 − M1 — done

**Part B (paired).** `run_eval.py` now writes `per_patch` for every method. `scripts/paired_eval.py` → `validation/paired_eval.json` + `.png`. On bracket B, **M3 − M1 = −0.011 ± 0.008 pp** (95 % CI [−0.027, +0.006], Wilcoxon p = 0.27): a **tie**, as predicted (sitewise M3/M1 SNR median ≈ 1). M3e − M3 = **+2.29 pp** [1.91, 2.68]; M1 − B3 = −0.68 pp; M3 − B1 = −3.11 pp.

**Part A (repeatability).** Full-res merge of bracket B in `validation/eval_cache/merge_v3_bracket_B/` (does not overwrite A's `merge_v3.*`). `scripts/run_repeatability.py` → `validation/repeatability.json` + `repeatability_snr.png`. On flat sites (relative gradient < 4 % **and** local Gr std/mean < 2 % over 8×8 — pixel-wise texture alone left edge leakage), high-passed d (σ = 8 plane px): M3 measured/predicted (with warp factor f) ratio **1.23–1.81** (median 1.47) on bins with snr_pred < 100; the same bins vs no-f prediction are **0.83–1.22** (measured sits between the two, as the Step 13 SNR curve). B1 within 0.8–1.25. Range **11–904 DN/s** (**6.3 ± 0.28 stops**). Darkest kept SNR ≈ 38 (scene not dark enough for SNR 1); raw-d drift floor SNR ≈ 138. Accumulation with f = 1 matches `M3_variance` (median rel 0). Tests: `test_paired_eval`, `test_repeatability`.

**What changed in the review:** per-plane patch selection on relative gradient; change mask; per-bracket light-level gain from the 1 s frames; e(p) split into bias and scatter; B1 on the 1 s frame for both brackets; adjacent-pair cross-check per plane (offset, not mean |err|); tuning rule; dynamic range without warp smoothing and no "measured" DR; results file updated key by key instead of rewritten.

## Step 14: Demosaic and color — done

Input: the frozen-operating-point merge of each set, as a radiance mosaic in DN/s, with its `filled` and `clipped` masks and `Var[M]`. Output: a linear sRGB radiance map, plus what Step 18 needs for predicted-noise maps.

**Done (**`hdr/color.py`**,** `scripts/run_color.py`**,** `tests/test_color.py`**):**

1. **Merge per role** from `set.yaml` `merge:` + frozen `operating_point.json` (M3: `lo=10`, `hi=0.85`). `bracket_B` → M3 (estimated times); `moving` → M3j (nominal 2 s, dim frame dropped). Two streamed passes (M2 → Φ̃ → optimal).
2. **Fill defects** with `calib.fill_defects` before demosaic.
3. **Shading skipped** (Project 1 map is f/3.5; sets are f/8).
4. **Hybrid demosaic:** MHC outside a hard mask (filled ∪ clipped ∪ 5×5 same-channel span > 30, dilated 2 px); bilinear inside; clamp negatives. Bracket B: 10,500 hard sites. Before the clamps, 26.9k channel values are negative after the demosaic and 199k after the CCM (together about 0.9 % of values). Mapped (`validation/wb_check/check14_negatives.png`): the demosaic negatives sit on sharp edges below the 30× cut (sign lettering, the scarf crest, leaf edges; worst −737 DN/s), MHC's normal overshoot; the CCM negatives sit in strongly saturated colours (the yellow-green scarf, the yellow sign), outside the sRGB gamut, so that clamp is a gamut clip. Say so in the report.
5. **White balance** from `wb_patch` on the mosaic (defects out): bracket B gains **R 1.341, B 3.220** (matches the Dec 9 estimate). After WB, patch R/G = 1.000, B/G = 1.000; quarter spreads 1.1 % / 1.9 % (wall texture). **One set of gains per set:** measured on the first role rendered (here `bracket_B`) and cached in `outputs/<set>/wb_gains.json`; every other role reuses them (`--recompute-wb` to re-measure). Measured per role, `moving` would have got R 1.348, B 3.251; with the set's gains its patch reads R/G 0.995, B/G 0.991, so the light during the moving bracket was 0.5–1 % different in colour. Daylight preset kept for the day set when that set is run.
6. **Clipped highlights** neutralized after WB: dilated `clipped` → R=G=B=max (85 sites on B). The brightest source is the blue-white LED on the box at lower right (3476, 5160), not a white bulb: its core renders white and its glow stays blue, which is right; one magenta pixel remains at the core's edge.
7. **CCM:** Project 1 `ccm_linear_srgb`, row-normalised (white stays white); multiply directly, no [0, 1] clip. Post-CCM patch means equal in R/G/B to 0.04 %.
8. **Outputs** under `outputs/bracket_03_night_eval/{bracket_B,moving}/`: `radiance.npy`, `radiance.hdr` (BGR), `mosaic_maps.npz` (variance, filled, clipped, hard mask), `color.json`, gamma previews ×1 / ×1/64 / ×64. WB checks also in `validation/wb_check/` (git-ignored).
9. **Checks:** WB patch neutral after WB and after the CCM. Crops (`validation/wb_check/check14_crops.png`): no dots at defect sites; the LED white at ×1/64 with no rings; the darkest region (the fern under the table, ×64) shows colour fringing on leaf edges (demosaic and alignment), not colour blotches. Previews at ×1, ×1/64, ×64 share one white (a fix in `gamma_preview`); `moving` was rerun with the set's gains and fresh previews. In `moving` (M3j) the object's ghost is faint and neutral, but where its specular highlight clipped in some frames there is a dark speck with a red rim: M3j drops those blocks, the frames left see background, and the demosaic crosses that sharp step. Nothing there is filled or clipped, so it belongs to the documented ghost failure (`validation/wb_check/moving_final.png`). `test_color` (7) passes. Full-resolution PNG previews are slow to write (about 40 MB each). Demo sets still need alignment/times (Step 18) before the same script can run them.

## Step 15: Tone mapping and the ship decision — done (ship Durand)

Input: Step 14's linear sRGB radiance (`outputs/<set>/<role>/radiance.npy`, float32, DN/s scale). Both operators are scale-free (they normalise by the image's own statistics), so the DN/s scale needs no conversion. Output: display PNGs; ship decision waits on the demo sets.

**Done (**`hdr/tonemap.py`**,** `scripts/run_tonemap.py`**,** `scripts/fig_tonemap.py`**,** `tests/test_tonemap.py`**):**

1. **Luminance** floored at 10⁻⁴ × median L; weights 0.2126 / 0.7152 / 0.0722.
2. **Global (extended Reinhard):** key a = 0.18; `L_w` = 99.9th percentile of `L_s`. Bracket B: 0.1–99.9 percentile span **7.91 stops** (11.6–2800 DN/s); LED core 3.44 × 10⁶ DN/s.
3. **Local (Durand–Dorsey):** bilateral on log10 L at 1/4 resolution (σ_r = 0.4, σ_s = 2 % of width ≈ 121 px); robust base compression to target contrast **100**, `k` capped at 1. Bracket B base span 1.64 decades → **k = 1.0** (no compression). Weak test, as expected: on B the comparison is effectively "linear exposure vs Reinhard".
   - **White point (fixed after review):** the first version put display white at the 99.5th-percentile *base*, so every detail above it clipped: 2.35 % of bracket B's pixels had a channel at 254–255, against 0.47 % for Reinhard (the lamp-lit wall in the `leaves` crop was pure white). Now the 99.9th percentile of the final `k·(B − B_p99.5) + D` maps to white, like Reinhard's `L_w`, and the LED and bulb still saturate. Rerun: **0.27 %** of pixels have a channel at 254+ (a single channel can saturate before luminance reaches white), against 0.47 % for Reinhard; the wall in `leaves` keeps its texture. White moved up 0.34 decades, so with k = 1 the local image is a linear exposure set by its brightest 0.1 % and is darker in the midtones than Reinhard (median 86 vs 116). Test: `test_durand_white_point_clips_about_one_per_mille`.
4. **Colour restore** with saturation **s = 0.7** (fixed).
5. **Gamut + sRGB encode** (`srgb_encode`): scale by max channel if any > 1, then OETF. PNGs: `outputs/.../tonemap_{global,local}.png`.
6. **Crops** in `bracket_03_night_eval/set.yaml`: `led`, `sign`, `fern`, `leaves`, `ghost` (Step 11 moving box). Figure: `validation/tonemap_bracket_03_night_eval_bracket_B_crops.png` (and moving). Demo-set crop boxes still null until Step 18.
7. **Timing** (24 MP, 3 runs after warm-up, Ryzen 9 5900XT): Reinhard **5.34 ± 0.08 s**, Durand **6.58 ± 0.07 s** (after the white-point fix). Params: `validation/tonemap_params.json`. Reinhard's time is mostly float64 numpy overhead (two percentiles and the colour power on 72 M values), not the operator; float32 and `np.partition` would cut it if Step 19's timing needs it. The bilateral (91 px window at 1/4 resolution) checked separately: it smooths texture and keeps a 2-decade edge.
8. **Ship decision (Step 18):** **Durand (local).** On `bracket_02_night` (realigned), k = 0.66 (base span 3.02 decades). At 100 %: Durand keeps the aquarium and the lamp-lit wall (`lamp_edge`) that Reinhard blows out, and shows no halo on `plant_edge` (dark leaves against the bright wall) or `aquarium`. Pixels with a channel at 254+: Durand 0.53 %, Reinhard 8.6 %, Mertens 1.8 %. **Cost:** Durand is the darkest of the three (luma median 31 vs Reinhard 86, Mertens 56; p1–p99 spread 148 vs 215 / 218), because white sits at the output's 99.9th percentile and the base is compressed only to contrast 100. CLI default `--tonemap local`; Reinhard stays in the comparison figure. Day set omitted.
9. **Tests:** `test_tonemap` passes. Outputs and crop figures were rerun after the white-point fix.

## Step 16: Mertens comparison (display space) — done

Input: the frames of `bracket_03_night_eval` / `bracket_B` (all 12, none blurred) with their Step 7 shifts, the set's white-balance gains (`outputs/<set>/wb_gains.json`) and the Step 15 crops. Output: `outputs/<set>/<role>/mertens.png`, `mertens.json`, and a crop figure next to both Step 15 operators. Mertens is **not scored** on the radiance metric: it never produces radiance, so there is nothing for e(p) to compare against R.

**Done (`hdr/mertens.py`, `scripts/run_mertens.py`, `scripts/fig_mertens.py`, `tests/test_mertens.py`):**

1. **Per-frame display render** (`render_display_frame`): warp (Step 7 shifts) → fill defects → this frame's clipped mask at `S_emp` (into the hard demosaic mask only) → /`S_emp` (no /t) → hybrid demosaic → set WB gains → neutralize the **merge's** `clipped` mask (`mosaic_maps.npz`, 18 sites, same for every frame) → **clamp at 1** → row-normalised CCM → `srgb_encode` → uint8.
2. **Two fixes from the review**, both about how a frame's clipped sites are shown:
   - *Contour rings.* The first version neutralized each frame's own clipped sites (dilated, R=G=B=max). Each frame clips at a different level, so every frame carried a hard-edged white blob in a different place, and Mertens' contrast weight blended those edges into nested purple/white rings around the LEDs. Fix: neutralize only the merge's `clipped` mask.
   - *Lavender walls.* With no per-frame handling, a site clipped in this frame reads (1, 1, 1) and after the gains (1.34, 1, 3.22); `srgb_encode` scales that to a lavender that has only one channel at 1, so Mertens' well-exposedness weight does not suppress it, and the lamp-lit wall in `leaves` came out lavender. Fix: clamp each white-balanced channel at 1 (this frame's white), as a camera rendering does. The clamp is continuous in radiance, so it draws no rings; a neutral surface clips to white and gets low weight.
   - Crop checks: `validation/wb_check/check16_led_neutralize.png`, `check16_clamp.png` (git-ignored).
3. **Fuse** with `cv2.createMergeMertens()` defaults; clip to [0, 1]; write PNG (no second gamma).
4. **Figures:** `validation/mertens_bracket_03_night_eval_bracket_B_crops.png` (Reinhard / Durand / Mertens × 5 crops) and `..._full.png` (1/6).
5. **Stats** (`mertens.json`, not a score), after the final fix: pixels with a channel at 254+ — Mertens **0.018 %**, Reinhard 0.47 %, Durand 0.27 %; luma median 112 / 122 / 91; p1–p99 spread **157** / 171 / 162 (Mertens flattest: p99 177 vs 206 for Reinhard, so highlights are compressed hardest). Render 168 s (12 frames, mostly the hybrid demosaic), fuse 34 s. The rerun crops show no rings round the LEDs and a neutral, textured wall in `leaves`; the LED cores are white as in the radiance renders. Sign and ghost come out brighter and more saturated than Reinhard (the saturation weight); fern detail matches Reinhard.
6. **Report:** display-space only, not scored. Better: needs no times, noise model or tone-map parameters; highlights compressed into range with almost nothing clipped. Worse: no radiance (cannot be re-tone-mapped, scored, or used for noise maps); colour comes from 8-bit, per-frame clipped renders, and per-frame clip handling is a design choice that visibly changes the result (rings, lavender); flattest global contrast of the three. Rerun on `bracket_02_night` in Step 18.
7. **Tests:** `test_mertens` (5) passes: display range; a `neutral_mask` site renders white; a frame-clipped site renders white with the clamp and coloured without; the clamp is continuous on a neutral ramp; Mertens of identical frames returns the frame.

## Step 17: Time-budget analysis and photon map (off-label) [SKIPPED]

**ON HOLD (Dec 9).** Skipped for time; do it only if time is left after Step 21. Until then:
- Nothing downstream depends on it. Steps 18–21 below are written without it; `test_budget_prediction` stays skipped with its reason.
- The report states that ambition 4 was planned and not carried out (Step 21: decisions-and-verification statement), and the black-floor bias is described from the model only.
- If time appears, do the **prediction half first**: it needs no capture and gives the report a prediction table and a tested model even without the shoot.

**Status: the budget set is not shot yet** (`images/budget/set.yaml` holds placeholders). Do this step in two halves: the prediction and its tests now, the measurement after the shoot (Step 4, with the additions below). All of this goes in `hdr/budget.py` (stubs exist: `snr_predicted`, `floor_clip_bias`, `photon_map`) and `scripts/fig_budget.py`, run with `--set budget`.

**Units.** Work in **photoelectrons**, per mosaic site (no demosaic, no white balance):

- radiance in e⁻/s is `Φ = M / K`, with M in DN/s and K = 0.4423 DN/e⁻;
- σ_r = √1.01 DN = **2.27 e⁻** (Project 1);
- `hi` = 0.85·S, about 31,100 e⁻ on G, and `lo` = 10 DN = 22.6 e⁻ (frozen in `operating_point.json`).

**Times.** Use the **estimated** times from Step 8, not the nominal ones. The same shutter gave: 1 s = 1.000 (anchor), 2 s = 1.996, 4 s = 4.02, 8 s = 8.09, 15 s = 16.26 and 30 s = 32.62 s (`shutter_times.json`, bracket A). So the "30 s" budgets are not equal:

| Strategy | Frames | Light collected (s) |
|---|---|---|
| S1 | 1 × 30 s | 32.6 |
| S3 | 15 + 8 + 4 + 2 + 1 s | 31.4 |
| S2 | 15 × 2 s | 29.9 |
| S2b | 30 × 1 s | 30.0 |

A midtone "tie" therefore already has S1 ahead by 0.2–0.4 dB. Check the times on this set with the adjacent-pair ratios of S3's frames (the Step 8 method). If they agree within about 1 %, keep the eval-set table.

**1. Prediction (pre-registered).** Compute it, save `validation/budget_prediction.json` and the predicted-curve figure, and **commit them before the shoot**. That's what makes "write it before looking" checkable.

- **Combiners, defined exactly as they will be measured:**
  - **S1:** x/t.
  - **S2, S2b:** equal-weight mean of x/t over the burst; a site is clipped (no value) if the burst mean is above `hi`. Testing the mean rather than each frame avoids the own-value selection bias (Step 20, item 5).
  - **S3:** the shipped M3 at the frozen point. Frames whose prediction `K·Φ·t_j` lies outside [`lo`, `hi`] get weight 0. When every frame is below `lo`, the site falls back to the longest frame (`WeightedMerge.finish`).
- **Without the floor:** for the frames used, `U(Φ)`, the inverse-variance combination gives
  ```
  SNR_pred(Φ)² = Σ_{j ∈ U(Φ)}  (Φ t_j)² / (Φ t_j + σ_r²)
  ```

  For a burst of n equal frames this reduces to `Φ T / sqrt(Φ T + n σ_r²)`, with T = n·t. Two consequences:
  - Because of `lo`, **S3 in the deep shadows is the 15 s frame alone** (16.3 s of light, not 31.4 s): below Φ ≈ 1.4 e⁻/s even that frame is below `lo`, and the fallback takes it. The 8 s frame only joins above about 2.8 e⁻/s.
  - S3's curve has steps: each time a longer frame clips, it loses that frame's light (−3 dB at Φ ≈ 1,900 e⁻/s, where the 16 s frame drops out).
- **The floor-clip twist.** The D5200 clips at black (black level 0), so a frame reads `max(0, x)` with x ~ K·Poisson(Φt) + N(0, σ_r²) in DN. In the 1 s and 2 s burst frames the deepest shadows have means near or below σ_r. Every frame is then biased upward, and averaging 15 or 30 frames does not remove a bias.
  - Compute `E[max(0, x)]` and `Var[max(0, x)]` exactly: sum over the Poisson count of the clipped-Gaussian moments, `m·Φ(m/σ) + σ·φ(m/σ)` and the matching second moment (Project 2's `clipped_gaussian` gives the same form).
  - For a combiner with weights w_j, bias = `Σ w_j (E_j/(K t_j) − Φ)` and variance = `Σ w_j² Var_j/(K t_j)²`.
  - Predict the RMS error as `sqrt(var + bias²)`, and SNR as `Φ / RMS`.

**Predicted values** (from this model with the numbers above; regenerate them in `budget_prediction.json`):

| Φ (e⁻/s) | S1 | S2 (15 × 2 s) | S2b (30 × 1 s) | S3 |
|---|---|---|---|---|
| 0.1 | 1.9 dB | −13.1 (−5.3 without floor) | −19.1 (−8.0) | −2.2 |
| 0.3 | 8.1 | −2.5 (3.2) | −8.9 (1.0) | 4.1 |
| 1 | 14.5 | 9.6 (10.9) | 3.7 (9.7) | 10.9 |
| 3 | 19.7 | 17.0 | 15.5 (16.2) | 18.1 |
| 10 | 25.1 | 23.8 | 23.0 | 24.3 |
| 100 | 35.1 | 34.7 | 34.6 | 34.9 |
| 900 | 44.7 | 44.3 | 44.3 | 44.5 |
| 2,000 | clips (above 955) | 47.8 | 47.8 | 44.8 |
| 15,000 | — | 56.5 | 56.5 | 46.5 |
| 30,000 | — | clips (above 15,600) | 59.5 | 44.8 |
| 32,000 | — | — | clips (above 31,100) | clips |

What this predicts:

- **Deep shadows:** S1 wins. S3 costs about 4 dB there (half the light, from one frame). The bursts lose 15–20 dB, mostly from the floor bias: without the floor the loss would be 7–10 dB. The floor bias dominates below about 1 e⁻/s for S2 and 2 e⁻/s for S2b, and is negligible for S1 and S3.
- **Midtones (about 5–900 e⁻/s):** shot-noise limited, all within 0.6 dB; the order follows the light collected.
- **Highlights:** S1 clips at about 955 e⁻/s. Above that, the **bursts beat S3 by 3–15 dB**, because S3 keeps only its unclipped short frames. S2b reaches exactly as far as S3: both clip in a 1 s frame at about 31,000 e⁻/s.

So the earlier claim that the bracket "is the only strategy that keeps the highlights" is wrong once S2b is shot. The real trade is shadows (S1, then S3) against highlights (S2b). S3 is the only strategy with no unusable regime: within 4 dB of S1 in the shadows and midtones, and unclipped up to the 1 s clip, though 3–15 dB behind S2b there. Phrase the verdict that way and check it against the measurement.

**Tests** (now; Step 20 item 6b):

- A Monte Carlo of each combiner (Poisson + Gaussian in DN, floor clip at 0, `hi`/`lo` applied, S3 through the real `WeightedMerge`) matches `SNR_pred` including the bias, within sampling error, at about 0.1, 1, 10, 1,000 and 20,000 e⁻/s.
- A burst with mean below σ_r has a bias that does not shrink with n.

**2. Additions to the shoot (Step 4).**

- A **1 s bookend** before S1 and after each repeat, to get light-level gains. Step 13 found 1.4 % of drift between brackets, and the budget set otherwise has no way to separate drift from a combiner's bias.
- **Choose the light with the test frame** so that the darkest large region reads about 1–3 DN at 30 s (Φ ≈ 0.1–0.2 e⁻/s) and the bright region clips at 30 s but stays below about 0.8·S at 1 s. All three regimes and the floor effect then sit in the frame.

**3. Measurement.**

- **Load and align:** all frames on the mosaic, with defects filled; add the 30 s hot pixels from the two lens-cap darks (`calib.hot_pixels`) to this set's mask. Run Step 7 against the reference's mean and drop blurred frames.
- **Floor check first:** the mean of the two lens-cap darks (outside defects) should equal `σ_r/√(2π)` = 0.40 DN, and their variance `σ_r²(1/2 − 1/(2π))` = 0.34 DN². This is a direct test of the floor model before any strategy data.
- **Reference R:** the 20 × 30 s stack where its mean is below 0.85·S, and the 20 × 1 s stack elsewhere (as in 1.6), divided by the estimated times and converted to e⁻/s.
  - **Debias R's deep shadows:** the 30 s reference shares S1's floor bias, so S1 would look falsely good there. Invert `E[max(0, x)]` per site from its 20-frame mean (σ_r known), and score only bins where the reference mean is above about 0.5 DN, where the inversion is well conditioned.
  - Record R's own variance (its per-site variance / 20) for the noise correction.
- **Light level:** one gain per strategy and repeat, from the bookends. Divide it out, and report it.
- **Bins:** log-spaced bins of reference Φ (about 8 per decade), pooling all colour planes (Φ is per site), with at least 1,000 sites per bin. For each strategy and repeat:
  - RMS error = `sqrt(mean((x − R)²) − mean(Var_R))`, its bias `mean(x − R)`, and SNR = `mean(R)/RMS`;
  - error bars from the two repeats (with n = 2, report both values or half their difference, and say so).

**4. Figure** (`validation/budget_snr.png`): measured SNR (dB) against Φ (log axis) for S1, S2, S2b and S3, with the predicted curves with and without the floor bias, and the three regimes shaded. Annotate S1's clip, the S2/S3 crossover above it, and where the floor bias separates the burst curves. Add a second panel: measured bias against predicted bias for the bursts.

**5. Verdict paragraph.** Fill in from the measurement: "For about 30 s of light on this camera at ISO 100, the bracket costs X dB against a single frame in the deepest shadows, ties in the midtones within Y dB, and loses Z dB to a 1 s burst in the highlights while reaching the same clip point. A burst only makes sense when ___ (the highlights matter and the shadows are above about 2 e⁻/s)." Then say:

- whether the floor-clip bias was visible, and whether the model predicted its size;
- whether the times measured on this set matched the eval set's.

**6. Photon-count map** (from the reference, which has the least noise; S3's merge as a check):

- Map photoelectrons per second per photosite, as 2×2-block means so the Bayer pattern doesn't show, on a log10 colour scale. Annotate the darkest region, a midtone and the lamp. Also give the values per µm²: pixel pitch 23.5 mm / 6000 ≈ 3.9 µm, so about 15 µm².
- Overlay the **"fewer than 1 photoelectron per frame" region** for the 1 s burst (Φ < 1 e⁻/s), and its outline for the 2 s burst (Φ < 0.5 e⁻/s). That's where the bursts read out almost pure read noise, and where the floor bias is largest, which ties the map to the verdict.
- Units: say **photoelectrons**, not photons. Photons would need the sensor's quantum efficiency, which you haven't measured. If you want a photon number, state an assumed QE and label it as an assumption.
- The time scale is relative to the 1 s anchor from Step 8. Say so, because absolute e⁻/s depend on that anchor being right.

**Outputs:** `validation/budget_prediction.json` (committed before the shoot), `validation/budget.json`, `budget_snr.png`, `budget_photon_map.png`, and `results3.json` keys added when measured (a template line for each, same order).

## Step 18: Generalization to the demo sets (and the ship decision) — done (night); day omitted

**Done on `bracket_02_night`:** alignment → `validation/alignment_bracket_02_night.json` (target: the 1 s step `bookend3` alone, `--max-spread 1.5`; all 12 `bracket_full` frames trusted, shifts −1.1 to +4.1 px; see the review below); times → `validation/shutter_times_bracket_02_night.json` (15/30 s long as on eval: 16.24 / 32.77 s; shorts from the eval-set table); colour (WB R 1.136 / B 3.700); crops in `set.yaml`; tone maps (12.53 stops p0.1–p99.9, Durand k = 0.66); Mertens; `validation/demo_bracket_02_night.png`. **Ship Durand** (see Step 15; rechecked after the realignment). `bracket_01_cloudy_day` omitted for time. Evening and ND8 not shot.

**Review (Dec 10): the first alignment was wrong.** The review found red/blue/yellow outlines on the plant leaves against the lamp-lit wall (`validation/wb_check/check18_fringe.png`) and traced a misalignment, below. The misalignment was real and is fixed, but it was **not** the cause of the outlines (see *After the rerun*).
- Cause: the camera moved during this session. Bookends 2 and 4 sit about 4.7 px (x) from bookend 3, and the bracket frames sit at 0–4 px. The target was the mean of the four bookends, a double image, so five short frames came out untrusted (left unwarped) and the trusted shifts were biased.
- Fix: `run_align.py --target-files` takes one sharp target, the 1 s step of `bracket_full` (`bookend3`, DSC_0021). Measured against it, all six short frames are trusted (−1.1 to +3.6 px); 2 s and 15 s are 0.7 and 4.1 px; 4, 8 and 30 s are 2.4–3.2 px with tile spreads 1.1–1.4 px, so `--max-spread 1.5` (recorded in the JSON) warps them instead of leaving them ~3 px off. An independent whole-frame phase correlation gave the same offsets.
- New crop `plant_edge` (dark leaves against the bright wall): the halo and registration test `lamp_edge` was not (it is wall with a soft shadow).
- **After the rerun:** every `bracket_full` frame is trusted; bookend 1 (warm-up, not merged) is 6.6 px off and bookend 4 untrusted. Residual local misregistration against the 1 s frame, measured on the warped frames in three regions (plant, aquarium, centre), is at most 1.1 px (the long frames drift by about 1 px). Times barely moved (2 s 1.989 → 2.009, 30 s 32.41 → 32.77 s), k 0.662 → 0.661.
- **The outlines remain** (`validation/failure_edge_fringe.png`: Reinhard, Durand, Mertens). They are already in the linear radiance as thin orange/blue edges where a dark leaf meets a wall about 100× brighter (demosaic across an extreme edge, plus up to about 1 px of lateral colour); a linear render of the same crop with MHC, bilinear or the hybrid all show them at a similar level (`validation/wb_check/check18_demosaic_fringe.png`). Reinhard pushes the wall to near white, which makes them vivid; Durand keeps the wall grey and shows them faintly; Mertens least. They go in the report as a fabrication item (colour invented at extreme edges), not as a registration failure.
- Rerun chain: `run_align.py --set bracket_02_night --roles bookend bracket_full --target-role bookend --target-files bookend3_t01000ms_1s_DSC_0021.NEF --max-spread 1.5 --out validation/alignment_bracket_02_night.json`, then `run_shutter_times.py` (`--check-role none --ref-roles none`), `run_color.py`, `run_tonemap.py`, `fig_tonemap.py`, `run_mertens.py`, `fig_mertens.py`, `fig_demo_sets.py`, each with this set's `--alignment` / `--times` files.

**Order (as planned):** `bracket_02_night` first (lamps, steady light, a bulb clipped in every frame: the set that decides the tone map), then `bracket_01_cloudy_day` (daylight preset, 17.6 % light drift). If time runs short, the night set alone is enough for the ship decision; the day set then becomes one figure or a stated omission. Evening and ND8 are not shot: drop them from the report.

**Don't overwrite the evaluation set's files.** `validation/alignment.json` and `validation/shutter_times.json` hold `bracket_03_night_eval`, and every later script reads them by default. Write the demo sets to their own files and pass them explicitly:
- `validation/alignment_<set>.json`, `validation/shutter_times_<set>.json`;
- `run_color.py`, `run_mertens.py`: `--alignment validation/alignment_<set>.json` (and `run_color.py --times validation/shutter_times_<set>.json`).

**1. Alignment** (Step 7; `run_align.py --set <set> --roles bookend bracket_full --target-role bookend --target-n 4 --out validation/alignment_<set>.json`):
- Target: the mean of the 1 s bookends. In the day set the bookends differ in level by up to 17.6 %; alignment only needs structure, but check that the tiles come from regions that are well exposed at 1 s.
- In `bracket_02_night` drop `warmup` (it is not in `bracket_full`); bookend 3 is the 1 s step of `bracket_full`.
- Add blurred frames to the set's `blurred:` list, and check the shifts are as small as on the eval set (tripod).

**2. Effective times** (Step 8; `run_shutter_times.py`):
- The script is written for the eval set (`--check-role bracket_B`, four reference stacks). Make both optional: with `--check-role ""` and no `--ref-roles` it skips the B-vs-A check and the reference match and writes only `merge_times_s[<role>]`, the pair table and the method. Run with `--role bracket_full --out validation/shutter_times_<set>.json --alignment validation/alignment_<set>.json`.
- Night set: expect the eval set's pattern (15 and 30 s about 6.7 % long; below 0.1 s registration-limited, so take those from even patches as in Step 8, or fall back to the eval set's estimated times for the four shortest frames and say so).
- Day set: the ratio chain gives **effective exposures** that absorb the light drift. That is the point of this set: compare them with nominal × the bookend drift interpolated in time (`validation/bookend_drift.json`); agreement to a few percent is the check.

**3. Colour** (Step 14): `run_color.py --set <set> --role bracket_full --alignment ... --times ...`. `bracket_02_night`: gains from its `wb_patch` (expect about R 1.13, B 3.72); day set: daylight preset. Check the patch after white balance and after the CCM, as in Step 14, and look at the ×1/64 preview around the bulb (clipped in every frame: filled from the shortest frame, a lower bound, neutralized).

**4. Crops** in each `set.yaml` (`crops:`, 384 px boxes, even coordinates), for the tone-map, Mertens and failure figures:
- `bracket_02_night`: the bulb (clipped in every frame), a window or lamp edge (halo test), a deep shadow, a mid-tone texture, a saturated colour.
- Day set: the window (bright side), the window frame against the room (halo test), an indoor shadow.

**5. Tone maps and Mertens:** `run_tonemap.py`, `fig_tonemap.py`, `run_mertens.py` (with `--alignment`), `fig_mertens.py` for `--role bracket_full`. Record per set: the 0.1–99.9 % span in stops, Durand's base span and `k`, clipped fraction, luma median and p1–p99 spread, timing.

**6. Ship decision** (record it in Step 15, the guide's status and `decision.tex`). Decide on `bracket_02_night` (and the day set if done), with the parameters still fixed:
- If `k` = 1 again (base span under 2 decades), Durand is only a linear exposure: **ship Reinhard** (simpler, faster, brighter midtones).
- If `k` < 1: ship **Durand** only if, at 100 % on the edge crops, it shows no halo you would call an artefact and keeps visibly more shadow and highlight detail than Reinhard; otherwise ship Reinhard. Name the crop that decided it.
- Set the CLI default (`--tonemap`) to the shipped operator, and keep the loser in the report's comparison figure. Mertens stays a display-space comparison either way.

**7. Noise maps and the demo figure** (`scripts/fig_demo_sets.py --set <set>`): from `mosaic_maps.npz` (`variance`, `radiance_mosaic`), the predicted SNR map `M/sqrt(Var[M])` on a log scale (G plane is enough) and the predicted SNR at the crops. There is no reference for these sets; say so and lean on these maps. Figure per set: shipped tone map, Mertens, predicted SNR map. The moving-object comparison (M1 false colour vs M3j) stays the eval set's `moving` role (Steps 11, 14).

## Step 19: Command-line tool and timing — done

1. **CLI** (`python -m hdr`): full pipeline from a bracket folder or `sample`; writes `radiance.hdr`, `radiance.npy`, `variance.npy`, `tonemapped.png`, `run.json`. Defaults: `--weights optimal`, `--no-joint`, `--times estimated`, `--tonemap local` (shipped Durand), `--lo/--hi` from `operating_point.json`.
2. **Latency** (`scripts/measure_latency.py`; Ryzen 9 5900XT, CPU only; first run discarded):
   - **Full resolution** (`--set bracket_03_night_eval --runs 4`, `validation/latency_full.json`): the CLI's default role is `bracket_A` (first key of `merge:`), **11 frames** (the blurred 1/4 s dropped), 6036×4020 mosaic. End-to-end **37.1 ± 0.1 s** (3 runs). Stages: NEF decode 3.9 s, warp 0.7 s, **merge 13.6 s** (the CLI's 18.2 s "merge" stage includes the decode and warp), demosaic + colour 10.5 s, Durand 6.0 s, write 2.1 s. **Slowest stage: the merge** (two weighted passes over 11 full frames: M2 for Φ̃, then M3), then demosaic + colour.
   - **Sample** (512×512, 12 frames, no NEF decode; 10 runs, 9 kept, `validation/latency.json`): **1.31 ± 0.08 s**; merge 0.43 s and demosaic + colour 0.42 s are tied.
   - Context, not pipeline stages: Reinhard 5.3 s, Durand 6.6 s (Step 15); Mertens on 12 frames 168 s render + 34 s fuse (Step 16). Not measured: a 1024² crop.
   - Earlier `latency.json` had 3 runs and ignored `--set` (always the sample); both fixed in the script.

## Step 20: Tests (`tests/`) — done

**Status (Dec 9, late):** **91 pass, 1 skipped** (`test_budget_prediction`, Step 17 not shot). Synthetic recovery and sample smoke are implemented. **6b stays skipped** with the Step 17 hold reason.

1. **Synthetic recovery:** a known radiance ramp spanning about 20 stops, "exposed" at known times using `add_poisson_gaussian_dn` with K and σ_r, clipped at 0 and S. M3 must recover it within 3× the predicted std everywhere it has weight.
2. **Optimal beats hat** on the same synthetic bracket (lower RMS error).
3. **Joint weights remove false color:** a synthetic neutral edge that moves between frames. M1 produces chroma ≠ 0 at the edge; M2 produces chroma ≈ 0.
4. **Exposure-time estimator:** frames generated at 1/64 s but labeled 1/60 s. The estimator returns 1/64 within 0.2%.
5. **Selection bias:** a pixel with its mean just below `hi`. The mean of included draws is unbiased with the predicted-value test and biased low with the own-value test.
6. **Tone map sanity:** output is in [0, 1] and monotonic in input luminance for the global operator.

6b. ⏸ (on hold with Step 17) **Time-budget prediction:** a Monte Carlo simulation of each strategy (Poisson + Gaussian, floor clip at 0) matches `SNR_pred`, including the bias term, within sampling error.
6c. **Config:** loading a `set.yaml` whose `aperture` disagrees with EXIF raises an error.
7. **Smoke test** on the committed `sample/` crop bracket: the CLI runs end to end.

## Step 21: Report and packaging — done (packaging); report body filled from results

**Done:** README headline table; `sample/bracket.npz`; `results3.json` + template keys for ship/demo/latency/Step 17 skip; `decision.tex` (ship Durand, demo night, skip 17, 91 pass / 1 skip, latency); `resume_line.tex`; `report.tex` numbers and omissions; Step 17 one sentence (not shot). Day set omitted. Rebuild `decision.pdf` after TeX edits.

**Figures and tables (in report order):**

1. Pipeline diagram
2. Capture summary table (sets, frames, light, filter) with a pointer to the logs in the repo
3. Linearity plot, residual plot, intercepts
4. Shutter-time table (nominal vs. estimated), drift and jitter
5. Alignment shift table
6. Noise-model validation plot
7. Headline ablation table (bracket B), operating point, sensitivity
8. SNR-vs-radiance curve and DR in stops, with the reference residual noise stated
9. Joint vs. per-channel crops
10. Tone mapping comparison, ship decision, Mertens comparison
11. ⏸ Time-budget figure, verdict and photon-count map (only if Step 17 is done; otherwise one sentence in the statement)
12. Demo-set results (`bracket_02_night`, and `bracket_01_cloudy_day` if done): shipped tone map, Mertens, predicted SNR map
13. Timing table with the slowest stage named

**Most inputs already exist:** `linearity_*.png`, `bookend_drift.png`, `noise_model.png`, `merge_v2_*.png`, `eval_snr.png`, the tone-map and Mertens crop figures; tables come straight from `shutter_times.json`, `alignment.json`, `eval.json` and `operating_point.json`. The `fig_*.py` stubs for those can stay stubs if the report builds the tables from the JSON; write only what is missing (pipeline diagram, capture table, demo figure).

**Three failure crops:** (1) a local tone-map halo at the window frame (or, if Durand shows none, the Mertens contour rings from Step 16 as the display-space failure), (2) the moving-object ghost (M1 false color vs. M2 neutral ghost), (3) a highlight clipped in every frame (the bulb in `bracket_02_night`, clipped even at 1/60 s), shown with its flag mask.

**Fabrication paragraph** (what the pipeline can invent, and how you checked):

- The merge can average moving objects into ghosts (shown).
- Per-channel clipping invents colors that were never there (shown and fixed).
- Local tone mapping invents edge contrast and halos (full-resolution crops).
- Demosaicing invents color at edges (inherited from Project 2).
- Lens glare adds light that isn't in the scene next to bright sources. It wasn't measured; say so.
- Black floor clipping makes the deepest shadows read brighter than they are. Not measured (Step 17 on hold): state the size from the model (a frame whose mean is near σ_r reads high by a fraction of σ_r) and that the merge's `lo` cut keeps such frames out of M3.
- Smoothing Φ̃ only sets the weights, never the merged values.
- Exposure fusion depends on how each frame's clipped sites are shown: the first Mertens version drew contour rings and lavender walls (Step 16, fixed).
- Checks: comparison with the reference, full-resolution crops, the unwarped noise-model check (Step 13).

**Decisions-and-verification statement:** what you decided (list 1.4), what you verified and how (intercepts, time table, noise-model agreement, tests, predicted vs. measured SNR), and what you did not verify: highlights (no flat in-band patch above about 1000 DN/s), the demo sets (no reference), and **ambition 4 (the time budget), planned and not carried out for time**.

**Packaging:**

- `README.md`: problem, diagram, headline table, how to run on your own bracket, one-command reproduction (`uv run python scripts/reproduce.py --sample`) that regenerates at least one figure from `sample/`.
- `sample/`: a cropped bracket (for example 512×512 per frame, all frames) as `.npz` with its EXIF table, a few MB, committed.
- `results3.template.json` → `results3.json`, in the same style as Project 2.
- Resume line.
- A final single PDF: report + statement + repo URL. Check that the repo is public and that the URL works logged out.

## Step 22 (optional): ND8 day reshoot and rerun

**Status:** optional since Dec 9. The rainy-day set at f/8 is unclipped at 1/60 s, so nothing in the report depends on this. Do it only on a sunny day, for a higher-contrast day set.

By now the pipeline is frozen and tested. This is capture plus one command.

1. **Before shooting:** screw on the ND8 and look through live view for an X-shaped pattern or a strong color cast. A fixed ND shouldn't have either; if it does, note it. Clean the filter.
2. **Shoot** per Steps 1 and 3: same tripod position (tape marks), same focal length (taped), f/11, ISO 100, shortest frame 1/60 s. Check that the brightest region is unclipped at 1/60. Bookend, bracket, bookend. Run the Step 5 checks before packing up.
3. **Capture log:** `images/day_nd8/capture_log.md`, with the filter brand and model.
4. **Config:** copy `images/bracket_01_cloudy_day/set.yaml` to `images/day_nd8/set.yaml`, then change `name`, `folder`, `aperture: 11`, `filter: ND8`, and the `frames` lists. Keep the crop boxes if the composition matches; check one crop by eye. Point `wb_patch` at the daylight gray card (below).

**Gray cards.**

- **White balance:** put one card in the scene, lit by daylight near the window, and use it as `wb_patch`. This replaces the Daylight preset for the day set and corrects any ND color cast automatically.
- **The mixed-light problem, measured:** if you have two cards, put the second one under lamplight deeper in the room. The difference in chromaticity between the two cards in the radiance map (for example the R/G and B/G ratios, or the angle between them) shows that no single white balance is correct for the scene. One number and one sentence for the Step 14 decision.
- **ND8 check:** before the bracket, shoot the card twice at the same aperture: without the filter at a short time (daylight doesn't flicker, so shorter than 1/60 is fine here) and with the filter 3 stops longer. The ratio of the card's mean per channel, after dividing by the estimated times, gives the filter's actual strength in stops and its per-channel transmission. You learn whether an ND8 is really 3.0 stops and whether it's neutral, and it gives you a measured line for the capture log.
- **Tonight:** use a sheet of white printer paper as the neutral patch for the night and evening sets. Under lamps that's fine. In daylight, the paper's optical brighteners fluoresce slightly blue, which is another reason to use the card for the day set.

5. **Run:** `uv run python scripts/reproduce.py --set day_nd8`. Shutter-time estimation, alignment, merge, tone map and figures all rerun from the data; the operating point stays frozen. The f-number assertion catches a mislabeled folder.
6. **The rainy (f/8) vs. sunny ND8 figure** (only if same tripod position): the same crops from both sets, with three numbers: the fraction of clipped sites in the shortest frame, sharpness (for example mean gradient magnitude on the same textured crop), and the median predicted SNR from `Var[M]`. One sentence on what the extra contrast changes.
7. **Update the report:** add `day_nd8` as a demo set next to `bracket_01_cloudy_day`, and rerun `pytest` and the smoke test.
8. **If the filter doesn't arrive or the weather is bad:** ship with `bracket_01_cloudy_day`. Nothing else changes; the headline numbers never depended on the day set.
