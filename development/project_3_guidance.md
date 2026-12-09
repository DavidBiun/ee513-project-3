Track A is a good call for your setup. A D5200 on a tripod with a remote shutter removes the biggest problem the assignment warns about (the phone moving when you touch the screen), and you have no data-acquisition risk, which the instructor names as the most common way this project goes wrong. You can start this week.

The lowest-effort version of Track A

If the goal is to finish fast, honestly evaluated, and with minimal new code, I'd build a tripod bracketed HDR pipeline with a classical (non-learned) pipeline. Here's why:

No ONNX export needed. The spec explicitly allows an entirely classical pipeline in Track A: you report end-to-end time and say which stage dominates. That deletes the whole export-and-onnxruntime piece and the "tuned baseline vs learned model" comparison.
Alignment is nearly free. On a tripod with a remote shutter, frames barely move. You already wrote alignment in Project 2, so reuse it as a safety net rather than a feature.
Deblurring is the expensive option. It requires kernel estimation, classical deconvolution, and a pretrained learned model, plus handheld blur captures. Skip it.
Burst vs. bracket: Bracket is simpler to evaluate. The robust merge for bursts is the "interesting" part but also more work. Bracket also gives you a clean verification test (the linearity check below).

Capture notes specific to your camera

Shoot RAW (NEF), in manual mode, and bracket by changing shutter time, not ISO. Keep aperture and ISO fixed.
Use manual focus or lock it, then zoom into the first and last frames to confirm both are sharp.
Pick a static scene with real dynamic range (a window with an interior, for example). Avoid anything moving, since the spec notes that moving objects break brackets in ugly color-shifted ways. If you want, include one deliberately moving thing as a documented failure case, which doubles as your failure analysis.
Keep a short capture log: camera, lens, settings, scene, lighting, frame count, filenames.
Also shoot a many-frame tripod average at a mid exposure (say 20-30 frames) as your reference for residual noise.

Minimal pipeline

Load NEF with rawpy (no demosaic or use linear output, subtract black level).
Verify linearity: plot signal vs. exposure time for a non-clipping patch. It should be a line through the origin. This is your cheap, strong verification.
Merge: weighted average of raw / exposure_time, down-weighting clipped and very dark pixels (per lecture 14).
Tone map: one global operator (e.g., Reinhard) and one local one (e.g., bilateral or OpenCV's Durand/Mantiuk). Say which you'd ship and why.
Baseline: the spec says a real baseline is required. Exposure fusion (Mertens, cv2.createMergeMertens) is the natural one for the same data, and it's a one-liner.

Metric and uncertainty

You need a number against something named, with an uncertainty. A reasonable choice: noise (std) in a flat patch of your merged radiance map vs. your tripod-average reference, reported as a mean ± spread over several patches or repeated brackets. Plus the dynamic range you recovered in stops (max usable / min usable radiance).

Deliverables checklist (so nothing surprises you late)

Public GitHub repo, .gitignore for the data folder before the first commit, one cropped sample committed (a .npy crop, a few MB), README with diagram and one-command repro, a couple of tests (e.g., the merge recovers a known synthetic radiance map), and commit history spread over the weeks.
Report PDF (3-4 pages), decisions-and-verification statement, resume line, all in one PDF.
Timing: mean ± std over repeated runs after discarding the first, at a stated image size and hardware.
Fabrication paragraph: for HDR, mention that merging can average away moving objects and tone mapping can create halos, and say how you checked (reference comparison, full-res crops).
Three failure crops: halos from local tone mapping, a moving object, and a clipped region are easy ones to find.

Time-saving tip

You can generate the tests cheaply: simulate a known radiance image, "expose" it at several shutter times with clipping and noise, and check that your merge recovers it. That's your known-case verification and a unit test in one.

If you want, I can sketch the repo structure, write the proposal (it's only one page and due in week 1), or draft the merge and linearity-check code. The proposal is probably the best next step since it's due first and I can fill it in from what we've just laid out.