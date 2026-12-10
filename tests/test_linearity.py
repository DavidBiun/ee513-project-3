"""Linearity: patch mean vs shutter time, intercept, fractional residual (Step 8)."""

import numpy as np

from hdr.exposure import choose_patches, diagnose_residuals, linearity_patches


def _stack(times, radiance, offset=0.0):
    """RGGB mosaic whose every plane equals radiance * t + offset."""
    frames = []
    for t in times:
        value = radiance * t + offset
        mosaic = np.broadcast_to(value, (64, 64)).copy()
        frames.append(mosaic.astype(np.float32))
    return np.stack(frames)


def test_origin_fit_on_a_proportional_signal():
    times = np.array([0.25, 0.5, 1.0, 2.0, 4.0])
    # One mosaic-sized patch. Radiance 100 DN/s stays inside 20 .. 0.7*16383.
    stack = _stack(times, 100.0)
    result = linearity_patches(stack, times, [(0, 0, 64, 64)], saturation={"R": 16383, "Gr": 16383, "Gb": 16383, "B": 16383})
    patch = result["channels"]["Gr"][0]
    assert patch["n"] == 5
    assert abs(patch["origin_slope"] - 100.0) < 1e-3
    assert abs(patch["intercept"]) < 1e-3
    assert abs(patch["intercept"]) <= 2.0 * patch["intercept_se"] + 1e-6
    assert max(abs(v) for v in patch["fractional_residual"]) < 1e-6


def test_free_intercept_recovers_a_pedestal():
    times = np.array([0.5, 1.0, 2.0, 4.0, 8.0])
    stack = _stack(times, 80.0, offset=12.0)
    result = linearity_patches(stack, times, [(0, 0, 64, 64)], saturation={"R": 16383, "Gr": 16383, "Gb": 16383, "B": 16383})
    patch = result["channels"]["R"][0]
    assert abs(patch["intercept"] - 12.0) < 0.05
    assert abs(patch["intercept"] - 12.0) < 2.0 * patch["intercept_se"]


def test_shared_residual_when_one_time_is_mislabeled():
    # The 4 s frame really ran for 6 s. The long frames keep the origin slope honest,
    # so the error shows up as a shared fractional residual at 4 s.
    labeled = np.array([1.0, 2.0, 4.0, 8.0, 16.0])
    actual = np.array([1.0, 2.0, 6.0, 8.0, 16.0])
    frames = []
    for t in actual:
        mosaic = np.zeros((64, 128), dtype=np.float32)
        mosaic[:, :64] = 50.0 * t
        mosaic[:, 64:] = 400.0 * t
        frames.append(mosaic)
    result = linearity_patches(np.stack(frames), labeled, [(0, 0, 64, 64), (0, 64, 64, 128)], saturation={"R": 20000, "Gr": 20000, "Gb": 20000, "B": 20000})
    # Both patches should agree on the sign and size at the mislabeled 4 s.
    fracs = []
    for box in result["channels"]["Gr"]:
        at_4 = dict(zip(box["times"], box["fractional_residual"]))[4.0]
        fracs.append(at_4)
    assert fracs[0] > 0.1 and fracs[1] > 0.1
    assert abs(fracs[0] - fracs[1]) < 0.02
    diagnosis = result["diagnosis"]
    assert diagnosis["shared_rms"] > diagnosis["within_rms"]


def test_choose_patches_spans_shadow_to_highlight():
    rng = np.random.default_rng(0)
    # Left half is a shadow (20 DN/s), right half a highlight (2000 DN/s).
    frames = []
    times = np.array([1 / 60, 1 / 8, 1.0, 8.0])
    for t in times:
        mosaic = np.empty((128, 256), dtype=np.float32)
        mosaic[:, :128] = np.clip(40.0 * t + rng.normal(0, 1, size=(128, 128)), 0, 15000)
        mosaic[:, 128:] = np.clip(800.0 * t + rng.normal(0, 1, size=(128, 128)), 0, 15000)
        frames.append(mosaic)
    levels = {"R": 16383, "Gr": 16383, "Gb": 16383, "B": 16383}
    chosen = choose_patches(np.stack(frames), times, levels, n_patches=2, mosaic_size=128, min_frames=2)
    boxes = chosen["Gr"]
    assert len(boxes) == 2
    assert {box[1] for box in boxes} == {0, 128}


def test_weighted_fit_is_not_pulled_by_the_brightest_frame():
    """Shot-noise data with one 1% error on the longest, brightest frame.

    An unweighted fit swings the intercept by about 12 DN through that frame's lever arm.
    The noise-weighted fit keeps it within a few DN.
    """
    times = np.array([0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
    truth = 300.0 * times
    observed = truth.copy()
    observed[-1] *= 1.01
    frames = [np.full((64, 64), m, dtype=np.float32) for m in observed]
    result = linearity_patches(np.stack(frames), times, [(0, 0, 64, 64)], saturation={"R": 20000, "Gr": 20000, "Gb": 20000, "B": 20000})
    patch = result["channels"]["Gr"][0]
    design = np.column_stack([np.ones(times.size), times])
    unweighted = np.linalg.lstsq(design, observed, rcond=None)[0][0]
    assert abs(unweighted) > 10.0
    assert abs(patch["intercept"]) < abs(unweighted) / 3.0
    # The weighted origin slope is close to the ratio of sums.
    assert abs(patch["origin_slope"] / (observed.sum() / times.sum()) - 1.0) < 0.002
