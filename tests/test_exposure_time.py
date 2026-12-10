"""Exposure-time estimator (Step 20.4 / Step 8)."""

import numpy as np

from hdr.exposure import estimate_times, estimate_times_report, power_of_two_time


def _synthetic_bracket(actual_s: np.ndarray, seed: int = 0):
    """RGGB mosaics with a radiance ramp so every adjacent pair has overlap sites."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:64, 0:64]
    # 50 to ~40_000 DN/s: short frames light up the bright end; long frames keep the dark end.
    radiance = 50.0 * (800.0 ** (xx / 63.0))
    frames = []
    for t in actual_s:
        mean = radiance * t
        plane = rng.normal(mean, np.sqrt(0.44 * mean + 1.0))
        mosaic = np.empty((128, 128), dtype=np.float32)
        for y, x in ((0, 0), (0, 1), (1, 0), (1, 1)):
            mosaic[y::2, x::2] = np.clip(plane, 0, 16000)
        frames.append(mosaic)
    return np.stack(frames)


def test_exposure_time_estimator_recovers_1_64_labeled_1_60():
    """Frames generated at 1/64 s and labeled 1/60 s estimate 1/64 within 0.2%."""
    actual = np.array([1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
    labeled = np.array([1 / 60, 1 / 30, 1 / 15, 1 / 8, 1 / 4, 1 / 2, 1.0, 2.0, 4.0, 8.0, 15.0, 30.0])
    stack = _synthetic_bracket(actual)
    estimated = estimate_times(stack, labeled, saturation={"R": 16383, "Gr": 16383, "Gb": 16383, "B": 16383})
    assert abs(estimated[0] / (1 / 64) - 1.0) < 0.002
    assert abs(estimated[-1] / 32.0 - 1.0) < 0.002


def test_channels_agree_on_the_ratio():
    actual = np.array([1.0, 2.0, 4.0])
    stack = _synthetic_bracket(actual)
    report = estimate_times_report(
        stack, actual, saturation={"R": 16383, "Gr": 16383, "Gb": 16383, "B": 16383}
    )
    assert report["max_channel_spread_frac"] < 0.01
    assert abs(report["estimated_s"][1] - 2.0) < 0.01
    assert abs(report["estimated_s"][2] - 4.0) < 0.01


def test_power_of_two_labels():
    assert abs(power_of_two_time(1 / 60) - 1 / 64) < 1e-12
    assert abs(power_of_two_time(15.0) - 16.0) < 1e-12
    assert abs(power_of_two_time(1.0) - 1.0) < 1e-12


def test_short_times_from_even_patches():
    """Short frames labeled 1/60 and 1/30 really ran 1/64 and 1/32. Even patches
    calibrated on the long frames recover the short times, whatever the labels say."""
    from hdr.exposure import short_times_from_patches

    labeled = np.array([1 / 60, 1 / 30, 0.125, 0.5, 1.0, 2.0])
    actual = np.array([1 / 64, 1 / 32, 0.125, 0.5, 1.0, 2.0])
    radiance = np.zeros((128, 256))
    radiance[:, :128] = 3000.0   # bright even patch: in range from 1/64 s on
    radiance[:, 128:] = 800.0    # dimmer even patch: 25 DN at 1/32 s, 12.5 DN (out of range) at 1/64 s
    stack = np.stack([(radiance * t).astype(np.float32) for t in actual])
    patches = {"Gr": [[0, 0, 128, 128], [0, 128, 128, 256]]}
    out = short_times_from_patches(stack, labeled, patches, {"R": 20000, "Gr": 20000, "Gb": 20000, "B": 20000})
    assert set(out) == {0, 1}
    assert abs(out[0]["time_s"] / (1 / 64) - 1) < 1e-3 and out[0]["n_patches"] == 1
    assert abs(out[1]["time_s"] / (1 / 32) - 1) < 1e-3 and out[1]["n_patches"] == 2


def test_stack_jitter():
    from hdr.exposure import stack_jitter

    assert stack_jitter([1.0, 1.0, 1.0]) == 0.0
    assert abs(stack_jitter([0.99, 1.01]) - np.std([0.99, 1.01], ddof=1)) < 1e-12
