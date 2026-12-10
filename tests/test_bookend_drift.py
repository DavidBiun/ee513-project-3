"""Bookend level and drift (Step 8)."""

import numpy as np

from hdr.exposure import bookend_drift, bookend_level, bookend_ratios


def _frame(level: float) -> np.ndarray:
    return np.full((64, 64), level, dtype=np.float32)


def test_bookend_drift_is_ratio_minus_one():
    first = _frame(1000.0)
    last = _frame(950.0)
    assert abs(bookend_drift(first, last) - (-0.05)) < 1e-6


def test_bookend_ratios_median_ignores_a_warmup_dip():
    stack = np.stack([_frame(950.0), _frame(1000.0), _frame(1000.0), _frame(1000.0)])
    report = bookend_ratios(stack, reference="median")
    assert abs(report["ratios"][0] - 0.95) < 1e-3
    assert abs(report["ratios"][1] - 1.0) < 1e-3
    assert report["max_abs_drift"] > 0.04


def test_bookend_level_skips_clipped_sites():
    mosaic = _frame(1000.0)
    mosaic[0::2, 0::2] = 16000  # R clipped
    level = bookend_level(mosaic, saturation={"R": 16383, "Gr": 16383, "Gb": 16383, "B": 16383})
    assert abs(level - 1000.0) < 1e-3


def test_common_mask_keeps_a_light_change_exact():
    """The scene dims by 20% between bookends and the bright frame clips some sites.

    With one common mask the ratio is exactly 0.8. A per-frame mask would drop the
    clipped sites from the bright frame only and report a smaller change.
    """
    rng = np.random.default_rng(3)
    scene = rng.uniform(100.0, 14000.0, size=(64, 64))
    sat = {"R": 16383, "Gr": 16383, "Gb": 16383, "B": 16383}
    bright = np.minimum(scene * 1.0, 16383).astype(np.float32)
    dim = np.minimum(scene * 0.8, 16383).astype(np.float32)
    assert (bright >= 0.7 * 16383).any() and not (dim >= 0.7 * 16383).all()
    report = bookend_ratios(np.stack([bright, dim]), saturation=sat, reference="first")
    assert abs(report["ratios"][1] - 0.8) < 1e-5
    assert abs(bookend_drift(bright, dim, saturation=sat) - (-0.2)) < 1e-5
    # The per-frame level (no common mask) understates the change: that was the bug.
    per_frame = bookend_level(dim, saturation=sat) / bookend_level(bright, saturation=sat)
    assert per_frame > 0.81
