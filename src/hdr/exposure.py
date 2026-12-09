"""Actual shutter times, linearity, bookend drift, and flicker jitter (Step 8)."""

from __future__ import annotations

import numpy as np


def estimate_times(stack: np.ndarray, nominal_s: np.ndarray) -> np.ndarray:
    """Relative exposure times from overlap ratios, anchored at the 1 s frame."""
    raise NotImplementedError("hdr.exposure.estimate_times")


def linearity_patches(
    stack: np.ndarray, times_s: np.ndarray, patches: list[tuple[int, int, int, int]]
) -> dict:
    """Patch means vs time, origin and free-intercept fits, fractional residuals."""
    raise NotImplementedError("hdr.exposure.linearity_patches")


def bookend_drift(first: np.ndarray, last: np.ndarray) -> float:
    """Bookend ratio minus 1 over a large unclipped region."""
    raise NotImplementedError("hdr.exposure.bookend_drift")


def stack_jitter(stack: np.ndarray) -> float:
    """Frame-to-frame mean jitter after subtracting the photon-noise contribution."""
    raise NotImplementedError("hdr.exposure.stack_jitter")
