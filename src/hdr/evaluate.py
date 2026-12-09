"""Reference radiance, e(p), SNR curve, and dynamic range (Steps 13 and 1.6)."""

from __future__ import annotations

import numpy as np


def reference_radiance(stack: np.ndarray, t_ref: float) -> np.ndarray:
    """``R = mean(stack) / t_ref`` in DN/s."""
    raise NotImplementedError("hdr.evaluate.reference_radiance")


def relative_rms(
    merged: np.ndarray, reference: np.ndarray, reference_var: np.ndarray
) -> float:
    """Noise-corrected relative RMS error of one patch."""
    raise NotImplementedError("hdr.evaluate.relative_rms")


def snr_curve(merged: np.ndarray, reference: np.ndarray) -> dict:
    """SNR versus reference radiance, pixels binned by radiance."""
    raise NotImplementedError("hdr.evaluate.snr_curve")


def dynamic_range_stops(snr_at: np.ndarray, radiance: np.ndarray) -> dict[str, float]:
    """Stops from SNR = 1 and SNR = 10 up to the shortest unclipped radiance."""
    raise NotImplementedError("hdr.evaluate.dynamic_range_stops")
