# Vendored from project_2/src/isp/stages/tone.py (course repo 6355499).
"""Tone curve: linear light -> display-referred values."""

from __future__ import annotations

import numpy as np

from imaging.psu import linear_to_srgb


def tone_srgb(rgb: np.ndarray) -> np.ndarray:
    """Standard sRGB opto-electronic transfer function."""
    return np.clip(linear_to_srgb(rgb), 0.0, 1.0)


def tone_contrast(rgb: np.ndarray, contrast: float = 1.15) -> np.ndarray:
    """sRGB encode, then a mild midtone contrast pivot at 0.5."""
    encoded = tone_srgb(rgb)
    return np.clip(0.5 + contrast * (encoded - 0.5), 0.0, 1.0)


TONEMAPS = {
    "srgb": tone_srgb,
    "contrast": tone_contrast,
    "none": lambda rgb, **_: np.clip(np.asarray(rgb, dtype=float), 0.0, 1.0),
}
