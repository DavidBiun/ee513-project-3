# Vendored from project_2/src/isp/stages/sharpen.py (course repo 6355499).
"""Unsharp masking after the tone curve."""

from __future__ import annotations

import cv2
import numpy as np


def unsharp_mask(
    rgb: np.ndarray,
    *,
    amount: float = 0.6,
    sigma: float = 1.2,
) -> np.ndarray:
    """out = x + amount * (x - blur(x)). amount=0 leaves the image unchanged."""
    x = np.asarray(rgb, dtype=np.float32)
    if amount == 0:
        return x.astype(float)
    blur = cv2.GaussianBlur(x, ksize=(0, 0), sigmaX=sigma, sigmaY=sigma)
    return np.clip((x + amount * (x - blur)).astype(float), 0.0, 1.0)
