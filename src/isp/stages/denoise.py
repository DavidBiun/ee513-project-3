# Vendored from project_2/src/isp/stages/denoise.py (course repo 6355499).
"""Classical edge-aware denoisers operating on linear RGB in [0, 1]."""

from __future__ import annotations

import cv2
import numpy as np


def denoise_bilateral(
    rgb: np.ndarray,
    *,
    sigma_spatial: float = 2.0,
    sigma_range: float = 0.05,
    diameter: int = 0,
) -> np.ndarray:
    """Per-channel bilateral filter (OpenCV). Default classical method for Part A."""
    x = np.asarray(rgb, dtype=np.float32)
    out = np.empty_like(x)
    for c in range(x.shape[2]):
        out[..., c] = cv2.bilateralFilter(
            x[..., c], d=diameter, sigmaColor=sigma_range, sigmaSpace=sigma_spatial,
        )
    return np.clip(out.astype(float), 0.0, 1.0)


def denoise_guided(
    rgb: np.ndarray,
    *,
    radius: int = 4,
    eps: float = 1e-3,
) -> np.ndarray:
    """Self-guided filter via OpenCV ximgproc when available; else bilateral fallback."""
    x = np.asarray(rgb, dtype=np.float32)
    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "guidedFilter"):
        guide = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
        out = cv2.ximgproc.guidedFilter(guide=guide, src=x, radius=radius, eps=eps)
        return np.clip(out.astype(float), 0.0, 1.0)
    return denoise_bilateral(rgb)


def denoise_nlm(
    rgb: np.ndarray,
    *,
    h: float = 0.04,
    template_window: int = 7,
    search_window: int = 21,
) -> np.ndarray:
    """Non-local means on float images scaled to 8-bit for OpenCV, then rescaled."""
    x = np.clip(np.asarray(rgb, dtype=float), 0.0, 1.0)
    u8 = np.round(x * 255.0).astype(np.uint8)
    # OpenCV expects h in 0-255 units for 8-bit input.
    out = cv2.fastNlMeansDenoisingColored(
        u8,
        None,
        h=float(h * 255.0),
        hColor=float(h * 255.0),
        templateWindowSize=template_window,
        searchWindowSize=search_window,
    )
    return out.astype(float) / 255.0


DENOISERS = {
    "none": lambda rgb, **_: np.asarray(rgb, dtype=float).copy(),
    "bilateral": denoise_bilateral,
    "guided": denoise_guided,
    "nlm": denoise_nlm,
}
