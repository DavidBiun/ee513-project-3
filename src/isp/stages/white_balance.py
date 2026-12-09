# Vendored from project_2/src/isp/stages/white_balance.py (course repo 6355499).
"""White balance on the Bayer mosaic, before demosaicing."""

from __future__ import annotations

import numpy as np


def white_balance_mosaic(
    mosaic: np.ndarray,
    gains: tuple[float, float, float] | list[float] | np.ndarray,
) -> np.ndarray:
    """Per-site (R, G, B) gains on an RGGB mosaic, clipped to [0, 1].

    White balance belongs before demosaicing: the interpolator borrows across
    channels, and those borrowed samples should already be on a common white.
    """
    g = np.asarray(gains, dtype=float).reshape(3)
    x = np.asarray(mosaic, dtype=float).copy()
    x[0::2, 0::2] *= g[0]
    x[0::2, 1::2] *= g[1]
    x[1::2, 0::2] *= g[1]
    x[1::2, 1::2] *= g[2]
    return np.clip(x, 0.0, 1.0)


def white_balance_rgb(
    rgb: np.ndarray,
    gains: tuple[float, float, float] | list[float] | np.ndarray,
) -> np.ndarray:
    """Same gains after demosaic — used only for the order-ablation experiment."""
    g = np.asarray(gains, dtype=float).reshape(3)
    return np.clip(np.asarray(rgb, dtype=float) * g, 0.0, 1.0)
