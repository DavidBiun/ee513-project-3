"""Global Reinhard and local Durand-Dorsey tone maps, then sRGB (Step 15)."""

from __future__ import annotations

import numpy as np


def reinhard(rgb: np.ndarray, key: float = 0.18) -> np.ndarray:
    """Extended Reinhard on luminance. Output is display-encoded and in ``[0, 1]``."""
    raise NotImplementedError("hdr.tonemap.reinhard")


def durand(rgb: np.ndarray, sigma_r: float = 0.4) -> np.ndarray:
    """Durand-Dorsey base/detail on log luminance. Bilateral runs at reduced resolution."""
    raise NotImplementedError("hdr.tonemap.durand")


def srgb_encode(rgb: np.ndarray) -> np.ndarray:
    """Gamut clip and sRGB encoding."""
    raise NotImplementedError("hdr.tonemap.srgb_encode")
