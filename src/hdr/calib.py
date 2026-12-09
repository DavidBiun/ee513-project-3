"""Empirical saturation and the defect / hot-pixel mask (Step 6)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def empirical_saturation(mosaic: np.ndarray) -> dict[str, float]:
    """Per-channel pile-up near the top of the histogram. Writes nothing."""
    raise NotImplementedError("hdr.calib.empirical_saturation")


def defect_mask(darks: list[np.ndarray] | None, threshold_dn: float = 32.0) -> np.ndarray:
    """Project 1 defect map, or hot pixels in lens-cap darks above ``threshold_dn``."""
    raise NotImplementedError("hdr.calib.defect_mask")


def save_saturation(path: Path, levels: dict[str, float]) -> None:
    """Write ``validation/saturation.json``."""
    raise NotImplementedError("hdr.calib.save_saturation")
