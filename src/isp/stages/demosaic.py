# Vendored from project_2/src/isp/stages/demosaic.py (course repo 6355499).
"""Demosaic wrappers around the shared imaging.demosaic implementations."""

from __future__ import annotations

import numpy as np

from imaging import demosaic as _dm


def demosaic_bilinear(mosaic: np.ndarray) -> np.ndarray:
    """Bilinear demosaic of an RGGB mosaic -> (H, W, 3) float."""
    return _dm.bilinear(mosaic)


def demosaic_mhc(mosaic: np.ndarray) -> np.ndarray:
    """Malvar, He and Cutler demosaic of an RGGB mosaic -> (H, W, 3) float."""
    return _dm.mhc(mosaic)


DEMOSAICERS = {
    "bilinear": demosaic_bilinear,
    "mhc": demosaic_mhc,
}
