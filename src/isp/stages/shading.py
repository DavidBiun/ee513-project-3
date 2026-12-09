# Vendored from project_2/src/isp/stages/shading.py (course repo 6355499).
"""Per-Bayer-channel lens shading correction.

Gain map comes from Project 1 ``incandescent_ref.NEF`` only (see
``isp.calibration.FLAT_PATHS``): LED had a non-optical edge shadow; fluorescent
had lamp unevenness.
"""

from __future__ import annotations

import numpy as np


def apply_shading(mosaic: np.ndarray, shading: np.ndarray | None) -> np.ndarray:
    """Divide each Bayer site by the matching flat-field gain (center == 1).

    Applying one gray map to all channels would leave a color cast toward the
    corners; the Project 1 flats are kept per site for that reason.
    """
    if shading is None:
        return np.asarray(mosaic, dtype=float).copy()

    x = np.asarray(mosaic, dtype=float)
    g = np.asarray(shading, dtype=float)
    h = min(x.shape[0], g.shape[0]) // 2 * 2
    w = min(x.shape[1], g.shape[1]) // 2 * 2
    return x[:h, :w] / np.maximum(g[:h, :w], 1e-6)
