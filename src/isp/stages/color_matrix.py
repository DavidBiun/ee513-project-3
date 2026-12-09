# Vendored from project_2/src/isp/stages/color_matrix.py (course repo 6355499).
"""Color correction with the Project 1 measured matrix."""

from __future__ import annotations

import numpy as np


def apply_ccm(rgb: np.ndarray, ccm: np.ndarray) -> np.ndarray:
    """Apply a 3x3 matrix as out = rgb @ ccm.T, clipped to [0, 1].

    Pass the linear-sRGB CCM from Calibration.ccm_linear_srgb so the result is
    display-linear RGB ready for the tone curve.
    """
    m = np.asarray(ccm, dtype=float)
    return np.clip(np.asarray(rgb, dtype=float) @ m.T, 0.0, 1.0)
