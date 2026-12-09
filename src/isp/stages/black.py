# Vendored from project_2/src/isp/stages/black.py (course repo 6355499).
"""Black-level subtraction and saturation normalization to [0, 1]."""

from __future__ import annotations

import numpy as np


def apply_black_level(
    raw: np.ndarray,
    black: float,
    white: float,
    *,
    subtract_black: bool = True,
) -> np.ndarray:
    """Raw DN -> linear [0, 1].

    subtract_black=False divides by white alone (ablation of the black-level stage).
    """
    x = raw.astype(np.float64)
    if subtract_black:
        return np.clip((x - black) / (white - black), 0.0, 1.0)
    return np.clip(x / white, 0.0, 1.0)
