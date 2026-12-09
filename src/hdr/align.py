"""Per-color-plane alignment (Step 7).

Project 2's ``align_mosaic_stack`` warps the full Bayer mosaic. This module
warps each plane separately, or skips the warp when every shift is under 0.1 px.
"""

from __future__ import annotations

import numpy as np


def align_bracket(
    stack: np.ndarray, times_s: np.ndarray
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Align each frame to the middle frame.

    Returns the aligned stack and ``(dx, dy)`` in mosaic pixels, chained
    through adjacent exposures.
    """
    raise NotImplementedError("hdr.align.align_bracket")
