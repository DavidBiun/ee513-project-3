# Vendored from project_2/src/isp/stages/defective.py (course repo 6355499).
"""Defective (hot / stuck) pixel correction from a dark-frame mask."""

from __future__ import annotations

import numpy as np


def correct_defective(mosaic: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Replace masked sites with the mean of same-color Bayer neighbors.

    Operates in whatever units `mosaic` is in (DN or [0, 1]). If mask is None or
    empty, returns a copy unchanged.
    """
    if mask is None or not np.any(mask):
        return np.asarray(mosaic, dtype=float).copy()

    out = np.asarray(mosaic, dtype=float).copy()
    if mask.shape != out.shape:
        h = min(mask.shape[0], out.shape[0]) // 2 * 2
        w = min(mask.shape[1], out.shape[1]) // 2 * 2
        mask = mask[:h, :w]
        out = out[:h, :w]

    bad = np.argwhere(mask)
    for r, c in bad:
        vals = []
        for dr, dc in ((-2, 0), (2, 0), (0, -2), (0, 2)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < out.shape[0] and 0 <= cc < out.shape[1] and not mask[rr, cc]:
                vals.append(out[rr, cc])
        if vals:
            out[r, c] = float(np.mean(vals))
        else:
            # Fall back to any immediate neighbor if the 2-step neighborhood is empty.
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < out.shape[0] and 0 <= cc < out.shape[1] and not mask[rr, cc]:
                    vals.append(out[rr, cc])
            if vals:
                out[r, c] = float(np.mean(vals))
    return out
