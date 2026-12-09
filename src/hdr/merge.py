"""Radiance merges on the aligned mosaic (Steps 10-12).

    M = sum_i w_i * (x_i / t_i) / sum_i w_i

Methods: B1 single metered frame, B2 per-patch oracle, B3 equal weights,
M1 hat weights with per-channel clipping, M2 hat weights with joint clipping,
M3 noise-optimal weights with joint clipping, M3e the same with EXIF times.
"""

from __future__ import annotations

import numpy as np


def merge_single(x: np.ndarray, t: np.ndarray, index: int) -> np.ndarray:
    """B1: one frame, ``x[index] / t[index]``."""
    raise NotImplementedError("hdr.merge.merge_single")


def merge_equal(x: np.ndarray, t: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """B3: weight 1 where ``lo <= x <= hi``, else 0."""
    raise NotImplementedError("hdr.merge.merge_equal")


def merge_hat(x: np.ndarray, t: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """M1: triangular hat, clipping tested per site."""
    raise NotImplementedError("hdr.merge.merge_hat")


def joint_clip_mask(x: np.ndarray, hi: float) -> np.ndarray:
    """Per-frame 2x2 block is clipped if any site is at or above ``hi``. Dilate by one block."""
    raise NotImplementedError("hdr.merge.joint_clip_mask")


def merge_hat_joint(
    x: np.ndarray, t: np.ndarray, lo: float, hi: float
) -> np.ndarray:
    """M2: hat weights with joint cross-channel clipping."""
    raise NotImplementedError("hdr.merge.merge_hat_joint")


def merge_optimal(
    x: np.ndarray,
    t: np.ndarray,
    phi0: np.ndarray,
    k: float,
    sr2: float,
    lo: float,
    hi_mask: np.ndarray,
    defect: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """M3: inverse-variance weights. Returns radiance and predicted variance."""
    raise NotImplementedError("hdr.merge.merge_optimal")
