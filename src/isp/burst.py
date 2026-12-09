# Vendored from project_2/src/isp/burst.py (course repo 6355499).
"""Burst loading, alignment, and averaging for Project 2 ground truth."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from isp.io import load_rggb
from imaging.raw import list_nefs


def load_burst_mosaics(folder: str | Path) -> tuple[np.ndarray, list[Path]]:
    """Stack RGGB-aligned mosaics from every NEF in `folder`. Shape (N, H, W)."""
    paths = list_nefs(Path(folder))
    if not paths:
        raise FileNotFoundError(f"no .NEF files in {folder}")

    frames = []
    shape = None
    for path in paths:
        mosaic, _ = load_rggb(path)
        if shape is None:
            shape = mosaic.shape
        h = min(shape[0], mosaic.shape[0]) // 2 * 2
        w = min(shape[1], mosaic.shape[1]) // 2 * 2
        shape = (h, w)
        frames.append(mosaic[:h, :w].astype(np.float64))

    # Re-trim earlier frames if a later one was smaller (unlikely).
    h, w = shape
    stack = np.stack([f[:h, :w] for f in frames], axis=0)
    return stack, paths


def align_mosaic_stack(stack: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Align each mosaic to frame 0 via phase correlation on the Gr plane.

    Returns (aligned_stack, shifts) with shifts as (N, 2) mosaic-pixel (dx, dy).
    """
    import cv2

    n, h, w = stack.shape
    # Gr sites: green on the red row of an RGGB mosaic.
    green = stack[:, 0::2, 1::2]
    _, gh, gw = green.shape
    ref = green[0].astype(np.float64)
    window = cv2.createHanningWindow((gw, gh), cv2.CV_64F)

    aligned = np.empty_like(stack)
    aligned[0] = stack[0]
    shifts = np.zeros((n, 2), dtype=np.float64)

    for i in range(1, n):
        src = green[i].astype(np.float64)
        (dx_g, dy_g), _response = cv2.phaseCorrelate(ref, src, window)
        # Green plane is half-res; map the shift back to mosaic pixels.
        dx, dy = 2.0 * dx_g, 2.0 * dy_g
        M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float64)
        aligned[i] = cv2.warpAffine(
            stack[i],
            M,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
        shifts[i] = (dx, dy)

    return aligned, shifts


def average_burst(folder: str | Path) -> dict:
    """Load, align, and average a burst. Returns mosaics in DN plus shift stats."""
    stack, paths = load_burst_mosaics(folder)
    aligned, shifts = align_mosaic_stack(stack)
    mean = aligned.mean(axis=0)
    mags = np.hypot(shifts[:, 0], shifts[:, 1])
    return {
        "paths": paths,
        "stack": stack,
        "aligned": aligned,
        "mean": mean,
        "shifts": shifts,
        "median_shift_px": float(np.median(mags[1:])) if len(mags) > 1 else 0.0,
        "max_shift_px": float(np.max(mags[1:])) if len(mags) > 1 else 0.0,
        "n_frames": int(aligned.shape[0]),
    }


def residual_noise_dn(
    aligned: np.ndarray,
    black: float,
    white: float,
    *,
    pair: tuple[int, int] = (0, 1),
) -> dict:
    """Estimate single-frame and burst-average residual noise on Gr sites.

    Single-frame sigma from the difference of two aligned frames / sqrt(2).
    Average residual is that sigma / sqrt(N), the noise left in the mean.
    Reported in DN (not normalized).
    """
    i, j = pair
    a = aligned[i, 0::2, 1::2].astype(np.float64)
    b = aligned[j, 0::2, 1::2].astype(np.float64)
    diff = (a - b) / np.sqrt(2.0)
    # Robust and plain estimates in normalized units, then scale back to DN.
    span = white - black
    diff_norm = diff / span
    sigma_norm = float(diff_norm.std())
    mad_norm = float(np.median(np.abs(diff_norm - np.median(diff_norm))) / 0.6745)
    n = aligned.shape[0]
    sigma_dn = sigma_norm * span
    residual_dn = sigma_dn / np.sqrt(n)
    return {
        "sigma_single_dn": sigma_dn,
        "sigma_single_mad_dn": mad_norm * span,
        "residual_in_mean_dn": residual_dn,
        "residual_in_mean_mad_dn": (mad_norm * span) / np.sqrt(n),
        "n_frames": n,
        "span_dn": span,
    }


def quarter_rgb(mosaic: np.ndarray) -> np.ndarray:
    """2x2 block -> one RGB pixel: R, mean(G), B. No interpolation."""
    m = np.asarray(mosaic, dtype=float)
    return np.stack(
        [
            m[0::2, 0::2],
            0.5 * (m[0::2, 1::2] + m[1::2, 0::2]),
            m[1::2, 1::2],
        ],
        axis=-1,
    )


def remosaic_rggb(rgb: np.ndarray) -> np.ndarray:
    """RGGB mosaic from a full-color image (measured sites only)."""
    rgb = np.asarray(rgb, dtype=float)
    h, w = rgb.shape[:2]
    h, w = h - h % 2, w - w % 2
    rgb = rgb[:h, :w]
    mosaic = np.empty((h, w), dtype=float)
    mosaic[0::2, 0::2] = rgb[0::2, 0::2, 0]
    mosaic[0::2, 1::2] = rgb[0::2, 1::2, 1]
    mosaic[1::2, 0::2] = rgb[1::2, 0::2, 1]
    mosaic[1::2, 1::2] = rgb[1::2, 1::2, 2]
    return mosaic
