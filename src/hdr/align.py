"""Per-frame alignment to one session target, plus a blur check (Step 7).

Every frame of every role is measured directly against one target, the mean
radiance of a few long, steady frames. Frames are never chained: chaining
adds the small error of each adjacent pair like a random walk. All roles
(brackets A and B, reference stacks, moving bracket) therefore share one
coordinate frame, which the pixel-by-pixel evaluation needs.

The shift is measured on the Gr plane in log DN, tile by tile, on tiles that
are bright enough to beat the noise and unclipped at that frame's exposure.
The median over tiles is the shift; the spread between tiles is the quality.
A large spread means the frame is not a rigid translation of the target
(blur, motion, or too little signal). The same tiles give a sharpness score,
compared between frames of the same exposure to flag vibration blur.

Warping is per color plane, so neighbouring Bayer sites are never mixed, and
is skipped below 0.1 px.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from skimage.registration import phase_cross_correlation

# Gr sites saturate at 16199 DN on this body (Step 6).
GR_SATURATION_DN = 16199.0
HI_FRACTION = 0.7          # tiles must stay below this fraction of Gr saturation
MIN_TILE_DN = 50.0         # tile mean at this frame's exposure, so signal beats read noise
TILE_PX = 192              # Gr-plane tile size
MAX_TILES = 8              # most textured qualifying tiles used per frame
MIN_TILES = 3              # fewer qualifying tiles: shift not trusted
MAX_SPREAD_PX = 1.0        # tile-to-tile IQR (mosaic px) above this: shift not trusted
SKIP_PX = 0.1              # do not warp below this
UPSAMPLE = 50              # sub-pixel resolution: 1/50 Gr px = 0.04 mosaic px
BLUR_RATIO = 0.93          # sharpness below this fraction of its exposure group: blurred

# (row, col) of R, Gr, Gb, B inside an RGGB cell.
_PLANES = ((0, 0), (0, 1), (1, 0), (1, 1))


def gr_plane(mosaic: np.ndarray) -> np.ndarray:
    """The Gr sites of an RGGB mosaic as float64 (quarter resolution)."""
    return np.ascontiguousarray(mosaic[0::2, 1::2], dtype=np.float64)


def make_target(planes: list[np.ndarray], times_s: list[float]) -> np.ndarray:
    """Mean Gr radiance (DN/s) of the target frames."""
    if not planes or len(planes) != len(times_s):
        raise ValueError("need one exposure time per target plane")
    return np.mean([p / float(t) for p, t in zip(planes, times_s)], axis=0)


def tile_grid(shape: tuple[int, int], size: int = TILE_PX) -> list[tuple[int, int, int, int]]:
    """Non-overlapping tiles ``(y0, y1, x0, x1)``; one tile if the plane is small."""
    height, width = shape
    ny, nx = max(1, height // size), max(1, width // size)
    th, tw = height // ny, width // nx
    return [(i * th, (i + 1) * th, j * tw, (j + 1) * tw) for i in range(ny) for j in range(nx)]


def pick_tiles(
    target: np.ndarray,
    t_s: float,
    *,
    min_dn: float = MIN_TILE_DN,
    hi_dn: float | None = None,
    max_tiles: int = MAX_TILES,
) -> list[tuple[int, int, int, int]]:
    """Most textured tiles that are bright and unclipped at exposure ``t_s``."""
    if hi_dn is None:
        hi_dn = HI_FRACTION * GR_SATURATION_DN
    scored = []
    for y0, y1, x0, x1 in tile_grid(target.shape):
        expected = target[y0:y1, x0:x1] * t_s
        if expected.mean() < min_dn or np.percentile(expected, 99) >= hi_dn:
            continue
        logt = np.log(np.maximum(expected, 1.0))
        texture = float(np.abs(cv2.Laplacian(logt, cv2.CV_64F)).mean())
        scored.append((texture, (y0, y1, x0, x1)))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [tile for _score, tile in scored[:max_tiles]]


def measure_frame(
    plane: np.ndarray,
    t_s: float,
    target: np.ndarray,
    *,
    tiles: list[tuple[int, int, int, int]] | None = None,
) -> dict[str, Any]:
    """Shift to apply to this frame (mosaic px) so it matches the target, with quality.

    Returns ``dx, dy`` (the warp translation, see :func:`warp_mosaic`), ``spread``
    (largest tile IQR of dx or dy, mosaic px), ``n_tiles``, ``trusted``, and the
    sharpness terms ``sharp_x, sharp_y`` (mean squared gradient over mean squared
    level, on the same tiles).
    """
    if plane.shape != target.shape:
        raise ValueError(f"plane {plane.shape} != target {target.shape}")
    if tiles is None:
        tiles = pick_tiles(target, t_s)
    n_grid = len(tile_grid(target.shape))
    shifts, sharp = [], []
    for y0, y1, x0, x1 in tiles:
        ref = np.log(np.maximum(target[y0:y1, x0:x1] * t_s, 1.0))
        tile = plane[y0:y1, x0:x1]
        mov = np.log(np.maximum(tile, 1.0))
        # scikit-image returns the shift that registers mov onto ref (content moves by +s),
        # which is the warpAffine translation of warp_mosaic. Upsampled cross-correlation:
        # cv2.phaseCorrelate's 5x5 centroid underestimates shifts on broad peaks.
        shift, _err, _phase = phase_cross_correlation(
            ref, mov, upsample_factor=UPSAMPLE, normalization="phase"
        )
        shifts.append((2.0 * float(shift[1]), 2.0 * float(shift[0])))
        gy, gx = np.gradient(tile)
        level = max(float(tile.mean()), 1e-9) ** 2
        sharp.append((float(np.mean(gx * gx)) / level, float(np.mean(gy * gy)) / level))
    n = len(shifts)
    if n == 0:
        return {"dx": 0.0, "dy": 0.0, "spread": None, "n_tiles": 0, "trusted": False,
                "sharp_x": None, "sharp_y": None}
    s = np.asarray(shifts)
    dx, dy = float(np.median(s[:, 0])), float(np.median(s[:, 1]))
    if n > 1:
        iqr = np.subtract(*np.percentile(s, [75, 25], axis=0))
        spread = float(np.max(iqr))
    else:
        spread = 0.0
    trusted = n >= min(MIN_TILES, n_grid) and spread <= MAX_SPREAD_PX
    sx, sy = np.mean(sharp, axis=0)
    return {"dx": dx, "dy": dy, "spread": spread, "n_tiles": n, "trusted": bool(trusted),
            "sharp_x": float(sx), "sharp_y": float(sy)}


def flag_blur(records: list[dict[str, Any]], ratio: float = BLUR_RATIO) -> list[dict[str, Any]]:
    """Compare sharpness within each exposure group; add ``sharp_ratio`` and ``blurred``.

    Each record needs ``nominal_t``, ``sharp_x``, ``sharp_y``. The group reference is the
    median for three or more frames and the maximum for two (blur only lowers sharpness).
    Records with no sharpness, or alone at their exposure, are not judged.
    """
    groups: dict[float, list[dict[str, Any]]] = {}
    for rec in records:
        if rec.get("sharp_x") is None:
            rec["sharp_ratio"], rec["blurred"] = None, False
            continue
        groups.setdefault(round(float(rec["nominal_t"]), 6), []).append(rec)
    for group in groups.values():
        scores = [r["sharp_x"] + r["sharp_y"] for r in group]
        if len(group) < 2:
            for r in group:
                r["sharp_ratio"], r["blurred"] = None, False
            continue
        ref = float(np.median(scores)) if len(group) >= 3 else float(np.max(scores))
        for r, score in zip(group, scores):
            r["sharp_ratio"] = score / ref
            r["blurred"] = bool(score / ref < ratio)
    return records


def align_bracket(
    stack: np.ndarray,
    times_s: np.ndarray,
    *,
    target: np.ndarray | None = None,
    skip_px: float = SKIP_PX,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Align each frame of an in-memory stack directly to ``target``.

    ``target`` is a Gr radiance map (DN/s). Without one, the middle frame's radiance
    is used, which makes its own shift zero. Untrusted shifts are not applied (0, 0).
    Returns the aligned stack and the applied ``(dx, dy)`` per frame.
    """
    stack = np.asarray(stack)
    if stack.ndim != 3 or stack.shape[1] % 2 or stack.shape[2] % 2:
        raise ValueError(f"stack must be (N, H, W) with even H, W, got {stack.shape}")
    times = np.asarray(times_s, dtype=np.float64).reshape(-1)
    if times.shape != (stack.shape[0],) or np.any(~np.isfinite(times) | (times <= 0)):
        raise ValueError("times_s must be one positive time per frame")
    planes = [gr_plane(m) for m in stack]
    if target is None:
        mid = stack.shape[0] // 2
        target = make_target([planes[mid]], [times[mid]])
    applied = []
    for plane, t in zip(planes, times):
        rec = measure_frame(plane, float(t), target)
        applied.append((rec["dx"], rec["dy"]) if rec["trusted"] else (0.0, 0.0))
    return apply_shifts(stack, applied, skip_px=skip_px), applied


def apply_shifts(
    stack: np.ndarray, shifts: list[tuple[float, float]], *, skip_px: float = SKIP_PX
) -> np.ndarray:
    """Warp each frame per plane by its ``(dx, dy)``; return the input when nothing reaches ``skip_px``."""
    shifts = [(float(dx), float(dy)) for dx, dy in shifts]
    if all(np.hypot(dx, dy) < skip_px for dx, dy in shifts):
        return stack
    out = np.empty_like(stack)
    for i, (dx, dy) in enumerate(shifts):
        out[i] = stack[i] if np.hypot(dx, dy) < skip_px else warp_mosaic(stack[i], dx, dy)
    return out


def load_alignment(path: Path | str) -> dict[str, dict[str, Any]]:
    """Per-file records from ``validation/alignment.json`` (file name -> record)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {rec["file"]: rec for role in data["roles"].values() for rec in role["frames"]}


def shifts_for(files: list[str], alignment: dict[str, dict[str, Any]]) -> list[tuple[float, float]]:
    """Recorded shifts for ``files``; untrusted or missing frames get (0, 0)."""
    out = []
    for name in files:
        rec = alignment.get(Path(name).name)
        out.append((rec["dx"], rec["dy"]) if rec and rec["trusted"] else (0.0, 0.0))
    return out


def warp_mosaic(
    mosaic: np.ndarray,
    dx: float,
    dy: float,
    *,
    border_mode: int = cv2.BORDER_REFLECT,
) -> np.ndarray:
    """Translate an RGGB mosaic by ``(dx, dy)`` mosaic pixels, one plane at a time.

    A mosaic-pixel shift of ``(dx, dy)`` is ``(dx/2, dy/2)`` on each quarter-resolution
    plane, so neighbouring color sites are never mixed. ``(dx, dy)`` is the warpAffine
    translation: ``out(x) = in(x - dx)``, so the image content moves toward larger
    coordinates by ``(dx, dy)``.
    """
    out = np.empty_like(mosaic)
    matrix = np.array([[1.0, 0.0, dx / 2.0], [0.0, 1.0, dy / 2.0]], dtype=np.float64)
    for row, col in _PLANES:
        plane = mosaic[row::2, col::2]
        height, width = plane.shape
        out[row::2, col::2] = cv2.warpAffine(
            plane, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=border_mode
        )
    return out
