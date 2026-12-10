"""Actual shutter times, linearity, bookend drift, and flicker jitter (Step 8)."""

from __future__ import annotations

from typing import Any

import numpy as np

from hdr.calib import CHANNELS

# Patch means below this are biased by the clipped black floor (section 1.7).
LO_DN = 20.0
HI_FRACTION = 0.7
# Project 1 noise model at ISO 100: Var[x] = K*mean + read_var (DN). Only relative
# weights matter here, because standard errors are scaled by the actual scatter.
GAIN_DN_PER_E = 0.4423
READ_VAR_DN2 = 1.01
# Patch means below this split are "dark" for the level check in diagnose_residuals.
DARK_SPLIT_DN = 60.0
# Measured pile-up (Step 6). Callers should pass the saturation.json levels.
DEFAULT_SATURATION = {"R": 16383.0, "Gr": 16199.0, "Gb": 16199.0, "B": 16383.0}


def estimate_times(stack: np.ndarray, nominal_s: np.ndarray) -> np.ndarray:
    """Relative exposure times from overlap ratios, anchored at the 1 s frame."""
    raise NotImplementedError("hdr.exposure.estimate_times")


def choose_patches(
    stack: np.ndarray,
    times_s: np.ndarray,
    saturation: dict[str, float] | None = None,
    defect: np.ndarray | None = None,
    *,
    n_patches: int = 8,
    mosaic_size: int = 128,
    lo_dn: float = LO_DN,
    hi_fraction: float = HI_FRACTION,
    min_frames: int = 3,
    max_cv: float = 0.25,
) -> dict[str, list[list[int]]]:
    """Eight or more mosaic boxes per color plane, from shadow to highlight.

    A tile qualifies on a plane when at least ``min_frames`` exposures have a
    mean inside ``(lo_dn, hi_fraction * S)`` and the best-exposed frame is
    spatially even (std/mean ≤ ``max_cv``). A lamp edge fails that test: part
    of the tile clips and the mean no longer tracks shutter time. The kept
    tiles are evenly spaced in log radiance. Boxes are ``[y0, x0, y1, x1]``
    in mosaic pixels.
    """
    stack = np.asarray(stack)
    times = _times(times_s, stack.shape[0])
    levels = _levels(saturation)
    if mosaic_size % 2:
        raise ValueError("mosaic_size must be even so each box holds whole Bayer cells")
    block = mosaic_size // 2
    chosen: dict[str, list[list[int]]] = {}
    for name, (row, col) in CHANNELS.items():
        plane = stack[:, row::2, col::2]
        bad = None if defect is None else np.asarray(defect[row::2, col::2], dtype=bool)
        means, stds = _block_stats(plane, bad, block)
        hi = hi_fraction * levels[name]
        in_range = (means > lo_dn) & (means < hi)
        n_ok = in_range.sum(axis=0)
        usable = n_ok >= min_frames
        radiance = np.full(means.shape[1:], np.nan)
        # Radiance from the exposure whose mean sits nearest the middle of the window.
        target = np.sqrt(lo_dn * hi)
        for index in np.argwhere(usable):
            iy, ix = int(index[0]), int(index[1])
            ok = np.flatnonzero(in_range[:, iy, ix])
            nearest = ok[int(np.argmin(np.abs(means[ok, iy, ix] - target)))]
            if stds[nearest, iy, ix] > max_cv * means[nearest, iy, ix]:
                usable[iy, ix] = False
                continue
            radiance[iy, ix] = means[nearest, iy, ix] / times[nearest]
        flat = np.flatnonzero(usable.ravel())
        if flat.size < n_patches:
            raise ValueError(
                f"{name}: {flat.size} tiles have {min_frames} in-range frames, "
                f"need {n_patches}. The bracket does not cover this plane."
            )
        order = flat[np.argsort(radiance.ravel()[flat])]
        pick = order[np.linspace(0, order.size - 1, n_patches).round().astype(int)]
        boxes = []
        width = means.shape[2]
        for item in pick:
            iy, ix = divmod(int(item), width)
            boxes.append(
                [iy * mosaic_size, ix * mosaic_size, (iy + 1) * mosaic_size, (ix + 1) * mosaic_size]
            )
        chosen[name] = boxes
    return chosen


def linearity_patches(
    stack: np.ndarray,
    times_s: np.ndarray,
    patches: list[tuple[int, int, int, int]] | dict[str, list],
    saturation: dict[str, float] | None = None,
    defect: np.ndarray | None = None,
    *,
    lo_dn: float = LO_DN,
    hi_fraction: float = HI_FRACTION,
) -> dict[str, Any]:
    """Patch means vs time, origin and free-intercept fits, fractional residuals.

    A frame contributes to a patch only where ``lo_dn < mean < hi_fraction * S``
    on that color plane. Both fits are weighted by the inverse noise variance
    ``1 / (K*mean + read_var)``: shot noise grows with the signal, so an unweighted
    fit lets the brightest (longest) frame dominate. Standard errors are scaled by the
    actual weighted scatter, because timing error, not pixel noise, sets it here.
    The fractional residual is ``(mean - slope * t) / (slope * t)`` from the
    through-origin fit: a pattern shared by every patch is shutter-time error, and a
    pattern that depends on the patch brightness is sensor nonlinearity.
    """
    stack = np.asarray(stack)
    times = _times(times_s, stack.shape[0])
    levels = _levels(saturation)
    by_channel = _as_channel_patches(patches)
    channels: dict[str, Any] = {}
    for name, (row, col) in CHANNELS.items():
        if name not in by_channel:
            continue
        plane = stack[:, row::2, col::2]
        bad = None if defect is None else np.asarray(defect[row::2, col::2], dtype=bool)
        hi = hi_fraction * levels[name]
        fitted = []
        for box in by_channel[name]:
            y0, x0, y1, x1 = (int(v) for v in box)
            means = np.array(
                [_region_mean(plane[i], bad, y0 // 2, x0 // 2, y1 // 2, x1 // 2) for i in range(stack.shape[0])]
            )
            keep = (means > lo_dn) & (means < hi)
            fitted.append(
                _fit_patch([y0, x0, y1, x1], times[keep], means[keep], levels[name])
            )
        channels[name] = fitted
    result = {
        "lo_dn": float(lo_dn),
        "hi_fraction": float(hi_fraction),
        "saturation": levels,
        "channels": channels,
    }
    result["diagnosis"] = diagnose_residuals(result)
    return result


def diagnose_residuals(result: dict[str, Any]) -> dict[str, Any]:
    """Split fractional residuals into a shared time pattern and a level pattern.

    ``shared_rms`` is the rms of the per-time mean residual (shutter-shaped).
    ``within_rms`` is what remains between patches at the same time (level-shaped
    if it correlates with patch brightness).
    """
    rows = []
    for name, patches in result["channels"].items():
        for patch in patches:
            slope = patch.get("origin_slope")
            if slope is None or patch["n"] < 2:
                continue
            for t, frac, mean in zip(patch["times"], patch["fractional_residual"], patch["means"]):
                rows.append((float(t), float(frac), float(slope), name, float(mean)))
    if not rows:
        return {"n_points": 0, "shared_rms": None, "within_rms": None, "level_correlation": None}
    times = np.array([r[0] for r in rows])
    frac = np.array([r[1] for r in rows])
    log_slope = np.log(np.array([r[2] for r in rows]))
    shared = np.empty_like(frac)
    for t in np.unique(times):
        mask = times == t
        shared[mask] = frac[mask].mean()
    within = frac - shared
    if np.std(log_slope) < 1e-9 or np.std(within) < 1e-12:
        corr = 0.0
    else:
        corr = float(np.corrcoef(log_slope, within)[0, 1])
    means = np.array([r[4] for r in rows])
    dark = means < DARK_SPLIT_DN
    dark_minus_bright = (
        float(within[dark].mean() - within[~dark].mean()) if dark.any() and (~dark).any() else None
    )
    per_time = {f"{t:g}": float(frac[times == t].mean()) for t in np.unique(times)}
    intercepts = []
    for patches in result["channels"].values():
        for patch in patches:
            if patch.get("intercept") is None:
                continue
            intercepts.append(
                {
                    "intercept": patch["intercept"],
                    "se": patch["intercept_se"],
                    "within_2se": abs(patch["intercept"]) <= 2.0 * patch["intercept_se"],
                }
            )
    return {
        "n_points": int(len(rows)),
        "n_intercepts": len(intercepts),
        "n_intercepts_within_2se": int(sum(item["within_2se"] for item in intercepts)),
        "intercept_min": min((item["intercept"] for item in intercepts), default=None),
        "intercept_max": max((item["intercept"] for item in intercepts), default=None),
        "shared_rms": float(np.sqrt(np.mean(shared**2))),
        "within_rms": float(np.sqrt(np.mean(within**2))),
        "level_correlation": corr,
        "dark_split_dn": DARK_SPLIT_DN,
        "within_dark_minus_bright": dark_minus_bright,
        "shared_by_time": per_time,
    }


def _fit_patch(box: list[int], times: np.ndarray, means: np.ndarray, saturation: float) -> dict[str, Any]:
    record: dict[str, Any] = {
        "box": box,
        "n": int(times.size),
        "times": [float(t) for t in times],
        "means": [float(m) for m in means],
        "saturation": float(saturation),
        "origin_slope": None,
        "origin_slope_se": None,
        "intercept": None,
        "intercept_se": None,
        "free_slope": None,
        "free_slope_se": None,
        "fractional_residual": [],
        "weighting": "inverse noise variance 1/(K*mean + read_var), SE scaled by weighted scatter",
    }
    weights = 1.0 / (GAIN_DN_PER_E * np.maximum(means, 0.0) + READ_VAR_DN2)
    if times.size >= 2:
        slope = float(np.sum(weights * times * means) / np.sum(weights * times * times))
        resid = means - slope * times
        sigma2 = float(np.sum(weights * resid * resid) / (times.size - 1))
        record["origin_slope"] = slope
        record["origin_slope_se"] = float(np.sqrt(sigma2 / np.sum(weights * times * times)))
        record["fractional_residual"] = [float(r) for r in resid / (slope * times)]
    if times.size >= 3:
        design = np.column_stack([np.ones(times.size), times])
        normal = design.T @ (weights[:, None] * design)
        coef = np.linalg.solve(normal, design.T @ (weights * means))
        resid = means - design @ coef
        sigma2 = float(np.sum(weights * resid * resid) / (times.size - 2))
        cov = sigma2 * np.linalg.inv(normal)
        record["intercept"] = float(coef[0])
        record["free_slope"] = float(coef[1])
        record["intercept_se"] = float(np.sqrt(cov[0, 0]))
        record["free_slope_se"] = float(np.sqrt(cov[1, 1]))
    return record


def _block_stats(
    plane: np.ndarray, defect: np.ndarray | None, block: int
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and std of each block, defect sites excluded. Shape ``(n, n_y, n_x)``."""
    _n, height, width = plane.shape
    by, bx = height // block, width // block
    view = plane[:, : by * block, : bx * block].reshape(_n, by, block, bx, block)
    if defect is None:
        return view.mean(axis=(2, 4)), view.std(axis=(2, 4))
    valid = ~defect[: by * block, : bx * block].reshape(by, block, bx, block)
    count = valid.sum(axis=(1, 3))
    total = np.where(valid, view, 0.0).sum(axis=(2, 4))
    second = np.where(valid, view.astype(np.float64) ** 2, 0.0).sum(axis=(2, 4))
    enough = count >= (block * block) / 2
    mean = np.where(enough[None], total / np.maximum(count, 1)[None], np.nan)
    var = second / np.maximum(count, 1)[None] - mean**2
    std = np.where(enough[None], np.sqrt(np.maximum(var, 0.0)), np.nan)
    return mean, std


def _region_mean(
    plane: np.ndarray, defect: np.ndarray | None, y0: int, x0: int, y1: int, x1: int
) -> float:
    region = plane[y0:y1, x0:x1]
    if defect is None:
        return float(region.mean())
    keep = ~defect[y0:y1, x0:x1]
    if not np.any(keep):
        return float("nan")
    return float(region[keep].mean())


def _as_channel_patches(patches) -> dict[str, list]:
    if isinstance(patches, dict):
        return {name: list(boxes) for name, boxes in patches.items()}
    boxes = [list(box) for box in patches]
    return {name: boxes for name in CHANNELS}


def _levels(saturation: dict[str, float] | None) -> dict[str, float]:
    levels = dict(DEFAULT_SATURATION)
    if saturation:
        levels.update({key: float(value) for key, value in saturation.items()})
    return levels


def _times(times_s: np.ndarray, n: int) -> np.ndarray:
    times = np.asarray(times_s, dtype=np.float64).reshape(-1)
    if times.shape != (n,) or np.any(~np.isfinite(times) | (times <= 0)):
        raise ValueError("times_s must be one positive time per frame")
    return times


def bookend_drift(first: np.ndarray, last: np.ndarray) -> float:
    """Bookend ratio minus 1 over a large unclipped region."""
    raise NotImplementedError("hdr.exposure.bookend_drift")


def stack_jitter(stack: np.ndarray) -> float:
    """Frame-to-frame mean jitter after subtracting the photon-noise contribution."""
    raise NotImplementedError("hdr.exposure.stack_jitter")
