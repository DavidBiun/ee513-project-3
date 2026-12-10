"""Demosaic, white balance, highlight neutralize, and CCM (Step 14).

Pipeline on a merged radiance mosaic (DN/s):

1. Fill defect sites (same-channel neighbour median).
2. Skip shading (Project 1 map is for f/3.5; every set here is f/8).
3. Demosaic: MHC everywhere except a hard-contrast / filled / clipped mask, where
   bilinear is used (MHC rings across the bulb).
4. White balance from ``wb_patch`` (or daylight preset).
5. Neutralize dilated clipped highlights (R=G=B=max).
6. Row-normalised Project 1 CCM → linear sRGB (no [0, 1] clip).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.ndimage import binary_dilation, maximum_filter, minimum_filter

from hdr.calib import CHANNELS, fill_defects
from isp.calibration import default_calibration
from isp.stages.demosaic import demosaic_bilinear, demosaic_mhc

CONTRAST_FACTOR = 30.0
HARD_DILATE_PX = 2
CLIP_DILATE_PX = 2


@dataclass
class ColorResult:
    """Linear sRGB radiance plus bookkeeping for Step 14 / 18."""

    rgb: np.ndarray  # (H, W, 3) float32, linear sRGB, DN/s scale
    hard_mask: np.ndarray  # True where bilinear demosaic was used
    clipped_mask: np.ndarray  # dilated clipped sites (after neutralize)
    wb_gains: tuple[float, float, float]  # R, G, B
    n_negative_before_clamp: int
    meta: dict[str, Any] = field(default_factory=dict)


def wb_gains_from_mosaic(
    mosaic: np.ndarray,
    box: list[int] | tuple[int, int, int, int],
    defect: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Gains so the patch mean is neutral: ``(G/R, 1, G/B)`` with G = mean(Gr, Gb)."""
    y0, x0, y1, x1 = (int(v) for v in box)
    patch = mosaic[y0:y1, x0:x1]
    if defect is not None:
        bad = defect[y0:y1, x0:x1]
    else:
        bad = np.zeros(patch.shape, dtype=bool)
    means = {}
    for name, (row, col) in CHANNELS.items():
        plane = patch[row::2, col::2]
        mask = ~bad[row::2, col::2]
        vals = plane[mask]
        if vals.size < 4:
            raise ValueError(f"wb_patch has too few valid {name} sites")
        means[name] = float(np.mean(vals))
    g = 0.5 * (means["Gr"] + means["Gb"])
    if g <= 0 or means["R"] <= 0 or means["B"] <= 0:
        raise ValueError("wb_patch channel means must be positive")
    return (g / means["R"], 1.0, g / means["B"])


def daylight_wb_gains() -> tuple[float, float, float]:
    """Project 1 Daylight preset (R, G, B)."""
    return tuple(float(g) for g in default_calibration().wb_gains)


def hard_demosaic_mask(
    mosaic: np.ndarray,
    filled: np.ndarray | None = None,
    clipped: np.ndarray | None = None,
    *,
    contrast: float = CONTRAST_FACTOR,
    dilate_px: int = HARD_DILATE_PX,
) -> np.ndarray:
    """True where MHC would ring: filled/clipped sites or huge same-channel span.

    A site is hard if any of: ``filled``, ``clipped``, or its 5×5 same-channel
    neighbourhood has ``max/min > contrast``. The flag is dilated by ``dilate_px``.
    """
    mosaic = np.asarray(mosaic, dtype=np.float32)
    hard = np.zeros(mosaic.shape, dtype=bool)
    if filled is not None:
        hard |= np.asarray(filled, dtype=bool)
    if clipped is not None:
        hard |= np.asarray(clipped, dtype=bool)
    # Per Bayer plane: 5×5 max/min on the quarter-res plane.
    for row, col in CHANNELS.values():
        plane = mosaic[row::2, col::2].astype(np.float64)
        pmax = maximum_filter(plane, size=5, mode="nearest")
        pmin = minimum_filter(plane, size=5, mode="nearest")
        # Avoid /0: treat non-positive min as hard if max is large.
        ratio = np.ones_like(pmax, dtype=np.float64)
        positive = pmin > 1e-6
        ratio[positive] = pmax[positive] / pmin[positive]
        ratio[~positive & (pmax > 1e-6)] = np.inf
        hard[row::2, col::2] |= ratio > contrast
    if dilate_px > 0:
        hard = binary_dilation(hard, iterations=int(dilate_px))
    return hard


def demosaic_hybrid(
    mosaic: np.ndarray,
    hard_mask: np.ndarray,
) -> tuple[np.ndarray, int]:
    """MHC outside ``hard_mask``, bilinear inside; clamp negatives to 0.

    Returns ``(rgb, n_negative_before_clamp)``. Negatives are counted on the
    blended result before the clamp (almost always inside the MHC region).
    """
    mosaic = np.asarray(mosaic, dtype=np.float32)
    hard = np.asarray(hard_mask, dtype=bool)
    if mosaic.shape != hard.shape:
        raise ValueError("mosaic and hard_mask must match")
    rgb_mhc = demosaic_mhc(mosaic)
    rgb_bi = demosaic_bilinear(mosaic)
    rgb = np.where(hard[..., None], rgb_bi, rgb_mhc)
    n_neg = int((rgb < 0).sum())
    np.maximum(rgb, 0.0, out=rgb)
    return rgb.astype(np.float32, copy=False), n_neg


def apply_white_balance(rgb: np.ndarray, gains: tuple[float, float, float]) -> np.ndarray:
    """Scale camera RGB channels by ``(R, G, B)`` gains."""
    out = np.asarray(rgb, dtype=np.float32).copy()
    for c, g in enumerate(gains):
        out[..., c] *= np.float32(g)
    return out


def neutralize_clipped(
    rgb: np.ndarray,
    clipped: np.ndarray,
    *,
    dilate_px: int = CLIP_DILATE_PX,
) -> tuple[np.ndarray, np.ndarray]:
    """Set dilated clipped sites to neutral at max(R,G,B) (white bulb, not magenta)."""
    out = np.asarray(rgb, dtype=np.float32).copy()
    mask = np.asarray(clipped, dtype=bool)
    if dilate_px > 0:
        mask = binary_dilation(mask, iterations=int(dilate_px))
    if mask.any():
        peak = np.max(out[mask], axis=-1)
        out[mask, 0] = peak
        out[mask, 1] = peak
        out[mask, 2] = peak
    return out, mask


def row_normalize_ccm(ccm: np.ndarray | None = None) -> np.ndarray:
    """Project 1 camera→linear-sRGB CCM with each row scaled to sum 1 (keeps white)."""
    if ccm is None:
        ccm = default_calibration().ccm_linear_srgb
    m = np.asarray(ccm, dtype=np.float64)
    sums = m.sum(axis=1, keepdims=True)
    if np.any(sums <= 0):
        raise ValueError("CCM rows must have positive sums")
    return (m / sums).astype(np.float64)


def apply_ccm_radiance(
    rgb: np.ndarray, ccm: np.ndarray | None = None
) -> tuple[np.ndarray, int]:
    """``rgb @ M.T`` with row-normalised CCM; clamp negatives only (no [0,1] clip)."""
    m = row_normalize_ccm(ccm)
    out = np.asarray(rgb, dtype=np.float64) @ m.T
    n_neg = int((out < 0).sum())
    np.maximum(out, 0.0, out=out)
    return out.astype(np.float32), n_neg


def mosaic_channel_means(
    mosaic: np.ndarray,
    box: list[int] | tuple[int, int, int, int],
    defect: np.ndarray | None = None,
) -> dict[str, float]:
    """Mean R, Gr, Gb, B (and G) in a mosaic box, defects excluded."""
    y0, x0, y1, x1 = (int(v) for v in box)
    patch = mosaic[y0:y1, x0:x1]
    bad = np.zeros(patch.shape, dtype=bool) if defect is None else defect[y0:y1, x0:x1]
    out: dict[str, float] = {}
    for name, (row, col) in CHANNELS.items():
        vals = patch[row::2, col::2][~bad[row::2, col::2]]
        out[name] = float(np.mean(vals)) if vals.size else float("nan")
    out["G"] = 0.5 * (out["Gr"] + out["Gb"])
    return out


def rgb_patch_ratios(
    rgb: np.ndarray, box: list[int] | tuple[int, int, int, int]
) -> dict[str, float]:
    """Mean R, G, B and R/G, B/G in a demosaiced box."""
    y0, x0, y1, x1 = (int(v) for v in box)
    patch = rgb[y0:y1, x0:x1]
    means = [float(np.mean(patch[..., c])) for c in range(3)]
    g = means[1] if means[1] > 0 else float("nan")
    return {
        "R": means[0],
        "G": means[1],
        "B": means[2],
        "R_over_G": means[0] / g if g == g and g > 0 else float("nan"),
        "B_over_G": means[2] / g if g == g and g > 0 else float("nan"),
    }


def render_color(
    mosaic: np.ndarray,
    *,
    defect: np.ndarray,
    filled: np.ndarray | None = None,
    clipped: np.ndarray | None = None,
    wb_patch: str | list[int] | tuple[int, int, int, int],
    wb_gains: tuple[float, float, float] | None = None,
    shading: bool = False,
) -> ColorResult:
    """Full Step 14 path from radiance mosaic to linear sRGB.

    ``wb_patch`` is ``\"daylight\"`` or ``[y0, x0, y1, x1]``. ``wb_gains`` (R, G, B), when
    given, overrides the patch: one set of gains per set keeps every role's colours
    consistent (the run script measures them once and caches them). Shading is refused
    when ``shading=True`` (the map is wrong for f/8); call with the default.
    """
    if shading:
        raise ValueError(
            "shading correction is skipped in Step 14: the Project 1 map is for f/3.5, "
            "every set here is f/8"
        )
    mosaic = np.asarray(mosaic, dtype=np.float32)
    defect = np.asarray(defect, dtype=bool)
    filled_a = None if filled is None else np.asarray(filled, dtype=bool)
    clipped_a = None if clipped is None else np.asarray(clipped, dtype=bool)

    # WB gains from the unfilled mosaic (defects excluded in the mean).
    if wb_gains is not None:
        gains = tuple(float(g) for g in wb_gains)
        wb_source = "set_gains"
        pre_wb = None if wb_patch == "daylight" else mosaic_channel_means(mosaic, wb_patch, defect)
    elif wb_patch == "daylight":
        gains = daylight_wb_gains()
        wb_source = "daylight"
        pre_wb = None
    else:
        gains = wb_gains_from_mosaic(mosaic, wb_patch, defect)
        wb_source = "patch"
        pre_wb = mosaic_channel_means(mosaic, wb_patch, defect)

    filled_mosaic = fill_defects(mosaic, defect)
    hard = hard_demosaic_mask(filled_mosaic, filled_a, clipped_a)
    rgb, n_neg_demo = demosaic_hybrid(filled_mosaic, hard)
    rgb = apply_white_balance(rgb, gains)
    if clipped_a is not None:
        rgb, clip_mask = neutralize_clipped(rgb, clipped_a)
    else:
        clip_mask = np.zeros(mosaic.shape, dtype=bool)
    rgb, n_neg_ccm = apply_ccm_radiance(rgb)

    meta: dict[str, Any] = {
        "shading": False,
        "wb_source": wb_source,
        "wb_patch": list(wb_patch) if wb_patch != "daylight" else "daylight",
        "wb_gains": {"R": gains[0], "G": gains[1], "B": gains[2]},
        "pre_wb_patch_means": pre_wb,
        "n_negative_demosaic": n_neg_demo,
        "n_negative_ccm": n_neg_ccm,
        "n_hard_demosaic": int(hard.sum()),
        "n_clipped_neutralized": int(clip_mask.sum()),
        "ccm": "project1_ccm_linear_srgb_row_normalized",
        "contrast_factor": CONTRAST_FACTOR,
    }
    if wb_patch != "daylight":
        after_wb = rgb_patch_ratios(
            # Ratios after WB but the CCM is already applied; for the check we
            # recompute from a WB-only path below when validating in the script.
            rgb,
            wb_patch,
        )
        meta["post_ccm_patch_ratios"] = after_wb

    return ColorResult(
        rgb=rgb,
        hard_mask=hard,
        clipped_mask=clip_mask,
        wb_gains=gains,
        n_negative_before_clamp=n_neg_demo + n_neg_ccm,
        meta=meta,
    )


def gamma_preview(
    rgb: np.ndarray,
    exposure: float = 1.0,
    gamma: float = 2.2,
    *,
    white: float | None = None,
) -> np.ndarray:
    """Quick 8-bit preview: scale by ``exposure``, clamp, apply gamma. Not the tone map.

    ``white`` is the linear value mapped to 1 before gamma (default: 99th percentile of
    ``rgb``, so a series of exposures shares one white and actually changes brightness).
    """
    arr = np.asarray(rgb, dtype=np.float64)
    if white is None:
        finite = arr[np.isfinite(arr) & (arr > 0)]
        white = float(np.percentile(finite, 99)) if finite.size else 1.0
    white = max(float(white), 1e-12)
    x = np.clip(arr * float(exposure) / white, 0.0, 1.0) ** (1.0 / gamma)
    return (x * 255.0 + 0.5).astype(np.uint8)
