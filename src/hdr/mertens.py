"""Display-space Mertens exposure fusion (Step 16).

Each frame is rendered with the same demosaic / WB / CCM / sRGB path as Step 14,
then fused with OpenCV's default Mertens. The result is display-referred only —
not radiance — so e(p) cannot score it.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from hdr.calib import CHANNELS, fill_defects
from hdr.color import (
    apply_ccm_radiance,
    apply_white_balance,
    demosaic_hybrid,
    hard_demosaic_mask,
    neutralize_clipped,
)
from hdr.tonemap import srgb_encode, to_uint8


def saturation_map(
    shape: tuple[int, int],
    levels: dict[str, float],
) -> np.ndarray:
    """Per-site empirical saturation ``S_emp`` (DN) on the Bayer mosaic."""
    h, w = shape
    out = np.empty((h, w), dtype=np.float32)
    for name, (row, col) in CHANNELS.items():
        out[row::2, col::2] = float(levels[name])
    return out


def clipped_mask_raw(
    mosaic: np.ndarray,
    levels: dict[str, float],
) -> np.ndarray:
    """True where the raw site is at or above its channel's ``S_emp``."""
    mosaic = np.asarray(mosaic)
    sat = saturation_map(mosaic.shape, levels)
    return mosaic >= sat


def normalize_by_saturation(
    mosaic: np.ndarray,
    levels: dict[str, float],
) -> np.ndarray:
    """Divide each Bayer site by its ``S_emp`` so 1.0 means clipped in this frame."""
    mosaic = np.asarray(mosaic, dtype=np.float32)
    sat = saturation_map(mosaic.shape, levels)
    return mosaic / sat


def render_display_frame(
    mosaic: np.ndarray,
    *,
    defect: np.ndarray,
    levels: dict[str, float],
    wb_gains: tuple[float, float, float],
    neutral_mask: np.ndarray | None = None,
    display_clip: bool = True,
) -> np.ndarray:
    """One raw mosaic → display-referred float RGB in ``[0, 1]`` (sRGB-encoded).

    Steps match Step 14 except there is no /t: fill defects, normalise by
    ``S_emp``, hybrid demosaic, set white-balance gains, neutralize, row-normalised
    CCM, then ``srgb_encode``.

    ``neutral_mask`` is the merge's ``clipped`` mask (sites clipped even in the
    shortest frame), the same for every frame. Neutralizing each frame's *own*
    clipped sites instead puts a hard white blob at a different level in every
    frame, and Mertens' contrast weight blends those edges into contour rings
    around bright sources. This frame's clipped sites still go to the hard
    demosaic mask. ``None`` neutralizes nothing.

    ``display_clip`` clamps each white-balanced channel at 1 (this frame's
    white) before the CCM, as a camera rendering does. Without it, a site clipped
    in this frame reads (1, 1, 1)·gains = (1.34, 1, 3.22) and renders lavender,
    which Mertens does not down-weight (only one channel sits at 1 after
    ``srgb_encode``), so lamp-lit walls clipped in the long frames turned
    lavender. The clamp is continuous in radiance, so it draws no contour rings.
    """
    mosaic = np.asarray(mosaic, dtype=np.float32)
    defect = np.asarray(defect, dtype=bool)
    clipped = clipped_mask_raw(mosaic, levels)
    filled = fill_defects(mosaic, defect)
    norm = normalize_by_saturation(filled, levels)
    # Hard mask: filled defect sites ∪ this frame's clipped ∪ high contrast.
    hard = hard_demosaic_mask(norm, filled=defect, clipped=clipped)
    rgb, _ = demosaic_hybrid(norm, hard)
    rgb = apply_white_balance(rgb, wb_gains)
    if neutral_mask is not None:
        rgb, _ = neutralize_clipped(rgb, np.asarray(neutral_mask, dtype=bool))
    if display_clip:
        rgb = np.minimum(rgb, np.float32(1.0))
    rgb, _ = apply_ccm_radiance(rgb)
    return np.clip(srgb_encode(rgb), 0.0, 1.0).astype(np.float32)


def merge_mertens(frames_u8: list[np.ndarray]) -> np.ndarray:
    """Fuse uint8 RGB frames with OpenCV Mertens defaults. Returns float ``[0, 1]`` RGB."""
    if not frames_u8:
        raise ValueError("merge_mertens needs at least one frame")
    # OpenCV expects BGR mats; fusion is channel-symmetric so convert for API.
    bgr = [np.ascontiguousarray(f[:, :, ::-1]) for f in frames_u8]
    merger = cv2.createMergeMertens()
    fused_bgr = merger.process(bgr)
    fused = np.clip(np.asarray(fused_bgr[..., ::-1], dtype=np.float32), 0.0, 1.0)
    return fused


def display_stats(u8: np.ndarray) -> dict[str, Any]:
    """Descriptive display measures (not a score): clip fraction and luma spread."""
    u8 = np.asarray(u8)
    if u8.dtype != np.uint8:
        u8 = to_uint8(u8)
    clip_frac = float(np.mean(np.any(u8 >= 254, axis=-1)))
    # Rec. 709 luma on 8-bit
    luma = (
        0.2126 * u8[..., 0].astype(np.float64)
        + 0.7152 * u8[..., 1].astype(np.float64)
        + 0.0722 * u8[..., 2].astype(np.float64)
    )
    p1, med, p99 = (float(x) for x in np.percentile(luma, [1, 50, 99]))
    return {
        "frac_channel_ge_254": clip_frac,
        "luma_median": med,
        "luma_p1": p1,
        "luma_p99": p99,
        "luma_p1_p99_spread": p99 - p1,
    }
