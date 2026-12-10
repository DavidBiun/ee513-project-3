"""Global Reinhard and local Durand–Dorsey tone maps, then sRGB (Step 15).

Parameters are module constants, fixed for every set, and mirrored in
``validation/tonemap_params.json`` by the runner.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

# --- fixed parameters (every set) ---
KEY = 0.18
WHITE_PERCENTILE = 99.9
L_FLOOR_FRAC = 1e-4  # of median luminance
DURAND_SIGMA_R = 0.4  # log10 units
DURAND_SIGMA_S_FRAC = 0.02  # of image width
DURAND_DOWNSAMPLE = 4
DURAND_TARGET_CONTRAST = 100.0  # display contrast the base is compressed to
DURAND_BASE_LO_PCT = 0.5
DURAND_BASE_HI_PCT = 99.5
SATURATION = 0.7  # colour-restore exponent; 1 keeps hue exactly


def params_dict() -> dict[str, Any]:
    """Serialize the fixed constants for ``tonemap_params.json``."""
    return {
        "key": KEY,
        "white_percentile": WHITE_PERCENTILE,
        "l_floor_frac": L_FLOOR_FRAC,
        "durand_sigma_r_log10": DURAND_SIGMA_R,
        "durand_sigma_s_frac_width": DURAND_SIGMA_S_FRAC,
        "durand_downsample": DURAND_DOWNSAMPLE,
        "durand_target_contrast": DURAND_TARGET_CONTRAST,
        "durand_base_lo_pct": DURAND_BASE_LO_PCT,
        "durand_base_hi_pct": DURAND_BASE_HI_PCT,
        "saturation": SATURATION,
        "luminance_weights": [0.2126, 0.7152, 0.0722],
        "note": "Fixed for every set. Ship operator waits on demo-set crops (Step 18).",
    }


def luminance(rgb: np.ndarray) -> np.ndarray:
    """Linear-sRGB luminance ``0.2126 R + 0.7152 G + 0.0722 B``."""
    rgb = np.asarray(rgb, dtype=np.float64)
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def floor_luminance(L: np.ndarray, frac: float = L_FLOOR_FRAC) -> np.ndarray:
    """Replace non-positive L with ``frac * median(L)`` (or ``frac`` if median is 0)."""
    L = np.asarray(L, dtype=np.float64)
    med = float(np.median(L))
    floor = frac * med if med > 0.0 else float(frac)
    return np.maximum(L, floor)


def restore_color(
    rgb: np.ndarray,
    L: np.ndarray,
    L_d: np.ndarray,
    saturation: float = SATURATION,
) -> np.ndarray:
    """``C_out = (C / L)^s · L_d``. ``L`` must already be floored and positive."""
    rgb = np.asarray(rgb, dtype=np.float64)
    L = np.asarray(L, dtype=np.float64)[..., None]
    L_d = np.asarray(L_d, dtype=np.float64)[..., None]
    ratio = np.clip(rgb / L, 0.0, None)
    if saturation == 1.0:
        return ratio * L_d
    return np.power(ratio, saturation) * L_d


def srgb_encode(rgb: np.ndarray) -> np.ndarray:
    """Gamut-preserve (scale by max channel if any > 1), clip negatives, sRGB OETF."""
    rgb = np.asarray(rgb, dtype=np.float64)
    out = np.clip(rgb, 0.0, None)
    peak = out.max(axis=-1, keepdims=True)
    over = peak > 1.0
    out = np.where(over, out / np.maximum(peak, 1e-12), out)
    return np.where(
        out <= 0.0031308,
        out * 12.92,
        1.055 * np.power(np.maximum(out, 0.0), 1.0 / 2.4) - 0.055,
    )


def reinhard(
    rgb: np.ndarray,
    key: float = KEY,
    white_percentile: float = WHITE_PERCENTILE,
    saturation: float = SATURATION,
    return_meta: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, float]]:
    """Extended Reinhard on luminance. Returns sRGB-encoded float in ``[0, 1]``."""
    rgb = np.asarray(rgb, dtype=np.float64)
    L = floor_luminance(luminance(rgb))
    L_bar = float(np.exp(np.mean(np.log(L))))
    L_s = key * L / L_bar
    L_w = float(np.percentile(L_s, white_percentile))
    L_w2 = L_w * L_w if L_w > 0.0 else 1.0
    L_d = L_s * (1.0 + L_s / L_w2) / (1.0 + L_s)
    linear = restore_color(rgb, L, L_d, saturation=saturation)
    encoded = np.clip(srgb_encode(linear), 0.0, 1.0)
    if not return_meta:
        return encoded
    meta = {
        "L_bar_log": L_bar,
        "L_w": L_w,
        "key": float(key),
        "saturation": float(saturation),
        "L_p0.1": float(np.percentile(L, 0.1)),
        "L_p99.9": float(np.percentile(L, 99.9)),
        "L_max": float(L.max()),
        "stops_0.1_to_99.9": float(np.log2(np.percentile(L, 99.9) / np.percentile(L, 0.1))),
    }
    return encoded, meta


def _bilateral_base_log(
    logL: np.ndarray,
    sigma_r: float,
    sigma_s_frac: float,
    downsample: int,
) -> np.ndarray:
    """Bilateral filter of ``logL`` at reduced resolution; bilinear upsample."""
    logL32 = np.asarray(logL, dtype=np.float32)
    h, w = logL32.shape
    ds = max(int(downsample), 1)
    sigma_s = float(sigma_s_frac) * float(w)
    if ds == 1:
        return cv2.bilateralFilter(logL32, d=0, sigmaColor=float(sigma_r), sigmaSpace=sigma_s)

    small_w = max(w // ds, 1)
    small_h = max(h // ds, 1)
    small = cv2.resize(logL32, (small_w, small_h), interpolation=cv2.INTER_AREA)
    base_small = cv2.bilateralFilter(
        small, d=0, sigmaColor=float(sigma_r), sigmaSpace=sigma_s / ds,
    )
    return cv2.resize(base_small, (w, h), interpolation=cv2.INTER_LINEAR)


def durand(
    rgb: np.ndarray,
    sigma_r: float = DURAND_SIGMA_R,
    sigma_s_frac: float = DURAND_SIGMA_S_FRAC,
    downsample: int = DURAND_DOWNSAMPLE,
    target_contrast: float = DURAND_TARGET_CONTRAST,
    saturation: float = SATURATION,
    return_meta: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, float]]:
    """Durand–Dorsey base/detail on log10 luminance. Returns sRGB-encoded ``[0, 1]``."""
    rgb = np.asarray(rgb, dtype=np.float64)
    L = floor_luminance(luminance(rgb))
    logL = np.log10(L)
    B = _bilateral_base_log(logL, sigma_r, sigma_s_frac, downsample)
    D = logL - B
    b_lo = float(np.percentile(B, DURAND_BASE_LO_PCT))
    b_hi = float(np.percentile(B, DURAND_BASE_HI_PCT))
    span = b_hi - b_lo
    if span <= 0.0:
        k = 1.0
    else:
        k = float(np.log10(target_contrast) / span)
    k = min(k, 1.0)  # never expand contrast
    log_Ld = k * (B - b_hi) + D
    # White point on the final output, like Reinhard's L_w: the 99.9th percentile of
    # compressed base + detail maps to display white, so about 0.1 % of pixels clip.
    # (Anchoring the 99.5th-percentile *base* at white clipped every detail above it:
    # 2.35 % of bracket B's pixels.)
    white = float(np.percentile(log_Ld, WHITE_PERCENTILE))
    log_Ld = log_Ld - white
    L_d = np.power(10.0, log_Ld)
    linear = restore_color(rgb, L, L_d, saturation=saturation)
    encoded = np.clip(srgb_encode(linear), 0.0, 1.0)
    if not return_meta:
        return encoded
    meta = {
        "k": k,
        "white_log10_shift": white,
        "white_percentile": float(WHITE_PERCENTILE),
        "B_p0.5": b_lo,
        "B_p99.5": b_hi,
        "base_span_decades": span,
        "target_contrast": float(target_contrast),
        "sigma_r": float(sigma_r),
        "sigma_s_px": float(sigma_s_frac) * float(logL.shape[1]),
        "downsample": int(downsample),
        "saturation": float(saturation),
    }
    return encoded, meta


def to_uint8(encoded: np.ndarray) -> np.ndarray:
    """Float ``[0, 1]`` → uint8 RGB."""
    return (np.clip(np.asarray(encoded), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
