# Vendored from project_2/src/isp/pipeline.py (course repo 6355499).
"""Classical raw-to-RGB ISP. Embeddable entry point: `run_isp`.

Stage order (Project 2 Part A):
  defective pixels -> black level -> lens shading -> white balance -> demosaic
  -> denoise -> color matrix -> tone curve -> unsharp mask

Ablation hooks flip or skip individual stages without rewriting the chain.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from isp.calibration import Calibration, default_calibration, ensure_maps
from isp.stages.black import apply_black_level
from isp.stages.color_matrix import apply_ccm
from isp.stages.defective import correct_defective
from isp.stages.demosaic import DEMOSAICERS, demosaic_mhc
from isp.stages.denoise import DENOISERS
from isp.stages.shading import apply_shading
from isp.stages.sharpen import unsharp_mask
from isp.stages.tone import TONEMAPS, tone_srgb
from isp.stages.white_balance import white_balance_mosaic, white_balance_rgb


@dataclass
class PipelineConfig:
    """Knobs for a single run. Defaults match the Project 2 classical chain."""

    demosaic: str | Callable = "mhc"
    denoise: str | Callable | None = "bilateral"
    tone: str | Callable = "srgb"
    sharpen_amount: float = 0.6
    sharpen_sigma: float = 1.2
    # Ablation / comparison switches
    subtract_black: bool = True
    correct_hot_pixels: bool = True
    apply_lens_shading: bool = True
    white_balance_before_demosaic: bool = True
    apply_denoise: bool = True
    apply_ccm: bool = True
    apply_tone: bool = True
    apply_sharpen: bool = True
    # When True, apply sRGB tone before the color matrix (lecture mis-ordering).
    gamma_before_matrix: bool = False
    return_stages: bool = False
    denoise_kwargs: dict = field(default_factory=dict)


def run_isp(
    raw: np.ndarray,
    cal: Calibration | None = None,
    config: PipelineConfig | None = None,
    **overrides,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """RGGB raw mosaic in, display-referred RGB out.

    Parameters
    ----------
    raw
        Bayer mosaic with red at [0, 0]. Digital numbers; black not yet removed.
    cal
        Camera calibration. Loads Project 1 defaults (and cached maps) if None.
    config
        Pipeline switches. Keyword `overrides` are applied on top of config.
    """
    cal = cal or default_calibration()
    cfg = config or PipelineConfig()
    for key, value in overrides.items():
        if not hasattr(cfg, key):
            raise TypeError(f"unknown pipeline option {key!r}")
        setattr(cfg, key, value)

    # Maps are optional until ensure_maps() has been run; missing maps skip quietly
    # only when the caller disabled those stages.
    if (cfg.correct_hot_pixels and cal.defective_mask is None) or (
        cfg.apply_lens_shading and cal.shading_mosaic is None
    ):
        cal = ensure_maps(cal)

    stages: dict[str, np.ndarray] = {}
    x = np.asarray(raw, dtype=float)

    # 1. Defective pixels (still in DN, before normalization).
    if cfg.correct_hot_pixels:
        x = correct_defective(x, cal.defective_mask)
    stages["01_defective"] = x

    # 2. Black level + saturation to [0, 1].
    x = apply_black_level(
        x, cal.black_level_dn, cal.white_level_dn, subtract_black=cfg.subtract_black,
    )
    stages["02_black"] = x

    # 3. Per-Bayer lens shading.
    if cfg.apply_lens_shading:
        x = apply_shading(x, cal.shading_mosaic)
        x = np.clip(x, 0.0, 1.0)
    stages["03_shading"] = x

    # 4. White balance (correct place: before demosaic).
    gains = cal.wb_gains
    if cfg.white_balance_before_demosaic:
        x = white_balance_mosaic(x, gains)
    stages["04_white_balance"] = x

    # 5. Demosaic.
    demosaic_fn = _resolve(cfg.demosaic, DEMOSAICERS, default=demosaic_mhc)
    rgb = demosaic_fn(x)
    stages["05_demosaic"] = rgb

    # Ablation: white balance after demosaic instead.
    if not cfg.white_balance_before_demosaic:
        rgb = white_balance_rgb(rgb, gains)
        stages["04b_white_balance_after"] = rgb

    # 6. Classical denoise (linear RGB).
    if cfg.apply_denoise and cfg.denoise not in (None, "none"):
        denoise_fn = _resolve(cfg.denoise, DENOISERS)
        rgb = denoise_fn(rgb, **cfg.denoise_kwargs)
    stages["06_denoise"] = rgb

    ccm = cal.ccm_linear_srgb

    # 7 / 8. Color matrix and tone — order can be swapped for ablation.
    if cfg.gamma_before_matrix:
        if cfg.apply_tone:
            tone_fn = _resolve(cfg.tone, TONEMAPS, default=tone_srgb)
            rgb = tone_fn(rgb)
        stages["07_tone"] = rgb
        if cfg.apply_ccm:
            rgb = apply_ccm(rgb, ccm)
        stages["08_ccm"] = rgb
    else:
        if cfg.apply_ccm:
            rgb = apply_ccm(rgb, ccm)
        stages["07_ccm"] = rgb
        if cfg.apply_tone:
            tone_fn = _resolve(cfg.tone, TONEMAPS, default=tone_srgb)
            rgb = tone_fn(rgb)
        stages["08_tone"] = rgb

    # 9. Unsharp mask on the display-referred image.
    if cfg.apply_sharpen:
        rgb = unsharp_mask(
            rgb, amount=cfg.sharpen_amount, sigma=cfg.sharpen_sigma,
        )
    stages["09_sharpen"] = rgb

    out = np.clip(rgb, 0.0, 1.0)
    if cfg.return_stages:
        return out, stages
    return out


def run_isp_file(
    path,
    cal: Calibration | None = None,
    config: PipelineConfig | None = None,
    *,
    use_as_shot_wb: bool = True,
    **overrides,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """Load a raw file, align to RGGB, run the ISP.

    By default applies the NEF as-shot white-balance gains (green-normalized).
    Pass ``use_as_shot_wb=False`` to keep ``cal.wb_gains`` (Project 1 fluorescent
    chart constants) for chart/burst experiments that expect those numbers.
    """
    from dataclasses import replace

    from isp.io import load_rggb

    mosaic, info = load_rggb(path)
    cal = cal or default_calibration()
    if use_as_shot_wb:
        cal = replace(cal, wb_gains=tuple(info["as_shot_wb"]))
    return run_isp(mosaic, cal=cal, config=config, **overrides)


def _resolve(spec, registry: dict, default=None):
    if callable(spec):
        return spec
    if spec is None:
        if default is not None:
            return default
        raise ValueError("stage spec is None and no default was given")
    if spec not in registry:
        raise ValueError(f"unknown stage {spec!r}; choose from {sorted(registry)}")
    return registry[spec]
