"""Step 14 color / demosaic helpers."""

import numpy as np

from hdr.calib import CHANNELS
from hdr.color import (
    apply_ccm_radiance,
    apply_white_balance,
    demosaic_hybrid,
    hard_demosaic_mask,
    neutralize_clipped,
    row_normalize_ccm,
    wb_gains_from_mosaic,
)


def _rggb_constant(h=32, w=32, r=10.0, g=20.0, b=5.0) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.float32)
    m[0::2, 0::2] = r
    m[0::2, 1::2] = g
    m[1::2, 0::2] = g
    m[1::2, 1::2] = b
    return m


def test_wb_gains_neutralize_patch():
    mosaic = _rggb_constant(r=10.0, g=20.0, b=5.0)
    gains = wb_gains_from_mosaic(mosaic, [0, 0, 32, 32])
    assert abs(gains[0] - 2.0) < 1e-5  # G/R
    assert abs(gains[1] - 1.0) < 1e-9
    assert abs(gains[2] - 4.0) < 1e-5  # G/B


def test_row_normalize_ccm_keeps_white():
    m = row_normalize_ccm()
    assert np.allclose(m.sum(axis=1), 1.0)
    white = np.ones(3, dtype=np.float64) @ m.T
    assert np.allclose(white, 1.0, atol=1e-9)


def test_apply_ccm_does_not_clip_highlights():
    rgb = np.full((4, 4, 3), 500.0, dtype=np.float32)
    out, n_neg = apply_ccm_radiance(rgb)
    assert n_neg == 0
    assert float(out.max()) > 1.0  # radiance, not display [0,1]


def test_hard_mask_includes_filled_and_high_contrast():
    mosaic = _rggb_constant(r=100.0, g=100.0, b=100.0)
    mosaic[10:14, 10:14] = 1e6  # extreme jump
    filled = np.zeros_like(mosaic, dtype=bool)
    filled[0, 0] = True
    hard = hard_demosaic_mask(mosaic, filled=filled, clipped=None, dilate_px=0)
    assert hard[0, 0]
    assert hard[10:14, 10:14].any()


def test_demosaic_hybrid_nonnegative_on_flat():
    mosaic = _rggb_constant()
    hard = np.zeros(mosaic.shape, dtype=bool)
    hard[8:12, 8:12] = True
    rgb, n_neg = demosaic_hybrid(mosaic, hard)
    assert rgb.shape == (32, 32, 3)
    assert n_neg == 0
    assert float(rgb.min()) >= 0.0


def test_neutralize_clipped_makes_white():
    rgb = np.zeros((8, 8, 3), dtype=np.float32)
    rgb[..., 0] = 10.0
    rgb[..., 1] = 3.0
    rgb[..., 2] = 1.0
    clipped = np.zeros((8, 8), dtype=bool)
    clipped[2:4, 2:4] = True
    out, mask = neutralize_clipped(rgb, clipped, dilate_px=0)
    assert mask[2, 2]
    assert abs(float(out[2, 2, 0]) - float(out[2, 2, 1])) < 1e-6
    assert abs(float(out[2, 2, 0]) - float(out[2, 2, 2])) < 1e-6
    assert float(out[2, 2, 0]) == 10.0


def test_render_color_uses_given_set_gains():
    from hdr.color import render_color

    mosaic = np.full((32, 32), 100.0, dtype=np.float32)
    mosaic[0::2, 0::2] = 50.0  # R
    defect = np.zeros(mosaic.shape, dtype=bool)
    patch = render_color(mosaic, defect=defect, wb_patch=[8, 8, 24, 24])
    fixed = render_color(mosaic, defect=defect, wb_patch=[8, 8, 24, 24], wb_gains=(1.5, 1.0, 1.0))
    assert abs(patch.wb_gains[0] - 2.0) < 1e-6
    assert fixed.wb_gains == (1.5, 1.0, 1.0) and fixed.meta["wb_source"] == "set_gains"
