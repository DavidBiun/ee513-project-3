"""Mertens display-path checks (Step 16)."""

import numpy as np

from hdr.mertens import merge_mertens, render_display_frame
from hdr.tonemap import to_uint8


def _rggb(h=32, w=32, r=0.1, g=0.2, b=0.05) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.float32)
    m[0::2, 0::2] = r
    m[0::2, 1::2] = g
    m[1::2, 0::2] = g
    m[1::2, 1::2] = b
    return m


LEVELS = {"R": 100.0, "Gr": 100.0, "Gb": 100.0, "B": 100.0}


def test_render_display_frame_in_unit_interval():
    mosaic = _rggb(r=40.0, g=50.0, b=20.0)
    defect = np.zeros(mosaic.shape, dtype=bool)
    out = render_display_frame(
        mosaic, defect=defect, levels=LEVELS, wb_gains=(1.25, 1.0, 2.5),
    )
    assert out.shape == (32, 32, 3)
    assert float(out.min()) >= 0.0
    assert float(out.max()) <= 1.0 + 1e-6


def test_render_display_frame_neutral_mask_site_is_white():
    """A raw site in ``neutral_mask`` (merge-clipped) renders near-neutral white."""
    mosaic = _rggb(r=20.0, g=40.0, b=10.0)
    mosaic[14:16, 14:16] = 100.0
    neutral = np.zeros(mosaic.shape, dtype=bool)
    neutral[14:16, 14:16] = True
    defect = np.zeros(mosaic.shape, dtype=bool)
    out = render_display_frame(
        mosaic, defect=defect, levels=LEVELS, wb_gains=(2.0, 1.0, 4.0), neutral_mask=neutral,
    )
    pix = out[14:16, 14:16].reshape(-1, 3).mean(axis=0)
    assert float(pix.min()) > 0.85
    assert float(pix.max() - pix.min()) < 0.15


def test_render_display_frame_frame_clip_renders_white_by_display_clip():
    """Clipped in this frame, not in ``neutral_mask``: the display clamp makes it white.

    Without the clamp it reads (1, 1, 1)·gains and renders strongly coloured.
    """
    mosaic = _rggb(r=20.0, g=40.0, b=10.0)
    mosaic[12:18, 12:18] = 100.0
    defect = np.zeros(mosaic.shape, dtype=bool)
    kw = dict(defect=defect, levels=LEVELS, wb_gains=(2.0, 1.0, 4.0), neutral_mask=None)
    clamped = render_display_frame(mosaic, **kw)[14:16, 14:16].reshape(-1, 3).mean(axis=0)
    raw = render_display_frame(mosaic, display_clip=False, **kw)[14:16, 14:16]
    raw = raw.reshape(-1, 3).mean(axis=0)
    assert float(clamped.min()) > 0.95
    assert float(clamped.max() - clamped.min()) < 0.05
    assert float(raw.max() - raw.min()) > 0.15


def test_render_display_frame_display_clip_is_continuous():
    """A neutral ramp through the clip level gives non-decreasing output, no jump."""
    levels = np.linspace(10.0, 100.0, 46)
    defect = np.zeros((16, 16), dtype=bool)
    vals = []
    for v in levels:
        # Neutral after WB (1.25, 1, 2.5): raw R = v/1.25, G = v, B = v/2.5, each capped at S.
        m = _rggb(16, 16, r=min(v / 1.25, 100.0), g=min(v, 100.0), b=min(v / 2.5, 100.0))
        out = render_display_frame(m, defect=defect, levels=LEVELS, wb_gains=(1.25, 1.0, 2.5))
        vals.append(float(out[8, 8].mean()))
    d = np.diff(vals)
    assert np.all(d >= -1e-4)
    assert float(d.max()) < 0.05


def test_mertens_identical_frames_recover_input():
    """N copies of the same frame → that frame within a few 8-bit levels."""
    rng = np.random.default_rng(0)
    frame = rng.integers(20, 220, size=(48, 64, 3), dtype=np.uint8)
    fused = merge_mertens([frame, frame, frame, frame])
    u8 = to_uint8(fused)
    assert np.max(np.abs(u8.astype(np.int16) - frame.astype(np.int16))) <= 3
