"""Empirical saturation and defect mask (Step 6)."""

import numpy as np
import pytest

from hdr.calib import (
    clip_mask,
    defect_mask,
    detect_pileup,
    empirical_saturation,
    saturation_from_frames,
)

LEVELS = {"R": 16383.0, "Gr": 16199.0, "Gb": 16199.0, "B": 16383.0}


def _clipped_mosaic(seed=0, h=200, w=300, frac=0.2):
    """Synthetic RGGB mosaic: smooth signal, a clipped patch at each channel's own level,
    and 5 DN code spacing near the top like the lossy NEF."""
    rng = np.random.default_rng(seed)
    m = rng.uniform(0, 15900, size=(h, w)).astype(np.float32)
    top = rng.random((h, w)) < 0.05
    m[top] = rng.uniform(15000, 16150, size=top.sum())
    m = np.where(m >= 15000, np.round(m / 5) * 5, m)
    clip = rng.random((h, w)) < frac
    for name, (y, x) in {"R": (0, 0), "Gr": (0, 1), "Gb": (1, 0), "B": (1, 1)}.items():
        plane = m[y::2, x::2]
        plane[clip[y::2, x::2]] = LEVELS[name]
    return m


def test_per_channel_levels_found():
    assert empirical_saturation(_clipped_mosaic()) == LEVELS


def test_unclipped_frame_raises():
    m = np.random.default_rng(1).uniform(0, 12000, size=(100, 100)).astype(np.float32)
    assert detect_pileup(m[0::2, 0::2]) is None
    with pytest.raises(ValueError, match="no saturation pile-up"):
        empirical_saturation(m)


def test_most_clipped_frame_wins():
    light = _clipped_mosaic(seed=2, frac=0.01)
    heavy = _clipped_mosaic(seed=3, frac=0.3)
    levels, report = saturation_from_frames([("light", light), ("heavy", heavy)])
    assert levels == LEVELS
    assert set(report["source_frame"].values()) == {"heavy"}


def test_green_clip_not_missed_by_metadata_level():
    """A green site at 16199 is clipped by its own level but would pass a 16383 test."""
    m = _clipped_mosaic()
    own = clip_mask(m, LEVELS)
    meta = clip_mask(m, {k: 16383.0 for k in LEVELS})
    assert own[0::2, 1::2].sum() > 0 and meta[0::2, 1::2].sum() == 0


def test_hot_pixel_needs_every_dark():
    d1 = np.zeros((8, 8), np.float32)
    d2 = np.zeros((8, 8), np.float32)
    d1[2, 3] = d2[2, 3] = 100  # hot in both
    d1[5, 5] = 100             # one-off
    p1 = np.zeros((8, 8), bool)
    p1[7, 0] = True
    mask = defect_mask([d1, d2], 32.0, project1=p1)
    assert mask[2, 3] and mask[7, 0] and not mask[5, 5]
    assert mask.sum() == 2
