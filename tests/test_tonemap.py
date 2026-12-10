"""Tone-map sanity checks (Step 15 / Step 20.6)."""

import numpy as np

from hdr.tonemap import durand, reinhard, restore_color, srgb_encode


def test_reinhard_in_unit_interval_and_monotonic():
    """Reinhard output is in [0, 1] and monotonic in input luminance."""
    # Grey ramp: each row a constant radiance.
    levels = np.logspace(1, 4, 16)
    rgb = np.zeros((16, 8, 3), dtype=np.float64)
    for i, v in enumerate(levels):
        rgb[i, :, :] = v
    out = reinhard(rgb)
    assert out.shape == rgb.shape
    assert float(out.min()) >= 0.0
    assert float(out.max()) <= 1.0 + 1e-9
    row_L = out.mean(axis=(1, 2))
    assert np.all(np.diff(row_L) >= -1e-9)


def test_durand_robust_to_one_extreme_pixel():
    """Compression uses robust percentiles: one extreme pixel must not change elsewhere."""
    rng = np.random.default_rng(0)
    base = np.exp(rng.normal(5.0, 0.3, size=(64, 64, 3))).astype(np.float64)
    a = durand(base, downsample=1)
    spiked = base.copy()
    spiked[0, 0, :] = 1e12
    b = durand(spiked, downsample=1)
    # Away from the spike and its bilateral neighbourhood, results match.
    assert np.allclose(a[20:44, 20:44], b[20:44, 20:44], rtol=1e-3, atol=1e-3)


def test_durand_k_capped_on_low_contrast():
    """On a low-contrast image, k must not exceed 1 (no contrast expansion)."""
    rgb = np.full((32, 32, 3), 100.0, dtype=np.float64)
    rgb += np.linspace(-5.0, 5.0, 32)[None, :, None]
    _, meta = durand(rgb, downsample=1, target_contrast=100.0, return_meta=True)
    assert meta["k"] <= 1.0 + 1e-12


def test_color_restore_keeps_hue_at_s1():
    """At s = 1, channel ratios match the input (hue preserved)."""
    rgb = np.array([[[2.0, 4.0, 1.0], [10.0, 5.0, 5.0]]], dtype=np.float64)
    L = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    L_d = np.full_like(L, 0.5)
    out = restore_color(rgb, L, L_d, saturation=1.0)
    # out / L_d == rgb / L
    ratio_in = rgb / L[..., None]
    ratio_out = out / L_d[..., None]
    assert np.allclose(ratio_in, ratio_out, rtol=1e-9)


def test_srgb_encode_keeps_hue_when_over_one():
    """If a channel exceeds 1, all three are scaled by the max (hue kept)."""
    rgb = np.array([[[2.0, 1.0, 0.5]]], dtype=np.float64)
    # Pre-OETF linear after gamut: should be [1, 0.5, 0.25]
    # Check via inverse: encode then compare ratios of linearised values is hard;
    # instead inspect that the encoded channels keep R > G > B order and R at white.
    out = srgb_encode(rgb)
    assert out.shape == (1, 1, 3)
    assert abs(float(out[0, 0, 0]) - 1.0) < 1e-9
    # Linear ratios after gamut scale: G/R = 0.5, B/R = 0.25
    # Encoded: apply OETF to those.
    expected_g = 1.055 * (0.5 ** (1 / 2.4)) - 0.055
    expected_b = 1.055 * (0.25 ** (1 / 2.4)) - 0.055
    assert abs(float(out[0, 0, 1]) - expected_g) < 1e-9
    assert abs(float(out[0, 0, 2]) - expected_b) < 1e-9


def test_srgb_encode_transfer_points():
    """sRGB OETF matches the standard at a few points (after gamut)."""
    x = np.array([[[0.0, 0.0031308, 0.5]]], dtype=np.float64)
    out = srgb_encode(x)[0, 0]
    assert abs(float(out[0]) - 0.0) < 1e-12
    assert abs(float(out[1]) - 0.0031308 * 12.92) < 1e-12
    expected = 1.055 * (0.5 ** (1 / 2.4)) - 0.055
    assert abs(float(out[2]) - expected) < 1e-12


def test_durand_white_point_clips_about_one_per_mille():
    """White is anchored on the final output's 99.9th percentile, so ~0.1 % of pixels clip
    even when the base needs no compression (k = 1) and detail rides on the brightest base."""
    from hdr.tonemap import durand

    rng = np.random.default_rng(3)
    h, w = 400, 600
    yy, xx = np.mgrid[0:h, 0:w]
    base = 10 ** (1.0 + 1.2 * xx / w)  # smooth 1.2-decade ramp: k stays 1
    texture = 10 ** (0.08 * rng.standard_normal((h, w)))  # fine detail on top
    L = base * texture
    rgb = np.repeat(L[..., None], 3, axis=-1)
    out, meta = durand(rgb, return_meta=True)
    assert meta["k"] == 1.0
    clipped = float((out.max(axis=-1) >= 0.999).mean())
    assert 0.0002 < clipped < 0.003, clipped
