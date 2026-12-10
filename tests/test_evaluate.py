"""Unit tests for Step 13 evaluation helpers."""

import numpy as np

from hdr.evaluate import (
    dynamic_range_stops,
    predicted_merge_variance,
    relative_rms,
    warp_noise_factor,
)


def test_warp_noise_factor_unwarped_is_one():
    assert warp_noise_factor(0.0, 0.0) == 1.0
    assert warp_noise_factor(0.05, 0.0) == 1.0  # below SKIP_PX


def test_warp_noise_factor_half_pixel_plane_shift():
    # Mosaic shift of 1 px → plane shift 0.5 → f = (0.5²+0.5²)^2 = 0.5² = 0.25
    assert abs(warp_noise_factor(1.0, 1.0) - 0.25) < 1e-9


def test_relative_rms_noise_correction():
    rng = np.random.default_rng(0)
    r = np.full((32, 32), 100.0)
    noise = rng.normal(0.0, 2.0, size=r.shape)
    m = r + noise
    # Tell the metric the reference residual matches the true noise → e ≈ 0.
    rv = np.full_like(r, 4.0)
    err = relative_rms(m, r, rv)
    assert err < 0.01


def test_predicted_variance_matches_inverse_sum_w_when_f_is_one():
    phi = np.full((8, 8), 40.0)
    t = np.array([1.0, 2.0, 4.0])
    k, sr2 = 0.4423, 1.01
    v = (k * t * 40.0 + sr2) / t**2
    w = (1.0 / v)[:, None, None] * np.ones((3, 8, 8))
    var = predicted_merge_variance(w, t, phi, k=k, sr2=sr2, f=np.ones(3))
    expect = 1.0 / w[:, 0, 0].sum()
    assert abs(float(var[0, 0]) - expect) / expect < 1e-6


def test_dynamic_range_stops_monotonic():
    rad = np.array([1.0, 2.0, 4.0, 8.0, 16.0])
    snr = np.array([0.5, 1.5, 5.0, 12.0, 20.0])
    out = dynamic_range_stops(snr, rad, bright_limit=16.0)
    assert out["snr_1"] > out["snr_10"]
    assert np.isfinite(out["snr_1"])


def _ref(radiance, t=1.0, role="ref_4s"):
    from hdr.evaluate import ReferenceStack

    return ReferenceStack(role=role, radiance=radiance.astype(np.float32),
                          variance=np.zeros_like(radiance, dtype=np.float32), t_ref=t, n_frames=1,
                          files=[], kept=[], dropped_blurred=[], dropped_dip=[], gains=[],
                          f_factors=[1.0], median_relative_residual=0.0)


def test_choose_patches_ignores_colour_balance_and_finds_flat_planes():
    """A flat scene under warm light (R ≫ B) is low-texture per plane; the old mixed-mosaic
    std/mean would have called it 40 % texture."""
    from hdr.evaluate import choose_patches

    h, w = 512, 512
    mosaic = np.empty((h, w))
    mosaic[0::2, 0::2], mosaic[0::2, 1::2], mosaic[1::2, 0::2], mosaic[1::2, 1::2] = 6000, 4000, 4000, 2000
    rng = np.random.default_rng(1)
    mosaic *= 1.0 + 0.002 * rng.standard_normal(mosaic.shape)
    patches = choose_patches({"ref_4s": _ref(mosaic)}, {"R": 16383, "Gr": 16199, "Gb": 16199, "B": 16383},
                             np.zeros((h, w), bool), n_per_plane=2)
    assert {p.channel for p in patches} == {"R", "Gr", "Gb", "B"}
    assert all(p.texture < 0.01 for p in patches)
    boxes = {p.box for p in patches}
    for a in boxes:  # chosen windows never touch
        for b in boxes - {a}:
            assert max(abs(a[0] - b[0]), abs(a[1] - b[1])) >= 128


def test_change_mask_flags_a_region_that_changed():
    from hdr.evaluate import change_mask

    base = np.full((128, 128), 500.0)
    later = base * 0.98  # global light change: not flagged
    later[64:96, 64:96] *= 0.85  # local change: flagged
    mask, info = change_mask([later], base, np.zeros(base.shape, bool), block=32, tol=0.05)
    assert mask[70, 70] and not mask[5, 5]
    assert abs(info["max_deviation"][0] - 0.15) < 0.01


def test_error_parts_splits_bias_and_scatter():
    from hdr.evaluate import error_parts

    rng = np.random.default_rng(2)
    r = np.full((64, 64), 100.0)
    m = 1.03 * r + rng.normal(0.0, 2.0, size=r.shape)
    parts = error_parts(m, r, np.zeros_like(r), np.ones(r.shape, bool))
    assert abs(parts["bias"] - 0.03) < 0.002
    assert abs(parts["scatter"] - 0.02) < 0.002
    assert abs(parts["e"] - np.hypot(0.03, 0.02)) < 0.002


def test_cross_check_finds_a_time_scale_offset():
    from hdr.evaluate import cross_check_references

    h = w = 256
    radiance = np.full((h, w), 300.0)
    refs = {"ref_4s": _ref(radiance, 4.0, "ref_4s"), "ref_30s": _ref(radiance * 0.99, 30.0, "ref_30s")}
    out = cross_check_references(refs, {"R": 16383, "Gr": 16199, "Gb": 16199, "B": 16383}, np.zeros((h, w), bool))
    pair = out["pairs"][0]
    assert abs(pair["median_ratio"] - 1 / 0.99) < 1e-6
    assert abs(out["time_scale_floor_pct"] - 1.0101) < 0.01
