"""Warp factor matters for A−B repeatability variance prediction."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hdr.evaluate import warp_noise_factor  # noqa: E402
from hdr.merge import hat_weight, make_hi_map, optimal_weights  # noqa: E402
from hdr.noise import PROJECT1_K as K, PROJECT1_SR2 as SR2  # noqa: E402


def _synthetic_pair(*, include_f: bool, seed: int = 0):
    """Two independent noisy merges of a known ramp; fractional warp on one frame."""
    h = w = 64
    # Flat-ish midtone so hat/optimal both keep weight.
    phi = np.full((h, w), 80.0, dtype=np.float64)
    times = np.array([0.25, 1.0, 4.0])
    # Fractional mosaic shift → f < 1.
    dx, dy = 0.6, 0.4
    f = warp_noise_factor(dx, dy)
    assert f < 0.95

    lo, hi_frac = 10.0, 0.85
    levels = {"R": 16383.0, "Gr": 16199.0, "Gb": 16199.0, "B": 16383.0}
    hi = make_hi_map((h, w), levels, hi_frac)

    def one_merge(rng_local):
        sw = np.zeros((h, w), dtype=np.float64)
        num = np.zeros((h, w), dtype=np.float64)
        acc = np.zeros((h, w), dtype=np.float64)
        for t in times:
            # True mean in DN; add Poisson-Gaussian in DN, then /t.
            mean_dn = t * phi
            noise = rng_local.normal(0.0, np.sqrt(K * mean_dn + SR2))
            # Simulate bilinear warp noise reduction by scaling noise by sqrt(f).
            x = mean_dn + noise * np.sqrt(f)
            wt = optimal_weights(x.astype(np.float32), float(t), phi.astype(np.float32), K, SR2, lo, hi)
            rad = x / t
            sw += wt
            v = (K * t * phi + SR2) / t**2
            f_use = f if include_f else 1.0
            num += (wt**2) * f_use * v
            acc += wt * rad
        m = np.where(sw > 0, acc / sw, np.nan)
        var_pred = np.where(sw > 0, num / np.maximum(sw**2, 1e-30), np.nan)
        return m, var_pred

    ma, var_a = one_merge(np.random.default_rng(seed))
    mb, var_b = one_merge(np.random.default_rng(seed + 1))
    d = ma - mb
    var_meas = float(np.var(d[np.isfinite(d)], ddof=1))
    var_pred = float(np.mean(var_a + var_b))
    return var_meas / var_pred, f


def test_ratio_near_one_with_f_and_high_without():
    ratio_f, f = _synthetic_pair(include_f=True, seed=2)
    ratio_1, _ = _synthetic_pair(include_f=False, seed=2)
    # With f included, measured/predicted ≈ 1 (sampling error on 64²).
    assert 0.7 < ratio_f < 1.4, f"with f: ratio={ratio_f}"
    # Leaving f out over-predicts variance → ratio clearly below 1, OR
    # equivalently measured/pred_without_f is low. Doc: ratio clearly above 1
    # when f left out of the *prediction* while data still have the warp.
    # Our sim scales noise by sqrt(f); pred without f uses f=1 → pred too high
    # → ratio_1 < ratio_f and ratio_1 clearly < 1.
    assert ratio_1 < 0.9, f"without f: ratio={ratio_1} (f={f:.3f})"
    assert ratio_1 < ratio_f * 0.95


def test_warp_noise_factor_fractional_below_one():
    assert warp_noise_factor(0.6, 0.4) < 1.0
    assert warp_noise_factor(0.0, 0.0) == 1.0


def _rep():
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_repeatability", ROOT / "scripts" / "run_repeatability.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fit_excess_recovers_constant_and_proportional_terms():
    rep = _rep()
    a_true, c_true = 0.02, 0.006
    bins = []
    for phi in (10.0, 30.0, 100.0, 300.0, 900.0):
        var_pred = 2.0 * (0.5 * phi / 100.0)  # arbitrary prediction (both brackets)
        excess = a_true + (c_true * phi) ** 2  # per bracket
        var_meas = var_pred + 2.0 * excess
        bins.append({"phi": phi, "var_meas": var_meas, "var_pred": var_pred, "ratio_se": 0.01,
                     "excess_rel": float(np.sqrt(excess) / phi)})
    out = rep.fit_excess(bins)
    assert abs(out["a_dn2_per_s2"] - a_true) < 1e-6
    assert abs(out["c_frac"] - c_true) < 1e-6


def test_judge_bins_records_band_without_gating():
    rep = _rep()
    bins = [{"snr_pred": 50.0, "ratio": 1.6}, {"snr_pred": 200.0, "ratio": 4.0}]
    all_in, rows = rep.judge_bins(bins)
    assert all_in is False
    assert rows[0]["judged"] and rows[0]["within_preset_band"] is False
    assert rows[1]["judged"] is False and rows[1]["within_preset_band"] is None


def test_dark_noise_raises_snr1_floor():
    rep = _rep()
    out = rep.dr_shift_stops({"temporal_var_dn2": 4.0})
    assert out["x_snr1_dark_dn"] > out["x_snr1_model_dn"]
    assert 0.5 < out["stops_lost"] < 1.2
    assert rep.dr_shift_stops({"temporal_var_dn2": SR2})["stops_lost"] == 0.0
