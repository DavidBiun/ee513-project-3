"""Temporal PTC / noise-model fit (Step 9)."""

import numpy as np

from hdr.noise import (
    PROJECT1_K,
    PROJECT1_SR2,
    fit_stack_noise,
    low_gradient_mask,
    normalize_gains,
    project1_agrees,
    temporal_mean_var,
)


def _poisson_gaussian_stack(
    mean_map: np.ndarray,
    n: int,
    *,
    k: float = PROJECT1_K,
    sr2: float = PROJECT1_SR2,
    seed: int = 0,
) -> np.ndarray:
    """Synthetic (N,H,W) stack with Var ≈ K·μ + sr2 (no floor clip)."""
    rng = np.random.default_rng(seed)
    mu = np.asarray(mean_map, dtype=np.float64)
    # Electrons then back to DN: Var_DN = K·μ + sr2 with Poisson(μ/K)*K + N(0,sr2).
    electrons = np.maximum(mu / k, 0.0)
    frames = []
    for _ in range(n):
        shot = rng.poisson(electrons).astype(np.float64) * k
        read = rng.normal(0.0, np.sqrt(sr2), size=mu.shape)
        frames.append(shot + read)
    return np.stack(frames, axis=0).astype(np.float32)


def test_temporal_mean_var_matches_sample_stats():
    stack = np.arange(20, dtype=np.float64).reshape(5, 2, 2)
    mean, var = temporal_mean_var(stack)
    assert np.allclose(mean, stack.mean(axis=0))
    assert np.allclose(var, stack.var(axis=0, ddof=1))


def test_low_gradient_mask_rejects_edges():
    mean = np.zeros((32, 32), dtype=np.float64)
    mean[:, :] = 100.0
    mean[:, 16:] = 400.0  # step edge
    keep = low_gradient_mask(mean, grad_frac=0.05)
    # Flat regions kept; the column at the step is rejected.
    assert keep[:, 8].all()
    assert keep[:, 24].all()
    assert not keep[:, 16].all()


def test_normalize_gains_removes_a_uniform_dip():
    base = np.full((4, 16, 16), 100.0, dtype=np.float64)
    stack = base.copy()
    stack[0] *= 0.9
    gains = np.array([0.9, 1.0, 1.0, 1.0])
    fixed = normalize_gains(stack, gains)
    assert abs(fixed[0].mean() - 100.0) < 1e-9
    assert abs(fixed[1].mean() - 100.0) < 1e-9


def test_fit_stack_noise_recovers_project1_gain():
    # Smooth radiance ramp across an RGGB mosaic (no edges → all sites kept).
    h, w = 128, 128
    yy, xx = np.mgrid[0:h, 0:w]
    # Separate means per Bayer site so each plane has dynamic range.
    mean_map = 30.0 + 0.35 * xx + 0.15 * yy
    stack = _poisson_gaussian_stack(mean_map, n=40, seed=1)
    report = fit_stack_noise(stack, saturation=16000.0, grad_frac=0.2, min_count=50, n_bins=24)
    assert project1_agrees(report["fit"]) or abs(report["fit"]["K"] - PROJECT1_K) < 0.08
    # q should be consistent with zero on pure PG noise.
    assert abs(report["fit"]["q"]) < 5e-5 or abs(report["fit"]["q"]) < 3 * report["fit"]["q_se"]


def test_gain_dip_without_normalization_inflates_q():
    # Wide range of means (100 to 8000 DN) so q·μ² can be told apart from K·μ.
    h, w = 96, 192
    mean_map = np.repeat(np.geomspace(100.0, 8000.0, w)[None, :], h, axis=0)
    stack = _poisson_gaussian_stack(mean_map, n=24, seed=2)
    dipped = stack.copy()
    dipped[0] *= 0.9
    dipped[1] *= 0.92
    bad = fit_stack_noise(dipped, saturation=16000.0, gains=None, grad_frac=0.2, min_count=40)
    good = fit_stack_noise(
        dipped,
        saturation=16000.0,
        gains=[0.9, 0.92] + [1.0] * (len(dipped) - 2),
        grad_frac=0.2,
        min_count=40,
    )
    # Unnormalized dips produce a larger positive quadratic term.
    assert bad["fit"]["q"] > good["fit"]["q"]


def test_mean_binning_is_unbiased_and_median_is_low():
    """Many pixels, 20 frames: mean-binned K is within 1 % of truth; median-binned is ~3 % low."""
    from hdr.noise import fit_moments

    h, w = 256, 512
    mean_map = np.repeat(np.geomspace(40.0, 9000.0, w)[None, :], h, axis=0)
    stack = _poisson_gaussian_stack(mean_map, n=20, seed=5).astype(np.float64)
    mean, var = temporal_mean_var(stack)
    fit = fit_moments(mean, var, 20, saturation=16000.0, q_fixed=0.0, grad_frac=0.2, min_count=100)["fit"]
    assert abs(fit["K"] / PROJECT1_K - 1.0) < 0.01
    import hdr.noise as noise

    original = noise.bin_variance
    try:
        noise.bin_variance = lambda *a, **k: original(*a, **{**k, "statistic": "median"})
        low = fit_moments(mean, var, 20, saturation=16000.0, q_fixed=0.0, grad_frac=0.2, min_count=100)["fit"]
    finally:
        noise.bin_variance = original
    assert 0.94 < low["K"] / PROJECT1_K < 0.99


def test_fixed_q_recovers_gain_with_jitter():
    """1 % frame-to-frame gain jitter adds q·μ²; holding q at the realized jitter recovers K."""
    from hdr.noise import fit_moments

    rng = np.random.default_rng(7)
    h, w = 128, 384
    mean_map = np.repeat(np.geomspace(40.0, 9000.0, w)[None, :], h, axis=0)
    stack = _poisson_gaussian_stack(mean_map, n=30, seed=6).astype(np.float64)
    gains = rng.normal(1.0, 0.01, size=30)
    stack *= gains[:, None, None]
    mean, var = temporal_mean_var(stack)
    # Hold q at the realized jitter (what a stack measurement sees), not the nominal 1e-4:
    # 30 draws give about 7e-5, and K is very sensitive to that difference.
    q = float(np.var(gains, ddof=1))
    fit = fit_moments(mean, var, 30, saturation=16000.0, q_fixed=q, grad_frac=0.2, min_count=100)["fit"]
    assert abs(fit["K"] / PROJECT1_K - 1.0) < 0.02
    assert fit["q_fixed"]
