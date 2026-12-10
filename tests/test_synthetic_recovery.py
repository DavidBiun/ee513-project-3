"""Synthetic recovery (Step 20.1)."""

import numpy as np

from hdr.merge import merge_optimal, smooth_phi, merge_hat_joint
from hdr.noise import PROJECT1_K, PROJECT1_READ_DN, PROJECT1_SR2
from isp.noise import add_poisson_gaussian_dn


def test_synthetic_recovery():
    """M3 recovers a ~20-stop radiance ramp within 3× predicted std on weighted sites."""
    h, w = 32, 256
    # Log-spaced radiance spanning ~20 stops (1 … ~1e6 DN/s).
    ramp = np.logspace(0, 6, w, dtype=np.float64)
    phi = np.tile(ramp, (h, 1)).astype(np.float32)
    times = np.array([1 / 64, 1 / 16, 1 / 4, 1.0, 4.0, 16.0, 64.0], dtype=np.float64)
    sat = 16000.0
    rng = np.random.default_rng(0)
    read_e = float(PROJECT1_READ_DN / PROJECT1_K)
    frames = []
    for t in times:
        clean = phi * t
        noisy = add_poisson_gaussian_dn(
            clean,
            gain_dn_per_e=PROJECT1_K,
            read_noise_e=read_e,
            white_dn=sat,
            black_dn=0.0,
            rng=rng,
        )
        frames.append(np.clip(noisy, 0.0, sat).astype(np.float32))
    stack = np.stack(frames, axis=0)

    lo, hi = 10.0, 0.85 * sat
    m2 = merge_hat_joint(stack, times, lo, hi)
    m3 = merge_optimal(stack, times, m2.radiance, PROJECT1_K, PROJECT1_SR2, lo, hi)
    assert m3.variance is not None
    err = np.abs(m3.radiance - phi)
    pred = np.sqrt(np.maximum(m3.variance, 0.0))
    # Sites with weight (finite variance) must recover within 3× predicted std.
    good = np.isfinite(pred) & (pred > 0) & (~m3.filled)
    # Allow a few outliers from Poisson tails: ≥99 % of sites within 3σ.
    within = err[good] <= 3.0 * pred[good]
    assert float(np.mean(within)) >= 0.99, (
        f"only {100 * np.mean(within):.1f}% of weighted sites within 3σ "
        f"(median |err|/σ = {np.median(err[good] / pred[good]):.2f})"
    )
