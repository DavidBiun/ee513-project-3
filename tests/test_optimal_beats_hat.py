"""Optimal weights beat hat weights (Step 12 / 20.2)."""

import numpy as np

from hdr.merge import merge_hat, merge_hat_joint, merge_optimal, smooth_phi
from hdr.noise import PROJECT1_K, PROJECT1_SR2


def _pg_stack(phi: np.ndarray, times: np.ndarray, *, seed: int = 0) -> np.ndarray:
    """Poisson–Gaussian frames at known radiance (no floor clip)."""
    rng = np.random.default_rng(seed)
    k = PROJECT1_K
    sr = np.sqrt(PROJECT1_SR2)
    frames = []
    for t in times:
        mean = np.maximum(phi * t, 0.0)
        electrons = mean / k
        shot = rng.poisson(electrons).astype(np.float64) * k
        read = rng.normal(0.0, sr, size=mean.shape)
        frames.append((shot + read).astype(np.float32))
    return np.stack(frames, axis=0)


def test_optimal_beats_hat():
    """On one synthetic bracket, M3 RMS error is lower than M1 (and M2)."""
    h = w = 64
    times = np.array([1 / 8, 1 / 4, 1 / 2, 1.0, 2.0, 4.0, 8.0], dtype=np.float64)
    # Mild spatial structure so plane-wise smoothing is nontrivial.
    yy, xx = np.mgrid[0:h, 0:w]
    phi = (80.0 + 0.4 * xx + 0.2 * yy).astype(np.float32)
    stack = _pg_stack(phi, times, seed=3)
    hi = 12_000.0
    lo = 20.0

    m1 = merge_hat(stack, times, lo, hi)
    m2 = merge_hat_joint(stack, times, lo, hi)
    m3 = merge_optimal(stack, times, m2.radiance, PROJECT1_K, PROJECT1_SR2, lo, hi)

    def rms(est: np.ndarray) -> float:
        return float(np.sqrt(np.mean((est - phi) ** 2)))

    r1, r2, r3 = rms(m1.radiance), rms(m2.radiance), rms(m3.radiance)
    assert r3 < r1, f"M3 RMS {r3:.4f} should beat M1 {r1:.4f}"
    assert r3 <= r2 * 1.05, f"M3 RMS {r3:.4f} should not lose badly to M2 {r2:.4f}"
    assert m3.variance is not None
    assert np.nanmedian(m3.variance) > 0


def test_smooth_phi_is_per_plane():
    phi = np.zeros((8, 8), dtype=np.float32)
    phi[0, 0] = 100.0  # R only
    out = smooth_phi(phi, size=3)
    # R plane smoothed; Gr sibling at (0,1) stays 0 (different plane).
    assert out[0, 0] > 0
    assert out[0, 1] == 0.0
    assert out[2, 0] > 0  # neighbor on the R plane


def test_smooth_phi_ignores_defect_zeros():
    phi = np.full((8, 8), 100.0, dtype=np.float32)
    defect = np.zeros(phi.shape, dtype=bool)
    defect[4, 4] = True
    phi[4, 4] = 0.0  # the merge leaves defects at 0
    out = smooth_phi(phi, defect=defect)
    assert np.allclose(out, 100.0)  # neighbours not pulled low; the defect takes their mean
    plain = smooth_phi(phi)
    assert plain[2, 2] < 100.0  # without the mask the zero leaks into neighbours


def test_per_site_cuts_keep_other_channels_joint_blocks_drop_them():
    from hdr.merge import optimal_weights

    phi = np.full((4, 4), 100.0, dtype=np.float32)
    phi[0::2, 1::2] = 300.0  # Gr predicted above hi at t = 4; R, Gb, B below
    frame = phi * 4.0
    hi = 1000.0
    per_site = optimal_weights(frame, 4.0, phi, PROJECT1_K, PROJECT1_SR2, 20.0, hi)
    block = optimal_weights(frame, 4.0, phi, PROJECT1_K, PROJECT1_SR2, 20.0, hi, joint="block")
    assert (per_site[0::2, 1::2] == 0).all() and (per_site[0::2, 0::2] > 0).all()
    assert (block == 0).all()


def test_m3_removes_the_selection_bias_of_a_hard_own_value_cut():
    """Long frame at 0.99·hi: equal weights (B3) cut on the pixel's own value, so the
    survivors are biased low (about -0.05 %); M3 cuts on the smoothed prediction and is
    unbiased. The effect is real but small at these thresholds (hat weights, which fall
    to zero smoothly at hi, are biased by only about -0.02 %)."""
    from hdr.merge import merge_equal

    times = np.array([1.0, 4.0])
    hi = 10_000.0
    phi = np.full((256, 256), 0.99 * hi / 4.0, dtype=np.float32)
    stack = _pg_stack(phi, times, seed=12)
    b3 = merge_equal(stack, times, 20.0, hi)
    m3 = merge_optimal(stack, times, b3.radiance, PROJECT1_K, PROJECT1_SR2, 20.0, hi)
    bias_b3 = float(np.mean(b3.radiance) / phi[0, 0] - 1.0)
    bias_m3 = float(np.mean(m3.radiance) / phi[0, 0] - 1.0)
    assert bias_b3 < -2e-4, bias_b3
    assert abs(bias_m3) < 1e-4, bias_m3
