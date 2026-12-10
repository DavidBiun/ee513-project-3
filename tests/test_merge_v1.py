"""Merge baselines and hat weights (Step 10)."""

import numpy as np

from hdr.merge import (
    WeightedMerge,
    hat_weight,
    make_hi_map,
    merge_equal,
    merge_hat,
    merge_oracle,
    merge_single,
    merge_weighted,
    middle_index,
)


def _ramp_bracket(n: int = 5, h: int = 32, w: int = 32):
    """Known radiance Φ=100 DN/s; frames x = clip(Φ·t, 0, 1000)."""
    phi = 100.0
    times = np.array([0.25, 0.5, 1.0, 2.0, 4.0][:n], dtype=np.float64)
    stack = np.stack([np.full((h, w), phi * t, dtype=np.float32) for t in times])
    # Bright corner that clips in long frames.
    stack[:, :4, :4] = np.minimum(stack[:, :4, :4] * 50.0, 1000.0)
    return stack, times, phi


def test_middle_index_picks_the_metered_exposure():
    assert middle_index([1 / 60, 1 / 4, 1.0, 4.0, 30.0]) == 2


def test_hat_weight_peaks_at_midpoint():
    x = np.array([10.0, 55.0, 100.0])
    w = hat_weight(x, lo=10.0, hi=100.0)
    assert w[0] == 0.0 and w[2] == 0.0
    assert abs(w[1] - 1.0) < 1e-9


def test_merge_single_is_frame_over_time():
    stack, times, phi = _ramp_bracket()
    mid = middle_index(times)
    result = merge_single(stack, times)
    assert result.method == "B1"
    assert abs(result.meta["t"] - times[mid]) < 1e-12
    assert np.allclose(result.radiance[8:, 8:], phi, rtol=1e-5)


def test_merge_equal_and_hat_recover_unclipped_radiance():
    stack, times, phi = _ramp_bracket()
    lo, hi = 20.0, 800.0
    equal = merge_equal(stack, times, lo, hi)
    hat = merge_hat(stack, times, lo, hi)
    # Flat midtones: every in-range frame sees the same Φ.
    assert np.allclose(equal.radiance[8:, 8:], phi, rtol=1e-4)
    assert np.allclose(hat.radiance[8:, 8:], phi, rtol=1e-4)
    assert equal.covered_fraction > 0.9
    assert hat.covered_fraction > 0.9


def test_zero_weight_sites_are_filled_from_the_shortest_frame():
    # Only the shortest frame is unclipped on the bright corner; longer ones hit hi.
    h = w = 16
    times = np.array([0.01, 1.0, 10.0])
    phi = np.full((h, w), 50.0)
    phi[:2, :2] = 200_000.0  # clips everything except maybe short? 200000*0.01=2000 > hi
    stack = np.stack([phi * t for t in times]).astype(np.float32)
    stack = np.clip(stack, 0, 1000)
    result = merge_hat(stack, times, lo=20.0, hi=800.0)
    assert result.filled[:2, :2].all()
    # Fill uses shortest frame / t_short.
    assert np.allclose(result.radiance[:2, :2], stack[0, :2, :2] / times[0])


def test_make_hi_map_is_per_channel():
    hi = make_hi_map((4, 4), {"R": 1000, "Gr": 800, "Gb": 800, "B": 1000}, hi_fraction=0.5)
    assert hi[0, 0] == 500  # R
    assert hi[0, 1] == 400  # Gr
    assert hi[1, 0] == 400  # Gb
    assert hi[1, 1] == 500  # B


def test_merge_oracle_picks_the_best_frame_per_patch():
    h = w = 32
    times = np.array([0.25, 0.5, 1.0, 2.0, 4.0])
    phi = 100.0
    stack = np.stack([np.full((h, w), phi * t, dtype=np.float32) for t in times])
    # Corrupt frame 0 on the left patch; frame 2 on the right patch.
    stack = stack.copy()
    stack[0, :, :16] *= 1.5
    stack[2, :, 16:] *= 0.5
    reference = np.full(stack.shape[1:], phi, dtype=np.float64)
    patches = [(0, 0, 32, 16), (0, 16, 32, 32)]
    result = merge_oracle(stack, times, reference, patches)
    assert result.meta["patches"][0]["index"] != 0
    assert result.meta["patches"][1]["index"] != 2
    assert np.allclose(result.radiance, phi, rtol=1e-4)


def test_dark_zero_weight_sites_are_filled_from_the_longest_frame():
    times = np.array([0.01, 1.0, 10.0])
    phi = np.full((8, 8), 50.0)
    phi[:2, :2] = 1.0  # 10 DN in the longest frame: below lo everywhere
    stack = np.stack([phi * t for t in times]).astype(np.float32)
    result = merge_hat(stack, times, lo=20.0, hi=800.0)
    assert result.filled[:2, :2].all()
    assert np.allclose(result.radiance[:2, :2], stack[2, :2, :2] / times[2])
    assert result.meta["n_fill_dark"] == 4 and result.meta["n_fill_bright"] == 0


def test_clipped_sites_are_marked_as_lower_bounds():
    times = np.array([0.01, 1.0, 10.0])
    phi = np.full((8, 8), 50.0)
    phi[:2, :2] = 200_000.0  # 2000 DN in the shortest frame: clipped at 1000
    phi[2:4, :2] = 90_000.0  # 900 DN in the shortest frame: above hi, below saturation
    stack = np.clip(np.stack([phi * t for t in times]), 0, 1000).astype(np.float32)
    result = merge_hat(stack, times, lo=20.0, hi=800.0, clip_level=999.0)
    assert result.clipped[:2, :2].all() and not result.clipped[2:4, :2].any()
    assert result.meta["n_fill_clipped"] == 4 and result.meta["n_fill_above_hi_only"] == 4
    b1 = merge_single(stack, times, 1, clip_level=999.0, hi=800.0)
    assert b1.clipped[:4, :2].all() and b1.meta["n_clipped"] == 8


def test_defect_sites_get_zero_weight_and_no_fill():
    stack, times, phi = _ramp_bracket()
    defect = np.zeros(stack.shape[1:], dtype=bool)
    defect[10, 10] = True
    stack = stack.copy()
    stack[:, 10, 10] = 999.0  # a hot pixel that would otherwise pull the merge
    result = merge_hat(stack, times, 20.0, 800.0, defect=defect)
    assert result.weight_sum[10, 10] == 0 and not result.filled[10, 10]
    assert np.allclose(result.radiance[8:, 8:][~defect[8:, 8:]], phi, rtol=1e-4)


def test_streamed_frames_match_the_stacked_merge():
    rng = np.random.default_rng(3)
    times = np.array([0.25, 0.5, 1.0, 2.0, 4.0])
    stack = (rng.uniform(5, 400, size=(1, 16, 16)) * times[:, None, None]).astype(np.float32)
    whole = merge_hat(stack, times, 20.0, 800.0)
    streamed = merge_hat(iter(list(stack)), times, 20.0, 800.0)
    by_array = merge_weighted(stack, times, hat_weight(stack, 20.0, 800.0))
    acc = WeightedMerge(times, lambda x, i: hat_weight(x, 20.0, 800.0))
    for i in (3, 0, 4, 1, 2):  # order does not matter
        acc.add(stack[i], i)
    for other in (streamed, by_array, acc.finish()):
        assert np.allclose(other.radiance, whole.radiance, rtol=1e-5)


def test_hat_merge_is_less_noisy_than_the_middle_frame():
    """Poisson-Gaussian frames at 40 DN/s: M1 averages several exposures, B1 has one."""
    from hdr.noise import PROJECT1_K, PROJECT1_SR2

    rng = np.random.default_rng(4)
    times = np.array([1 / 60, 1 / 4, 1.0, 4.0, 30.0])
    phi = 40.0
    frames = []
    for t in times:
        mean = phi * t
        x = rng.poisson(mean / PROJECT1_K, size=(64, 64)) * PROJECT1_K
        frames.append(x + rng.normal(0.0, np.sqrt(PROJECT1_SR2), size=x.shape))
    stack = np.stack(frames).astype(np.float32)
    b1 = merge_single(stack, times)
    m1 = merge_hat(stack, times, 20.0, 11_000.0)
    assert np.std(m1.radiance) < 0.3 * np.std(b1.radiance)
    assert abs(np.mean(m1.radiance) / phi - 1.0) < 0.01
