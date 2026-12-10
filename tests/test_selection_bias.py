"""Selection bias near the clip threshold (Step 12 / 20.5)."""

import numpy as np

from hdr.merge import optimal_weights
from hdr.noise import PROJECT1_K, PROJECT1_SR2


def test_selection_bias():
    """Own-value gating biases low near hi; predicted-value gating stays unbiased."""
    rng = np.random.default_rng(7)
    hi = 1000.0
    t = 1.0
    # True mean sits just below hi so noise sometimes crosses.
    true = 0.97 * hi
    n = 40_000
    noise = rng.normal(0.0, 25.0, size=n)
    x = true + noise

    # Own-value test: keep only x < hi → survivors are biased low.
    own = x[x < hi]
    # Predicted test: inclusion from the known Φ (always keep here) → unbiased.
    pred_keep = np.full(n, True)  # t·Φ̃ = true < hi
    pred = x[pred_keep]

    own_bias = float(own.mean() - true)
    pred_bias = float(pred.mean() - true)
    assert own_bias < -1.0, f"own-value mean should be low, bias={own_bias}"
    assert abs(pred_bias) < 0.5, f"predicted gate should be unbiased, bias={pred_bias}"
    assert abs(own_bias) > 5 * abs(pred_bias)


def test_optimal_weights_use_prediction_not_noisy_x():
    """A noisy draw above hi still gets weight when the prediction is in range."""
    phi0 = np.full((4, 4), 200.0, dtype=np.float32)  # DN/s
    t = 4.0
    hi = 900.0  # predicted DN = 800 < hi
    # Noisy frame exceeds hi everywhere.
    frame = np.full((4, 4), 950.0, dtype=np.float32)
    w = optimal_weights(frame, t, phi0, PROJECT1_K, PROJECT1_SR2, lo=20.0, hi=hi)
    assert float(w.mean()) > 0.0
    # Hard saturation still kills the weight.
    w_hard = optimal_weights(
        frame, t, phi0, PROJECT1_K, PROJECT1_SR2, lo=20.0, hi=hi, clip_level=900.0
    )
    assert float(w_hard.max()) == 0.0
