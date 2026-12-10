"""Time-budget prediction (Step 20.6b) — on hold with Step 17."""

import pytest


def test_budget_prediction():
    """Monte Carlo of each strategy matches SNR_pred, including floor-clip bias."""
    pytest.skip(
        "on hold with Step 17 (time-budget experiment not shot); "
        "prediction tests deferred until ambition 4 is carried out"
    )
