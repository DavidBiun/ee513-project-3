"""Paired vs unpaired significance on synthetic shared-noise patch errors."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from paired_eval import paired_delta  # noqa: E402


def test_paired_detects_fixed_difference_unpaired_does_not():
    """Large common component; fixed 0.05 pp advantage for X.

    Unpaired two-sample test on the levels is not significant; the paired CI
    excludes 0 and contains 0.05.
    """
    rng = np.random.default_rng(0)
    common = 0.02 + 0.015 * rng.standard_normal(14)  # shared patch variation
    ey = np.abs(common)  # Y (e.g. M1)
    ex = ey - 0.0005  # X lower by 0.05 pp (= 0.0005 in fraction)
    # Unpaired: Welch on the two level lists.
    t_un, p_un = stats.ttest_ind(ex, ey, equal_var=False)
    assert p_un > 0.05, f"unpaired should not be significant, got p={p_un}"

    d = paired_delta(ex, ey)
    assert d["n"] == 14
    assert d["ci_high"] <= 0.0  # excludes / touches 0 only from below (δ = e_x − e_y < 0)
    assert abs(d["mean"] + 0.05) < 1e-12
    assert d["ci_low"] - 1e-12 <= -0.05 <= d["ci_high"] + 1e-12


def test_paired_ci_contains_zero_when_identical():
    e = np.linspace(0.005, 0.02, 14)
    d = paired_delta(e, e.copy())
    assert d["mean"] == 0.0
    assert d["ci_low"] <= 0.0 <= d["ci_high"]
    assert d["wilcoxon_p"] == 1.0
