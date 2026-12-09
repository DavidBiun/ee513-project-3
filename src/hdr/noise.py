"""Temporal photon-transfer fit on reference stacks (Step 9)."""

from __future__ import annotations

import numpy as np


def fit_stack_noise(stack: np.ndarray) -> dict[str, float]:
    """Fit ``Var = K*mu + sr2 + q*mu^2`` on low-gradient pixels.

    Compare ``K`` with 0.4423 and ``sr2`` with about 1.01 DN^2. The caller
    decides whether to keep the Project 1 constants.
    """
    raise NotImplementedError("hdr.noise.fit_stack_noise")
