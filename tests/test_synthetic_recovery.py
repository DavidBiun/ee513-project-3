"""Synthetic recovery (Step 20.1).

A known radiance ramp of about 20 stops, exposed at known times with
``add_poisson_gaussian_dn``, clipped at 0 and saturation. M3 must recover it
within 3x the predicted std everywhere it has weight.
"""

import pytest


def test_synthetic_recovery():
    """M3 recovers the ramp within 3x predicted std on weighted sites."""
    pytest.skip("stub: synthetic recovery is not implemented")
