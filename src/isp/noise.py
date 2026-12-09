# Vendored from project_2/src/isp/noise.py (course repo 6355499).
"""Poisson-Gaussian noise from the Project 1 photon-transfer fit."""

from __future__ import annotations

import numpy as np


def add_poisson_gaussian(
    clean: np.ndarray,
    *,
    gain_dn_per_e: float,
    read_noise_e: float,
    white_dn: float,
    black_dn: float = 0.0,
    iso: float = 100.0,
    iso_ref: float = 100.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Add measured sensor noise to a black-subtracted [0, 1] image.

    Model: electrons = mu_dn / K, then
    noisy_dn = K * (Poisson(electrons) + Normal(0, sigma_read_e)).

    Gain scales with ISO / iso_ref (Project 1 fit was at ISO 100). Read noise
    in electrons is held fixed. Output is clipped to [0, 1].
    """
    rng = rng or np.random.default_rng()
    clean = np.asarray(clean, dtype=np.float64)
    k = float(gain_dn_per_e) * (float(iso) / float(iso_ref))
    span = float(white_dn - black_dn)
    mu_dn = np.clip(clean, 0.0, 1.0) * span
    electrons = np.maximum(mu_dn / max(k, 1e-12), 0.0)
    shot = rng.poisson(electrons).astype(np.float64)
    read = rng.normal(0.0, float(read_noise_e), size=electrons.shape)
    noisy_dn = k * (shot + read)
    return np.clip(noisy_dn / span, 0.0, 1.0)


def add_poisson_gaussian_dn(
    mosaic_dn: np.ndarray,
    *,
    gain_dn_per_e: float,
    read_noise_e: float,
    white_dn: float,
    black_dn: float = 0.0,
    iso: float = 100.0,
    iso_ref: float = 100.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Add PG noise in raw DN (Bayer or RGB); returns noisy DN.

    This is the sensor-domain path used for Part B training pairs: noise on the
    mosaic, then the same black/shading/WB/demosaic chain as evaluation.
    """
    black = float(black_dn)
    white = float(white_dn)
    span = max(white - black, 1e-12)
    dn = np.asarray(mosaic_dn, dtype=np.float64)
    # PG fit is in DN above black; normalize, noise with black=0, then restore.
    clean_norm = np.clip((dn - black) / span, 0.0, 1.0)
    noisy_norm = add_poisson_gaussian(
        clean_norm,
        gain_dn_per_e=gain_dn_per_e,
        read_noise_e=read_noise_e,
        white_dn=span,
        black_dn=0.0,
        iso=iso,
        iso_ref=iso_ref,
        rng=rng,
    )
    return np.clip(noisy_norm * span + black, black, white)
