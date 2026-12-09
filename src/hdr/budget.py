"""Time-budget strategies, SNR prediction, and the photon-count map (Step 17)."""

from __future__ import annotations

import numpy as np


def snr_predicted(phi: np.ndarray, times_s: np.ndarray, read_noise_e: float = 2.27) -> np.ndarray:
    """Predicted SNR for frames that do not clip at radiance ``phi`` (electrons/s)."""
    raise NotImplementedError("hdr.budget.snr_predicted")


def floor_clip_bias(phi: np.ndarray, times_s: np.ndarray) -> np.ndarray:
    """RMS contribution of ``E[max(0, x)]`` for the D5200 black-floor clip."""
    raise NotImplementedError("hdr.budget.floor_clip_bias")


def photon_map(radiance_dn_per_s: np.ndarray, k_dn_per_e: float = 0.4423) -> np.ndarray:
    """Photoelectrons per second per pixel. Not photons."""
    raise NotImplementedError("hdr.budget.photon_map")
