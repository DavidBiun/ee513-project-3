# Vendored from project_2/src/imaging/photon_transfer.py (course repo 6355499).
"""Photon transfer curve math shared by the simulation check and the camera measurement.

The model from lecture 5 is

    Var[D] = K (E[D] - B) + K^2 sigma_r^2

so a line fitted to variance against mean has slope K, in digital numbers per electron,
and intercept K^2 sigma_r^2. Black level is subtracted from the mean only.

Pair variance is half the variance of the difference of two frames, which cancels
fixed-pattern noise. Single-frame variance is the variance of the first frame, which
still contains it. Both match notebooks/05_photon_transfer.ipynb.
"""

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats

PATCH = 128


@dataclass
class LineFit:
    slope: float
    intercept: float
    slope_se: float
    intercept_se: float
    used: np.ndarray
    read_noise: float
    read_noise_se: float
    cov: np.ndarray


def center_patch(plane, size=PATCH):
    """The central size-by-size block. The plane is already one Bayer color."""
    plane = np.asarray(plane)
    h, w = plane.shape[:2]
    if h < size or w < size:
        raise ValueError(f"plane is {w}x{h}, smaller than a {size}x{size} patch")
    r0 = (h - size) // 2
    c0 = (w - size) // 2
    return plane[r0:r0 + size, c0:c0 + size]


def pair_stats(a, b, black):
    """Mean signal and the two variances for one exposure pair.

    a and b are digital numbers. black is subtracted from the mean only.
    Returns (signal, pair_variance, single_frame_variance).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    signal = (a.mean() + b.mean()) / 2.0 - black
    var_pair = np.var(a - b) / 2.0
    var_single = np.var(a)
    return float(signal), float(var_pair), float(var_single)


def broad_residual(a, b, box=8):
    """How much of the pair difference lives on scales larger than `box` pixels.

    A mottled pattern that changed between the two frames is broad. Photon noise
    is not. The fraction is measured on the interior, away from the box edge,
    and the second return is the pair variance of what remains.
    """
    from scipy.ndimage import uniform_filter

    difference = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    fine = difference - uniform_filter(difference, size=box, mode="reflect")
    interior = np.s_[box:-box, box:-box]
    raw_var = float(np.var(difference[interior]))
    fine_var = float(np.var(fine[interior]))
    if raw_var == 0.0:
        return 0.0, 0.0
    return 1.0 - fine_var / raw_var, fine_var / 2.0


def registration_drop(a, b, radius=6, crop=192):
    """Best integer shift of b onto a, and how many times the difference variance falls.

    A return near 1 means sliding one frame does not cancel the residual.
    """
    def one_way(fixed, moving):
        y0 = fixed.shape[0] // 2 - crop // 2
        x0 = fixed.shape[1] // 2 - crop // 2
        reference = fixed[y0:y0 + crop, x0:x0 + crop]
        base = float(np.var(reference - moving[y0:y0 + crop, x0:x0 + crop]))
        best, at = base, (0, 0)
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                other = moving[y0 + dy:y0 + crop + dy, x0 + dx:x0 + crop + dx]
                variance = float(np.var(reference - other))
                if variance < best:
                    best, at = variance, (dy, dx)
        return at, (base / best if best > 0.0 else 1.0)

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    forward = one_way(a, b)
    backward = one_way(b, a)
    return forward if forward[1] >= backward[1] else backward


def fit_ptc(mean, var, saturation, frac=0.7, min_mean=0.0, exclude=None, weighted=True):
    """Line through variance against mean, from min_mean up to frac of saturation.

    saturation is white level minus black level, in digital numbers. exclude is
    a boolean mask of pairs to leave out. Weighted, each point counts by
    1 / variance, because the standard error of a variance estimated from n
    pixels is variance * sqrt(2 / (n - 1)); unweighted, the brightest points
    decide the slope. Standard errors are scaled by the scatter about the line.
    Read noise is sqrt(intercept) / slope when the intercept is positive.
    """
    mean = np.asarray(mean, dtype=float)
    var = np.asarray(var, dtype=float)
    used = (mean > min_mean) & (mean < saturation * frac) & (var > 0)
    if exclude is not None:
        used &= ~np.asarray(exclude, dtype=bool)
    if int(used.sum()) < 3:
        raise ValueError("need at least three points below the saturation cut to fit a line")
    weights = 1.0 / var[used] if weighted else None
    coef, cov = np.polyfit(mean[used], var[used], 1, w=weights, cov=True)
    slope, intercept = (float(coef[0]), float(coef[1]))
    read, read_se = _read_noise(slope, intercept, cov)
    return LineFit(
        slope=slope,
        intercept=intercept,
        slope_se=float(np.sqrt(cov[0, 0])),
        intercept_se=float(np.sqrt(cov[1, 1])),
        used=used,
        read_noise=read,
        read_noise_se=read_se,
        cov=cov,
    )


def _read_noise(slope, intercept, cov):
    if slope <= 0 or intercept <= 0:
        return 0.0, float("nan")
    read = np.sqrt(intercept) / slope
    d_slope = -np.sqrt(intercept) / slope ** 2
    d_intercept = 0.5 / (np.sqrt(intercept) * slope)
    var = (d_slope ** 2 * cov[0, 0] + d_intercept ** 2 * cov[1, 1]
           + 2 * d_slope * d_intercept * cov[0, 1])
    return float(read), float(np.sqrt(max(var, 0.0)))


def ratio_below_gain(mean, var, gain, n_pixels, used):
    """Pairs whose var/mean sits below the gain by more than two standard errors.

    Every noise term adds variance, so var/mean cannot be below K. The standard
    error of each ratio is the ratio times sqrt(2 / (n - 1)).
    """
    ratio = np.asarray(var, dtype=float) / np.asarray(mean, dtype=float)
    se = ratio * np.sqrt(2.0 / (n_pixels - 1))
    return np.asarray(used, dtype=bool) & (ratio < gain - 2.0 * se)


def full_well(white, black, gain):
    """Electrons at saturation: (white - black) / K."""
    return (white - black) / gain


def dynamic_range_stops(white, black, fit):
    """log2 of full well over rms read noise.

    The gain cancels: (white-black)/K divided by sqrt(intercept)/K is
    (white-black)/sqrt(intercept). The uncertainty is propagated from the intercept.
    """
    if fit.intercept <= 0:
        return float("nan"), float("nan")
    span = white - black
    stops = float(np.log2(span / np.sqrt(fit.intercept)))
    # d(log2(span/sqrt(c)))/dc = -1 / (2 c ln 2)
    d_c = -1.0 / (2.0 * fit.intercept * np.log(2.0))
    se = abs(d_c) * fit.intercept_se
    return stops, float(se)


def snr(mu_electrons, read_noise):
    """SNR = mu / sqrt(mu + sigma_r^2), with mu in electrons."""
    mu = np.asarray(mu_electrons, dtype=float)
    return mu / np.sqrt(mu + read_noise ** 2)


def knee_electrons(read_noise):
    """Where the photon-noise and read-noise regimes meet: mu = sigma_r^2."""
    return float(read_noise ** 2)


def clipped_gaussian(values, hi=6):
    """Mean and width of a Gaussian that was rounded to integers and clipped at 0.

    Bins run from 0 through hi. The 0 bin holds every latent value below 0.5.
    Values above hi are the hot-pixel tail and are left out of the fit, and the
    likelihood is conditioned on landing in the kept bins. Returns
    mu, sigma, mu_se, sigma_se, in digital numbers.
    """
    values = np.asarray(values).ravel()
    kept = values[values <= hi]
    if kept.size < 10:
        raise ValueError("not enough unclipped samples to fit a clipped Gaussian")
    counts = np.bincount(kept.astype(np.int64), minlength=int(hi) + 1).astype(float)
    return clipped_gaussian_counts(counts)


def clipped_gaussian_counts(counts):
    """Same fit as clipped_gaussian, from a histogram of bins 0, 1, ..., hi."""
    counts = np.asarray(counts, dtype=float)
    hi = len(counts) - 1
    if counts.sum() < 10:
        raise ValueError("not enough unclipped samples to fit a clipped Gaussian")
    ks = np.arange(hi + 1)

    def nll(theta):
        mu, sigma = theta
        if sigma <= 0.05:
            return 1e12
        upper = stats.norm.cdf((ks + 0.5 - mu) / sigma)
        lower = stats.norm.cdf((ks - 0.5 - mu) / sigma)
        lower[0] = 0.0
        mass = np.clip(upper - lower, 1e-300, None)
        log_norm = stats.norm.logcdf((hi + 0.5 - mu) / sigma)
        return -float(np.sum(counts * (np.log(mass) - log_norm)))

    start = optimize.minimize(nll, np.array([0.0, 1.0]), method="Nelder-Mead")
    mu, sigma = (float(start.x[0]), float(start.x[1]))
    se = _fit_se(nll, np.array([mu, sigma]))
    return mu, sigma, se[0], se[1]


def _fit_se(nll, theta):
    """Standard errors from the curvature of the negative log likelihood."""
    se = []
    for i in range(len(theta)):
        step = 1e-4 * max(abs(theta[i]), 1.0)
        plus, minus = theta.copy(), theta.copy()
        plus[i] += step
        minus[i] -= step
        curve = (nll(plus) - 2.0 * nll(theta) + nll(minus)) / step ** 2
        se.append(float(1.0 / np.sqrt(curve)) if curve > 0 else float("nan"))
    return se


def dark_current(times_s, means_dn, gain, gain_se=0.0):
    """Slope of mean digital numbers against exposure time, converted by the gain.

    Returns a dict. If the slope is within two standard errors of zero, rate is None
    and upper_bound is slope + 2 s.e., floored at zero, in electrons per second.
    """
    times_s = np.asarray(times_s, dtype=float)
    means_dn = np.asarray(means_dn, dtype=float)
    if len(times_s) < 3 or np.unique(times_s).size < 2:
        raise ValueError("need dark frames at two or more exposure times")
    coef, cov = np.polyfit(times_s, means_dn, 1, cov=True)
    slope, intercept = float(coef[0]), float(coef[1])
    slope_se = float(np.sqrt(cov[0, 0]))
    # electrons per second, with the gain uncertainty folded in
    rate = slope / gain
    rate_se = float(np.sqrt((slope_se / gain) ** 2 + (slope * gain_se / gain ** 2) ** 2))
    consistent_with_zero = slope < 2.0 * slope_se
    upper = max(slope + 2.0 * slope_se, 0.0) / gain
    return {
        "slope_dn_per_s": slope,
        "slope_se_dn_per_s": slope_se,
        "intercept_dn": intercept,
        "rate_e_per_s": None if consistent_with_zero else float(rate),
        "rate_se_e_per_s": None if consistent_with_zero else rate_se,
        "upper_bound_e_per_s": float(upper) if consistent_with_zero else None,
        "consistent_with_zero": consistent_with_zero,
    }
