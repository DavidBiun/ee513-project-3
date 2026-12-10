"""Temporal photon-transfer fit on reference stacks (Step 9).

Per color plane: temporal mean and sample variance (N − 1), keep low-gradient
sites so residual tripod vibration does not turn texture into fake noise, bin
by mean (mean variance per bin: the median of a sample variance is biased low by
about 3 % at 20 frames), and fit ``Var = K·μ + σ_r² + q·μ²``.

Over one stack's range of means, ``K·μ`` and ``q·μ²`` trade against each other, so
a free ``q`` makes ``K`` unstable. Step 8 measures the frame-to-frame jitter of each
stack directly; :func:`fit_fixed_q` holds ``q = jitter²`` and fits only ``K`` and
``σ_r²``. Light dips must be divided out first, or they look like ``q`` too.
The fit range starts at about 5σ, so ``σ_r²`` is not well constrained here; the
read noise comes from Project 1's darks.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from hdr.calib import CHANNELS

# Project 1 (ISO 100). σ_r ≈ 1.004 DN → σ_r² ≈ 1.01 DN²; the results field
# ``read_noise_dn`` stores the DN rms, while the variance model uses SR2.
PROJECT1_K = 0.4423
PROJECT1_K_SPREAD = 0.030
PROJECT1_SR2 = 1.01
PROJECT1_READ_DN = float(np.sqrt(PROJECT1_SR2))

HI_FRACTION = 0.7
# Relative gradient |∇μ|/μ above this is "edge" (texture → variance under shake).
GRAD_FRAC = 0.05
# Fit only bins with μ ≥ about 5σ (Project 1 model) and below hi·S.
SIGMA_FLOOR = 5.0
MIN_BIN_COUNT = 200
N_BINS = 40


def normalize_gains(stack: np.ndarray, gains: np.ndarray | list[float] | None) -> np.ndarray:
    """Divide each frame by its level / stack-median gain (removes uniform light dips)."""
    stack = np.asarray(stack, dtype=np.float64)
    if gains is None:
        return stack
    gains_a = np.asarray(gains, dtype=np.float64).reshape(-1)
    if gains_a.shape != (stack.shape[0],):
        raise ValueError("gains must be one value per frame")
    if np.any(~np.isfinite(gains_a) | (gains_a <= 0)):
        raise ValueError("gains must be finite and positive")
    return stack / gains_a[:, None, None]


def temporal_mean_var(stack: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel temporal mean and sample variance (ddof=1) over axis 0."""
    stack = np.asarray(stack, dtype=np.float64)
    if stack.ndim != 3 or stack.shape[0] < 2:
        raise ValueError("stack must be (N, H, W) with N >= 2")
    mean = stack.mean(axis=0)
    var = stack.var(axis=0, ddof=1)
    return mean, var


def low_gradient_mask(
    mean: np.ndarray,
    *,
    grad_frac: float = GRAD_FRAC,
    defect: np.ndarray | None = None,
) -> np.ndarray:
    """True where ``|∇mean| / max(mean, 1)`` is below ``grad_frac`` (and not defective)."""
    mean = np.asarray(mean, dtype=np.float64)
    gy, gx = np.gradient(mean)
    relative = np.hypot(gy, gx) / np.maximum(mean, 1.0)
    keep = relative < grad_frac
    if defect is not None:
        keep &= ~np.asarray(defect, dtype=bool)
    return keep


def bin_variance(
    mean: np.ndarray,
    var: np.ndarray,
    keep: np.ndarray,
    *,
    n_bins: int = N_BINS,
    min_count: int = MIN_BIN_COUNT,
    statistic: str = "mean",
) -> dict[str, np.ndarray]:
    """Log-spaced bins of ``mean``; per occupied bin the median mean and the
    ``statistic`` ("mean", unbiased; or "median", biased low) of the variances."""
    if statistic not in ("mean", "median"):
        raise ValueError("statistic must be 'mean' or 'median'")
    reduce = np.mean if statistic == "mean" else np.median
    mean = np.asarray(mean, dtype=np.float64).ravel()
    var = np.asarray(var, dtype=np.float64).ravel()
    keep = np.asarray(keep, dtype=bool).ravel()
    usable = keep & np.isfinite(mean) & np.isfinite(var) & (mean > 0) & (var >= 0)
    empty = {
        "mu": np.array([], dtype=np.float64),
        "var": np.array([], dtype=np.float64),
        "count": np.array([], dtype=np.int64),
    }
    if int(usable.sum()) < min_count:
        return empty
    values = mean[usable]
    variances = var[usable]
    lo = float(np.percentile(values, 1))
    hi = float(np.percentile(values, 99))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return empty
    edges = np.geomspace(max(lo, 1e-3), hi, n_bins + 1)
    idx = np.digitize(values, edges) - 1
    mus, vars_, counts = [], [], []
    for b in range(n_bins):
        sel = idx == b
        n = int(sel.sum())
        if n < min_count:
            continue
        mus.append(float(np.median(values[sel])))
        vars_.append(float(reduce(variances[sel])))
        counts.append(n)
    return {
        "mu": np.asarray(mus, dtype=np.float64),
        "var": np.asarray(vars_, dtype=np.float64),
        "count": np.asarray(counts, dtype=np.int64),
    }


def bin_median_variance(mean, var, keep, *, n_bins: int = N_BINS, min_count: int = MIN_BIN_COUNT):
    """Median-variance binning (biased low; kept for comparison)."""
    return bin_variance(mean, var, keep, n_bins=n_bins, min_count=min_count, statistic="median")


def fit_range_mask(
    mu: np.ndarray,
    saturation: float,
    *,
    k: float = PROJECT1_K,
    sr2: float = PROJECT1_SR2,
    hi_fraction: float = HI_FRACTION,
    sigma_floor: float = SIGMA_FLOOR,
) -> np.ndarray:
    """Bins with ``μ ≥ sigma_floor · σ(μ)`` and ``μ < hi_fraction · S``."""
    mu = np.asarray(mu, dtype=np.float64)
    sigma = np.sqrt(np.maximum(k * mu + sr2, 0.0))
    return (mu >= sigma_floor * sigma) & (mu < hi_fraction * float(saturation))


def fit_quadratic_ptc(
    mu: np.ndarray,
    var: np.ndarray,
    used: np.ndarray,
    *,
    quadratic: bool = True,
) -> dict[str, float]:
    """Weighted least squares for ``Var = K·μ + sr2 [+ q·μ²]``.

    Weights are ``1 / Var`` (SE of a variance estimate scales with the variance).
    Standard errors are scaled by the residual scatter about the fit.
    """
    mu = np.asarray(mu, dtype=np.float64)
    var = np.asarray(var, dtype=np.float64)
    used = np.asarray(used, dtype=bool)
    n_param = 3 if quadratic else 2
    if int(used.sum()) < n_param + 1:
        raise ValueError(f"need at least {n_param + 1} bins in the fit range")
    x = mu[used]
    y = var[used]
    w = 1.0 / np.maximum(y, 1e-12)
    cols = [x, np.ones_like(x)]
    if quadratic:
        cols.append(x * x)
    a = np.column_stack(cols)
    aw = a * w[:, None]
    ata = aw.T @ a
    aty = aw.T @ y
    try:
        beta = np.linalg.solve(ata, aty)
        cov = np.linalg.inv(ata)
    except np.linalg.LinAlgError as exc:
        raise ValueError("PTC design matrix is singular") from exc
    resid = y - a @ beta
    dof = max(int(used.sum()) - n_param, 1)
    chi2 = float(np.sum(w * resid * resid))
    scale = chi2 / dof
    cov = cov * scale
    k, sr2 = float(beta[0]), float(beta[1])
    q = float(beta[2]) if quadratic else 0.0
    q_se = float(np.sqrt(max(cov[2, 2], 0.0))) if quadratic else 0.0
    return {
        "K": k,
        "K_se": float(np.sqrt(max(cov[0, 0], 0.0))),
        "sr2": sr2,
        "sr2_se": float(np.sqrt(max(cov[1, 1], 0.0))),
        "q": q,
        "q_se": q_se,
        "n_bins": int(used.sum()),
        "chi2_per_dof": scale,
        "quadratic": bool(quadratic),
        "read_noise_dn": float(np.sqrt(sr2)) if sr2 > 0 else float("nan"),
    }


def fit_fixed_q(mu: np.ndarray, var: np.ndarray, used: np.ndarray, q: float) -> dict[str, float]:
    """Weighted least squares for ``Var - q·μ² = K·μ + sr2`` with ``q`` held fixed.

    ``q`` is the squared relative frame-to-frame jitter measured independently (Step 8).
    Weights ``1 / Var``; standard errors scaled by the residual scatter.
    """
    mu = np.asarray(mu, dtype=np.float64)
    var = np.asarray(var, dtype=np.float64)
    used = np.asarray(used, dtype=bool)
    if int(used.sum()) < 3:
        raise ValueError("need at least 3 bins in the fit range")
    x, y = mu[used], var[used]
    w = 1.0 / np.maximum(y, 1e-12)
    a = np.column_stack([x, np.ones_like(x)])
    ata = (a * w[:, None]).T @ a
    beta = np.linalg.solve(ata, (a * w[:, None]).T @ (y - q * x * x))
    resid = (y - q * x * x) - a @ beta
    dof = max(int(used.sum()) - 2, 1)
    scale = float(np.sum(w * resid * resid)) / dof
    cov = np.linalg.inv(ata) * scale
    sr2 = float(beta[1])
    return {
        "K": float(beta[0]),
        "K_se": float(np.sqrt(max(cov[0, 0], 0.0))),
        "sr2": sr2,
        "sr2_se": float(np.sqrt(max(cov[1, 1], 0.0))),
        "q": float(q),
        "q_se": 0.0,
        "q_fixed": True,
        "n_bins": int(used.sum()),
        "chi2_per_dof": scale,
        "quadratic": True,
        "read_noise_dn": float(np.sqrt(sr2)) if sr2 > 0 else float("nan"),
    }


def project1_agrees(fit: dict[str, float], *, spread: float = PROJECT1_K_SPREAD) -> bool:
    """True when fitted ``K`` lies within Project 1's reported spread of 0.4423."""
    return abs(float(fit["K"]) - PROJECT1_K) <= spread + float(fit.get("K_se", 0.0))


def decide_noise_model(fit: dict[str, float]) -> dict[str, Any]:
    """Keep Project 1 constants when ``K`` agrees; otherwise adopt the new fit."""
    agrees = project1_agrees(fit)
    q = float(fit["q"])
    q_se = float(fit["q_se"])
    q_significant = q > 2.0 * q_se and q > 0
    q_jitter = float(np.sqrt(q)) if q > 0 else 0.0  # equivalent relative level jitter
    if agrees:
        decision = "keep_project1"
        reason = (
            f"K={fit['K']:.4f}±{fit['K_se']:.4f} agrees with Project 1 "
            f"{PROJECT1_K}±{PROJECT1_K_SPREAD}; keep K={PROJECT1_K}, σ_r²={PROJECT1_SR2}."
        )
        use_k, use_sr2 = PROJECT1_K, PROJECT1_SR2
    else:
        decision = "use_new_fit"
        reason = (
            f"K={fit['K']:.4f}±{fit['K_se']:.4f} disagrees with Project 1 "
            f"{PROJECT1_K}±{PROJECT1_K_SPREAD}; use the new fit."
        )
        use_k, use_sr2 = float(fit["K"]), float(fit["sr2"])
    if fit.get("q_fixed"):
        q_significant = False
        q_note = f"q fixed at the Step 8 jitter² ({100*q_jitter:.2f}% frame-to-frame)"
    elif q_significant:
        q_note = (
            f"q={q:.3e} is statistically >0 (√q≈{100*q_jitter:.2f}% relative jitter), "
            f"matching Step 8 stack_jitter (0.16–0.35%); not a flicker problem"
        )
    else:
        q_note = "q not significantly positive (consistent with Step 8 jitter ≤ 0.35%)"
    return {
        "decision": decision,
        "reason": reason,
        "use_K": use_k,
        "use_sr2": use_sr2,
        "K_agrees_with_project1": agrees,
        "q_significant": q_significant,
        "q_equivalent_jitter": q_jitter,
        "q_note": q_note,
    }


def fit_stack_noise(
    stack: np.ndarray,
    saturation: dict[str, float] | float | None = None,
    defect: np.ndarray | None = None,
    *,
    gains: np.ndarray | list[float] | None = None,
    q_fixed: float | None = None,
    grad_frac: float = GRAD_FRAC,
    hi_fraction: float = HI_FRACTION,
    n_bins: int = N_BINS,
    min_count: int = MIN_BIN_COUNT,
) -> dict[str, Any]:
    """Fit the noise model on low-gradient pixels of one in-memory stack.

    See :func:`fit_moments`; this computes the temporal moments first.
    """
    stack = normalize_gains(stack, gains)
    mean, var = temporal_mean_var(stack)
    return fit_moments(
        mean, var, int(stack.shape[0]), saturation, defect,
        q_fixed=q_fixed, grad_frac=grad_frac, hi_fraction=hi_fraction, n_bins=n_bins, min_count=min_count,
    )


def fit_moments(
    mean: np.ndarray,
    var: np.ndarray,
    n_frames: int,
    saturation: dict[str, float] | float | None = None,
    defect: np.ndarray | None = None,
    *,
    q_fixed: float | None = None,
    grad_frac: float = GRAD_FRAC,
    hi_fraction: float = HI_FRACTION,
    n_bins: int = N_BINS,
    min_count: int = MIN_BIN_COUNT,
) -> dict[str, Any]:
    """Fit from per-pixel temporal mean and sample variance (full RGGB mosaics).

    ``fit`` holds ``q`` at ``q_fixed`` when given (the decision fit), else fits ``q``
    freely; ``fit_free_q`` is always the free fit, kept as a diagnostic of the
    ``K``/``q`` trade-off. Per-channel bins use the mean variance.
    """
    levels = _levels(saturation)
    per_channel: dict[str, Any] = {}
    pooled_mu: list[float] = []
    pooled_var: list[float] = []
    pooled_count: list[int] = []
    pooled_channel: list[str] = []
    all_mu: list[float] = []
    all_var: list[float] = []
    all_count: list[int] = []
    all_channel: list[str] = []
    all_used: list[bool] = []
    for name, (row, col) in CHANNELS.items():
        plane_mean = mean[row::2, col::2]
        plane_var = var[row::2, col::2]
        plane_defect = None if defect is None else defect[row::2, col::2]
        keep = low_gradient_mask(plane_mean, grad_frac=grad_frac, defect=plane_defect)
        bins = bin_variance(plane_mean, plane_var, keep, n_bins=n_bins, min_count=min_count)
        sat = levels[name]
        used = (
            fit_range_mask(bins["mu"], sat, hi_fraction=hi_fraction)
            if bins["mu"].size
            else np.array([], dtype=bool)
        )
        per_channel[name] = {
            "mu": [float(v) for v in bins["mu"]],
            "var": [float(v) for v in bins["var"]],
            "count": [int(v) for v in bins["count"]],
            "used": [bool(v) for v in used] if used.size else [],
            "n_kept_pixels": int(keep.sum()),
            "n_pixels": int(plane_mean.size),
            "saturation": float(sat),
        }
        for m, v, c, u in zip(bins["mu"], bins["var"], bins["count"], used if used.size else [False] * len(bins["mu"])):
            all_mu.append(float(m)); all_var.append(float(v)); all_count.append(int(c))
            all_channel.append(name); all_used.append(bool(u))
            if u:
                pooled_mu.append(float(m)); pooled_var.append(float(v))
                pooled_count.append(int(c)); pooled_channel.append(name)
    if len(pooled_mu) < 4:
        raise ValueError("not enough in-range bins across channels to fit the noise model")
    mu_a = np.asarray(pooled_mu, dtype=np.float64)
    var_a = np.asarray(pooled_var, dtype=np.float64)
    used_all = np.ones(len(pooled_mu), dtype=bool)
    free = fit_quadratic_ptc(mu_a, var_a, used_all)
    fit = fit_fixed_q(mu_a, var_a, used_all, q_fixed) if q_fixed is not None else free
    return {
        "channels": per_channel,
        "pooled": {"mu": pooled_mu, "var": pooled_var, "count": pooled_count, "channel": pooled_channel},
        "all_bins": {"mu": all_mu, "var": all_var, "count": all_count, "channel": all_channel, "used": all_used},
        "fit": fit,
        "fit_free_q": free,
        "decision": decide_noise_model(fit),
        "project1": {"K": PROJECT1_K, "K_spread": PROJECT1_K_SPREAD, "sr2": PROJECT1_SR2},
        "grad_frac": float(grad_frac),
        "hi_fraction": float(hi_fraction),
        "n_frames": int(n_frames),
        "mu_range": [float(mu_a.min()), float(mu_a.max())],
    }


def combine_stack_fits(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Pool in-range bins from several ``fit_stack_noise`` reports and refit."""
    mus, vars_, counts, channels, roles = [], [], [], [], []
    all_mu, all_var, all_count, all_channel, all_used, all_roles = [], [], [], [], [], []
    for report in reports:
        role = report.get("role", "?")
        for mu, var, count, ch in zip(
            report["pooled"]["mu"],
            report["pooled"]["var"],
            report["pooled"]["count"],
            report["pooled"]["channel"],
        ):
            mus.append(mu)
            vars_.append(var)
            counts.append(count)
            channels.append(ch)
            roles.append(role)
        bins = report.get("all_bins", report["pooled"])
        used_flags = bins.get("used", [True] * len(bins["mu"]))
        for mu, var, count, ch, used in zip(
            bins["mu"], bins["var"], bins["count"], bins["channel"], used_flags
        ):
            all_mu.append(mu)
            all_var.append(var)
            all_count.append(count)
            all_channel.append(ch)
            all_used.append(bool(used))
            all_roles.append(role)
    if len(mus) < 4:
        raise ValueError("not enough pooled bins to combine stack fits")
    mu_a = np.asarray(mus, dtype=np.float64)
    var_a = np.asarray(vars_, dtype=np.float64)
    fit = fit_quadratic_ptc(mu_a, var_a, np.ones(len(mus), dtype=bool))
    decision = decide_noise_model(fit)
    return {
        "pooled": {
            "mu": mus,
            "var": vars_,
            "count": counts,
            "channel": channels,
            "role": roles,
        },
        "all_bins": {
            "mu": all_mu,
            "var": all_var,
            "count": all_count,
            "channel": all_channel,
            "used": all_used,
            "role": all_roles,
        },
        "fit": fit,
        "decision": decision,
        "project1": {"K": PROJECT1_K, "K_spread": PROJECT1_K_SPREAD, "sr2": PROJECT1_SR2},
        "n_stacks": len(reports),
    }


def _levels(saturation: dict[str, float] | float | None) -> dict[str, float]:
    default = {name: 16383.0 for name in CHANNELS}
    default.update({"Gr": 16199.0, "Gb": 16199.0})
    if saturation is None:
        return default
    if isinstance(saturation, (int, float)):
        return {name: float(saturation) for name in CHANNELS}
    out = dict(default)
    out.update({key: float(value) for key, value in saturation.items()})
    return out
