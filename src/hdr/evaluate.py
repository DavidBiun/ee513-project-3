"""Reference radiance, e(p), SNR curve, and dynamic range (Steps 13 and 1.6).

References are built like the merges: drop blurred and light-dip frames, divide the
rest by their ``frame_ratio`` gain (median 1), warp with the session shifts, then
``R = mean / t_ref`` with ``t_ref`` from Step 8 ``reference_match``. Residual noise
``σ²_R = temporal_var / (N · t_ref²)`` already includes bilinear-warp smoothing.

Predicted merge variance includes the warp factor ``f_i``:

    Var[M] = Σ_i w_i² f_i v_i / (Σ_i w_i)²
    v_i = (K · t_i · Φ̃ + σ_r²) / t_i²
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from hdr.align import SKIP_PX, load_alignment, shifts_for, warp_mosaic
from hdr.calib import CHANNELS
from hdr.config import SetConfig, load_set
from hdr.exposure import frame_ratio
from hdr.io import frame_paths, iter_mosaics, load_mosaic
from hdr.merge import make_hi_map
from hdr.noise import PROJECT1_K, PROJECT1_SR2

DIP_TOLERANCE = 0.02
PATCH_SIZE = 64
REF_ROLES = ("ref_1_60s", "ref_1_4s", "ref_4s", "ref_30s")
# Stack labels used in residual-noise reporting (1.6 short / mid / long).
STACK_BAND = {
    "ref_1_60s": "short",
    "ref_1_4s": "mid_short",
    "ref_4s": "mid",
    "ref_30s": "long",
}


def warp_noise_factor(dx: float, dy: float, *, skip_px: float = SKIP_PX) -> float:
    """Variance reduction from bilinear warp of a Bayer plane by ``(dx, dy)`` mosaic px.

    Per-plane shift is ``(dx/2, dy/2)``. With fractional parts ``a``, ``b``,
    ``f = ((1-a)² + a²)·((1-b)² + b²)``. Unwarped frames (``|shift| < skip_px``) get 1.
    """
    if float(np.hypot(dx, dy)) < skip_px:
        return 1.0
    a = abs(float(dx) / 2.0) % 1.0
    b = abs(float(dy) / 2.0) % 1.0
    return float(((1.0 - a) ** 2 + a**2) * ((1.0 - b) ** 2 + b**2))


def predicted_merge_variance(
    weights: np.ndarray,
    times_s: np.ndarray,
    phi: np.ndarray,
    *,
    k: float = PROJECT1_K,
    sr2: float = PROJECT1_SR2,
    f: np.ndarray | Sequence[float] | None = None,
) -> np.ndarray:
    """``Var[M] = Σ w² f v / (Σ w)²`` with ``v = (K·t·Φ̃ + σ_r²)/t²``.

    ``weights`` is ``(N, H, W)``; ``times_s`` and ``f`` length ``N``. When every
    ``f_i = 1`` and ``w_i = 1/v_i``, this is ``1/Σw``.
    """
    w = np.asarray(weights, dtype=np.float64)
    t = np.asarray(times_s, dtype=np.float64).reshape(-1)
    phi_a = np.asarray(phi, dtype=np.float64)
    if w.ndim != 3 or w.shape[0] != t.size or w.shape[1:] != phi_a.shape:
        raise ValueError("weights (N,H,W) must match times and phi")
    if f is None:
        f_a = np.ones(t.size, dtype=np.float64)
    else:
        f_a = np.asarray(f, dtype=np.float64).reshape(-1)
        if f_a.size != t.size:
            raise ValueError("f must be one value per frame")
    pred = t[:, None, None] * phi_a[None]
    v = (k * pred + sr2) / np.maximum(t[:, None, None] ** 2, 1e-30)
    numer = (w**2 * f_a[:, None, None] * v).sum(axis=0)
    wsum = w.sum(axis=0)
    out = np.full(phi_a.shape, np.nan, dtype=np.float64)
    good = wsum > 0
    out[good] = numer[good] / np.maximum(wsum[good] ** 2, 1e-30)
    return out


@dataclass
class ReferenceStack:
    """Warped, gain-normalized reference: radiance and residual variance."""

    role: str
    radiance: np.ndarray  # DN/s
    variance: np.ndarray  # (DN/s)^2 of the mean
    t_ref: float
    n_frames: int
    files: list[str]
    kept: list[str]
    dropped_blurred: list[str]
    dropped_dip: list[str]
    gains: list[float]
    f_factors: list[float]
    median_relative_residual: float


@dataclass
class Patch:
    """One evaluation window on the mosaic (and optional color-plane filter)."""

    r0: int
    c0: int
    r1: int
    c1: int
    role: str
    channel: str | None = None  # None = all sites; else one Bayer plane
    mean_r: float = 0.0
    texture: float = 0.0

    @property
    def box(self) -> tuple[int, int, int, int]:
        return self.r0, self.c0, self.r1, self.c1


@dataclass
class EvalBundle:
    """References, patches, and bookkeeping for one evaluation set."""

    set_name: str
    references: dict[str, ReferenceStack]
    patches: list[Patch]
    cross_check: dict[str, Any] = field(default_factory=dict)
    defect: np.ndarray | None = None
    saturation: dict[str, float] = field(default_factory=dict)


def reference_radiance(stack: np.ndarray, t_ref: float) -> np.ndarray:
    """``R = mean(stack) / t_ref`` in DN/s (stack already gain-normalized)."""
    stack = np.asarray(stack, dtype=np.float64)
    if stack.ndim != 3:
        raise ValueError("stack must be (N, H, W)")
    if t_ref <= 0:
        raise ValueError("t_ref must be positive")
    return (stack.mean(axis=0) / float(t_ref)).astype(np.float32)


def relative_rms(
    merged: np.ndarray,
    reference: np.ndarray,
    reference_var: np.ndarray,
    *,
    mask: np.ndarray | None = None,
) -> float:
    """Noise-corrected relative RMS error of one patch (or masked region)."""
    m = np.asarray(merged, dtype=np.float64)
    r = np.asarray(reference, dtype=np.float64)
    rv = np.asarray(reference_var, dtype=np.float64)
    if mask is None:
        keep = np.isfinite(m) & np.isfinite(r) & np.isfinite(rv) & (r > 0)
    else:
        keep = np.asarray(mask, dtype=bool) & np.isfinite(m) & np.isfinite(r) & np.isfinite(rv) & (r > 0)
    if not np.any(keep):
        return float("nan")
    mse = float(np.mean((m[keep] - r[keep]) ** 2))
    noise = float(np.mean(rv[keep]))
    corrected = max(mse - noise, 0.0)
    return float(np.sqrt(corrected) / np.mean(r[keep]))


def error_parts(
    merged: np.ndarray,
    reference: np.ndarray,
    reference_var: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float]:
    """e(p) split into a level bias and the scatter left after removing it.

    ``bias = mean(M)/mean(R) − 1``; ``scatter`` = noise-corrected RMS of ``M − (1+bias)·R``
    over ``mean(R)``; ``e`` = noise-corrected RMS of ``M − R`` over ``mean(R)``
    (``e² ≈ bias² + scatter²``). Scatter holds the merge noise plus misregistration.
    """
    m = np.asarray(merged, dtype=np.float64)
    r = np.asarray(reference, dtype=np.float64)
    rv = np.asarray(reference_var, dtype=np.float64)
    keep = np.asarray(mask, dtype=bool) & np.isfinite(m) & np.isfinite(r) & np.isfinite(rv) & (r > 0)
    if keep.sum() < 16:
        return {"e": float("nan"), "bias": float("nan"), "scatter": float("nan"), "n": int(keep.sum())}
    m, r, rv = m[keep], r[keep], rv[keep]
    mean_r = float(r.mean())
    bias = float(m.mean() / mean_r - 1.0)
    noise = float(rv.mean())
    e = float(np.sqrt(max(np.mean((m - r) ** 2) - noise, 0.0)) / mean_r)
    scatter = float(np.sqrt(max(np.mean((m - (1.0 + bias) * r) ** 2) - noise, 0.0)) / mean_r)
    return {"e": e, "bias": bias, "scatter": scatter, "n": int(keep.sum())}


def snr_curve(
    merged: np.ndarray,
    reference: np.ndarray,
    reference_var: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    n_bins: int = 12,
    min_count: int = 200,
) -> dict[str, Any]:
    """SNR vs reference radiance: ``mean(R) / corrected_RMS(M−R)``, log-spaced bins."""
    m = np.asarray(merged, dtype=np.float64).ravel()
    r = np.asarray(reference, dtype=np.float64).ravel()
    rv = np.asarray(reference_var, dtype=np.float64).ravel()
    if mask is None:
        keep = np.isfinite(m) & np.isfinite(r) & np.isfinite(rv) & (r > 0)
    else:
        keep = np.asarray(mask, dtype=bool).ravel() & np.isfinite(m) & np.isfinite(r) & np.isfinite(rv) & (r > 0)
    if keep.sum() < min_count:
        return {"bins": [], "radiance": [], "snr": [], "n": []}
    r_k, m_k, rv_k = r[keep], m[keep], rv[keep]
    edges = np.geomspace(r_k.min(), r_k.max(), n_bins + 1)
    bins: list[dict[str, float]] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (r_k >= lo) & (r_k < hi) if hi < edges[-1] else (r_k >= lo) & (r_k <= hi)
        if sel.sum() < min_count:
            continue
        mean_r = float(np.mean(r_k[sel]))
        mse = float(np.mean((m_k[sel] - r_k[sel]) ** 2))
        noise = float(np.mean(rv_k[sel]))
        rms = float(np.sqrt(max(mse - noise, 0.0)))
        snr = mean_r / rms if rms > 0 else float("inf")
        bins.append({"radiance": mean_r, "snr": snr, "n": int(sel.sum()), "rms": rms})
    return {
        "bins": bins,
        "radiance": [b["radiance"] for b in bins],
        "snr": [b["snr"] for b in bins],
        "n": [b["n"] for b in bins],
    }


def dynamic_range_stops(
    snr_at: np.ndarray,
    radiance: np.ndarray,
    *,
    targets: Sequence[float] = (1.0, 10.0),
    bright_limit: float | None = None,
) -> dict[str, float]:
    """Stops from the radiance where SNR crosses each target up to ``bright_limit``.

    ``snr_at`` and ``radiance`` are ordered by increasing radiance (e.g. a curve).
    Missing crossings are omitted (caller may fill with a predicted value).
    """
    snr = np.asarray(snr_at, dtype=np.float64)
    rad = np.asarray(radiance, dtype=np.float64)
    order = np.argsort(rad)
    snr, rad = snr[order], rad[order]
    if bright_limit is None:
        bright_limit = float(rad[-1]) if rad.size else float("nan")
    out: dict[str, float] = {"bright_dn_per_s": float(bright_limit)}
    for target in targets:
        key = f"snr_{int(target)}" if float(target) == int(target) else f"snr_{target}"
        # Find lowest radiance where snr >= target (interpolate in log radiance).
        above = np.where(snr >= target)[0]
        if above.size == 0 or not np.isfinite(bright_limit) or bright_limit <= 0:
            out[key] = float("nan")
            continue
        i = int(above[0])
        if i == 0:
            r_lo = float(rad[0])
        else:
            s0, s1 = float(snr[i - 1]), float(snr[i])
            r0, r1 = float(rad[i - 1]), float(rad[i])
            if s1 <= s0 or r0 <= 0 or r1 <= 0:
                r_lo = r1
            else:
                frac = (np.log(target) - np.log(max(s0, 1e-12))) / (np.log(s1) - np.log(max(s0, 1e-12)))
                # Linear in log-SNR vs log-radiance is awkward; use SNR-linear in log R.
                frac = (target - s0) / (s1 - s0)
                r_lo = float(np.exp(np.log(r0) + frac * (np.log(r1) - np.log(r0))))
        out[key] = float(np.log2(bright_limit / r_lo)) if r_lo > 0 else float("nan")
        out[f"{key}_lo_dn_per_s"] = r_lo
    return out


def predicted_snr_curve(
    times_s: np.ndarray,
    phi_grid: Sequence[float],
    weight_fn,
    *,
    k: float = PROJECT1_K,
    sr2: float = PROJECT1_SR2,
    f: Sequence[float] | None = None,
) -> list[dict[str, float]]:
    """Scalar predicted SNR vs Φ for a weighting rule (expected DN = Φ·t)."""
    t = np.asarray(times_s, dtype=np.float64).reshape(-1)
    f_a = np.ones(t.size) if f is None else np.asarray(f, dtype=np.float64).reshape(-1)
    out = []
    for phi in phi_grid:
        phi = float(phi)
        x = phi * t
        w = np.asarray(weight_fn(x, t, phi), dtype=np.float64).reshape(-1)
        if w.sum() <= 0:
            out.append({"radiance": phi, "snr": float("nan")})
            continue
        v = (k * phi * t + sr2) / np.maximum(t**2, 1e-30)
        var_m = float(np.sum(w**2 * f_a * v) / w.sum() ** 2)
        out.append({"radiance": phi, "snr": phi / np.sqrt(var_m) if var_m > 0 else float("inf")})
    return out


def build_reference(
    config: SetConfig,
    role: str,
    t_ref: float,
    *,
    saturation: dict[str, float],
    defect: np.ndarray,
    alignment: dict[str, dict[str, Any]] | None,
    blurred: set[str] | frozenset[str] = frozenset(),
    dip_tol: float = DIP_TOLERANCE,
    warp: bool = True,
) -> ReferenceStack:
    """Stream one reference stack: drop blur/dips, gain-normalize, optionally warp."""
    all_paths = frame_paths(config, role)
    paths = [p for p in all_paths if p.name not in blurred]
    dropped_blurred = [p.name for p in all_paths if p.name in blurred]
    if not paths:
        raise ValueError(f"{role}: no frames left after dropping blurred")

    middle = load_mosaic(paths[len(paths) // 2])
    raw_gains = []
    for path in paths:
        frame = load_mosaic(path)
        raw_gains.append(float(frame_ratio(middle, frame, saturation, defect)["ratio"]))
        del frame
    del middle
    scale = float(np.median(raw_gains))
    all_gains = [g / scale for g in raw_gains]
    keep_flags = [abs(g - 1.0) <= dip_tol for g in all_gains]
    dipped = [p.name for p, k in zip(paths, keep_flags) if not k]
    kept_paths = [p for p, k in zip(paths, keep_flags) if k]
    gains = [g for g, k in zip(all_gains, keep_flags) if k]
    if len(kept_paths) < 2:
        raise ValueError(f"{role}: need ≥2 frames after dip drop, got {len(kept_paths)}")

    files = [p.name for p in kept_paths]
    shifts = (
        shifts_for(files, alignment) if (warp and alignment is not None) else [(0.0, 0.0)] * len(files)
    )
    f_factors = [warp_noise_factor(dx, dy) for dx, dy in shifts]

    mean = None
    m2 = None
    for n, (path, gain, (dx, dy)) in enumerate(zip(kept_paths, gains, shifts), start=1):
        x = load_mosaic(path).astype(np.float64) / float(gain)
        if warp and float(np.hypot(dx, dy)) >= SKIP_PX:
            x = warp_mosaic(x.astype(np.float32), dx, dy).astype(np.float64)
        if mean is None:
            mean = x.copy()
            m2 = np.zeros_like(x)
        else:
            delta = x - mean
            mean += delta / n
            m2 += delta * (x - mean)
        del x
    n = len(kept_paths)
    var_frames = m2 / (n - 1)  # DN² of a single gain-normalized frame
    radiance = (mean / float(t_ref)).astype(np.float32)
    variance = (var_frames / (n * float(t_ref) ** 2)).astype(np.float32)
    rel = np.sqrt(variance) / np.maximum(radiance, 1e-6)
    # Report residual on sites that are actually in the stack's well-exposed band.
    dn = radiance.astype(np.float64) * float(t_ref)
    hi_map = make_hi_map(radiance.shape, {"R": 16383, "Gr": 16199, "Gb": 16199, "B": 16383}, 1.0)
    keep = (
        np.isfinite(rel)
        & ~defect
        & (dn >= 0.10 * hi_map)
        & (dn <= 0.70 * hi_map)
        & (radiance > 0)
    )
    if not np.any(keep):
        keep = np.isfinite(rel) & (radiance > 5.0) & ~defect
    med_rel = float(np.median(rel[keep])) if np.any(keep) else float("nan")
    return ReferenceStack(
        role=role,
        radiance=radiance,
        variance=variance,
        t_ref=float(t_ref),
        n_frames=n,
        files=[p.name for p in all_paths],
        kept=files,
        dropped_blurred=dropped_blurred,
        dropped_dip=dipped,
        gains=[float(g) for g in gains],
        f_factors=f_factors,
        median_relative_residual=med_rel,
    )


def load_t_refs(shutter_path: Path | str) -> dict[str, float]:
    """``role -> estimated_s`` from ``shutter_times.json`` ``reference_match``."""
    data = json.loads(Path(shutter_path).read_text(encoding="utf-8"))
    return {r["role"]: float(r["estimated_s"]) for r in data["reference_match"]}


def build_all_references(
    config: SetConfig,
    *,
    shutter_path: Path | str,
    saturation: dict[str, float],
    defect: np.ndarray,
    alignment_path: Path | str | None,
    roles: Sequence[str] = REF_ROLES,
    warp: bool = True,
    cache_dir: Path | str | None = None,
) -> dict[str, ReferenceStack]:
    """Build or load cached warped references for every stack role."""
    t_refs = load_t_refs(shutter_path)
    blurred = set(config.frames.get("blurred", []))
    alignment = load_alignment(alignment_path) if alignment_path and Path(alignment_path).is_file() else None
    cache = Path(cache_dir) if cache_dir else None
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
    out: dict[str, ReferenceStack] = {}
    for role in roles:
        tag = "warped" if warp else "unwarped"
        cache_path = cache / f"{role}_{tag}.npz" if cache is not None else None
        if cache_path is not None and cache_path.is_file():
            out[role] = _load_ref_cache(cache_path, role)
            continue
        if role not in t_refs:
            raise KeyError(f"no reference_match time for {role}")
        print(f"  building {role} ({tag})...", flush=True)
        ref = build_reference(
            config,
            role,
            t_refs[role],
            saturation=saturation,
            defect=defect,
            alignment=alignment,
            blurred=blurred,
            warp=warp,
        )
        out[role] = ref
        if cache_path is not None:
            _save_ref_cache(cache_path, ref)
        print(
            f"    n={ref.n_frames} dipped={len(ref.dropped_dip)} "
            f"median relative residual={ref.median_relative_residual:.4%}",
            flush=True,
        )
    return out


def _save_ref_cache(path: Path, ref: ReferenceStack) -> None:
    np.savez_compressed(
        path,
        radiance=ref.radiance,
        variance=ref.variance,
        t_ref=np.float64(ref.t_ref),
        n_frames=np.int32(ref.n_frames),
        files=np.array(ref.files),
        kept=np.array(ref.kept),
        dropped_blurred=np.array(ref.dropped_blurred, dtype=str),
        dropped_dip=np.array(ref.dropped_dip, dtype=str),
        gains=np.array(ref.gains, dtype=np.float64),
        f_factors=np.array(ref.f_factors, dtype=np.float64),
        median_relative_residual=np.float64(ref.median_relative_residual),
    )


def _load_ref_cache(path: Path, role: str) -> ReferenceStack:
    data = np.load(path, allow_pickle=False)
    radiance = data["radiance"]
    variance = data["variance"]
    t_ref = float(data["t_ref"])
    # Recompute on load so older caches pick up the well-exposed-band residual rule.
    rel = np.sqrt(variance.astype(np.float64)) / np.maximum(radiance.astype(np.float64), 1e-6)
    dn = radiance.astype(np.float64) * t_ref
    hi_map = make_hi_map(radiance.shape, {"R": 16383, "Gr": 16199, "Gb": 16199, "B": 16383}, 1.0)
    keep = np.isfinite(rel) & (dn >= 0.10 * hi_map) & (dn <= 0.70 * hi_map) & (radiance > 0)
    if not np.any(keep):
        keep = np.isfinite(rel) & (radiance > 5.0)
    med_rel = float(np.median(rel[keep])) if np.any(keep) else float(data["median_relative_residual"])
    return ReferenceStack(
        role=role,
        radiance=radiance,
        variance=variance,
        t_ref=t_ref,
        n_frames=int(data["n_frames"]),
        files=[str(f) for f in data["files"]],
        kept=[str(f) for f in data["kept"]],
        dropped_blurred=[str(f) for f in data["dropped_blurred"]],
        dropped_dip=[str(f) for f in data["dropped_dip"]],
        gains=[float(g) for g in data["gains"]],
        f_factors=[float(f) for f in data["f_factors"]],
        median_relative_residual=med_rel,
    )


def composite_reference(
    references: dict[str, ReferenceStack],
    saturation: dict[str, float],
    *,
    lo_frac: float = 0.10,
    hi_frac: float = 0.70,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-pixel R, σ²_R, and stack-id from the stack that records 10–70 % of S.

    Prefer the longest stack that still sits in range (lower residual noise).
    Sites with no covering stack get NaN / -1.
    """
    roles = [r for r in REF_ROLES if r in references]
    shape = next(iter(references.values())).radiance.shape
    hi = make_hi_map(shape, saturation, 1.0)  # full saturation map
    best_r = np.full(shape, np.nan, dtype=np.float64)
    best_v = np.full(shape, np.nan, dtype=np.float64)
    best_id = np.full(shape, -1, dtype=np.int16)
    # Longest first: a shorter stack only fills where the long one is out of range.
    for idx, role in enumerate(reversed(roles)):
        ref = references[role]
        dn = ref.radiance.astype(np.float64) * ref.t_ref
        in_range = (dn >= lo_frac * hi) & (dn <= hi_frac * hi) & np.isfinite(ref.radiance)
        take = in_range & ~np.isfinite(best_r)
        best_r[take] = ref.radiance[take]
        best_v[take] = ref.variance[take]
        best_id[take] = len(roles) - 1 - idx
    return best_r.astype(np.float32), best_v.astype(np.float32), best_id


def _plane_blocks(plane: np.ndarray, bs: int) -> np.ndarray:
    """(H, W) plane → (ny, nx, bs, bs) non-overlapping blocks (edge remainder dropped)."""
    ny, nx = plane.shape[0] // bs, plane.shape[1] // bs
    return plane[: ny * bs, : nx * bs].reshape(ny, bs, nx, bs).swapaxes(1, 2)


def relative_gradient(plane: np.ndarray) -> np.ndarray:
    """|∇R| / R per plane pixel (forward differences, edge-padded).

    Misregistration by δ plane pixels turns into a relative error of about δ·|∇R|/R,
    so this is the texture measure that matters for e(p) (unlike std/mean, it ignores
    the colour balance and smooth shading level).
    """
    r = np.asarray(plane, dtype=np.float64)
    gx = np.diff(r, axis=1, append=r[:, -1:])
    gy = np.diff(r, axis=0, append=r[-1:, :])
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.sqrt(gx * gx + gy * gy) / np.where(r > 0, r, np.nan)


def choose_patches(
    references: dict[str, ReferenceStack],
    saturation: dict[str, float],
    defect: np.ndarray,
    *,
    size: int = PATCH_SIZE,
    n_per_plane: int = 2,
    lo_frac: float = 0.10,
    hi_frac: float = 0.70,
    longest_lo_frac: float = 0.02,
    max_texture: float = 0.04,
    exclude: np.ndarray | None = None,
) -> list[Patch]:
    """Low-texture 64×64 patches, chosen per colour plane, spread over every stack.

    For each stack and Bayer plane, a window qualifies when at least 90 % of that
    plane's sites in it sit between ``lo_frac`` and ``hi_frac`` of saturation (the
    longest stack goes down to ``longest_lo_frac`` so the shadows are covered) and at
    most 2 % are defect/excluded. Texture = mean ``|∇R|/R`` over the window's plane
    sites. Per stack and plane, up to ``n_per_plane`` windows below ``max_texture`` are
    taken from the low and high halves of the qualifying radiance range; no two chosen
    windows touch (Chebyshev distance ≥ 2 windows). Each returned patch is one plane.
    """
    if size % 2:
        raise ValueError("patch size must be even")
    bs = size // 2
    shape = next(iter(references.values())).radiance.shape
    bad_full = np.asarray(defect, dtype=bool)
    if exclude is not None:
        bad_full = bad_full | np.asarray(exclude, dtype=bool)
    levels = {"R": 16383.0, "Gr": 16199.0, "Gb": 16199.0, "B": 16383.0}
    levels.update({k: float(v) for k, v in (saturation or {}).items()})
    roles = [r for r in REF_ROLES if r in references]
    taken: set[tuple[int, int]] = set()
    selected: list[Patch] = []
    for role in roles:
        ref = references[role]
        lo_f = longest_lo_frac if role == roles[-1] else lo_frac
        for ch, (row, col) in CHANNELS.items():
            plane = ref.radiance[row::2, col::2].astype(np.float64)
            bad = _plane_blocks(bad_full[row::2, col::2], bs)
            dn = _plane_blocks(plane * ref.t_ref, bs)
            sat = levels[ch]
            in_band = ((dn >= lo_f * sat) & (dn <= hi_frac * sat) & ~bad).mean(axis=(2, 3))
            bad_frac = bad.mean(axis=(2, 3))
            grad = _plane_blocks(relative_gradient(plane), bs)
            good = ~bad & np.isfinite(grad)
            with np.errstate(invalid="ignore", divide="ignore"):
                texture = np.where(good, grad, 0.0).sum(axis=(2, 3)) / good.sum(axis=(2, 3))
                mean_r = np.where(~bad, _plane_blocks(plane, bs), 0.0).sum(axis=(2, 3)) / (~bad).sum(axis=(2, 3))
            ok = (in_band >= 0.9) & (bad_frac <= 0.02) & np.isfinite(texture) & (texture <= max_texture)
            iy, ix = np.nonzero(ok)
            if iy.size == 0:
                continue
            cands = sorted(zip(mean_r[iy, ix], texture[iy, ix], iy, ix))
            halves = [cands[: max(len(cands) // 2, 1)], cands[len(cands) // 2 :]]
            picked = 0
            for half in halves:
                for m, tex, y, x in sorted(half, key=lambda c: c[1]):
                    if any(abs(int(y) - ty) < 2 and abs(int(x) - tx) < 2 for ty, tx in taken):
                        continue
                    taken.add((int(y), int(x)))
                    r0, c0 = int(y) * size, int(x) * size
                    selected.append(
                        Patch(r0=r0, c0=c0, r1=r0 + size, c1=c0 + size, role=role, channel=ch,
                              mean_r=float(m), texture=float(tex))
                    )
                    picked += 1
                    break
                if picked >= n_per_plane:
                    break
    return selected


def change_mask(
    frames: Sequence[np.ndarray],
    base: np.ndarray,
    defect: np.ndarray,
    *,
    block: int = 32,
    tol: float = 0.05,
    min_dn: float = 50.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Blocks whose brightness changed between captures (scene not static there).

    On this session the light pattern itself drifts by 1–3 % between captures (not
    uniform over the scene), so ``tol`` is set to catch real changes (default 5 %); the
    smaller drift is reported (``deviation_p50``/``p90``) as an error floor, not masked.

    For each frame, the block ratio Σframe/Σbase (all four Bayer sites, defects left
    out) is divided by the frame's global ratio; a block is flagged when any frame
    deviates by more than ``tol``. Blocks with a mean below ``min_dn`` cannot be judged
    and are not flagged. The flag is dilated by one block.
    """
    from scipy.ndimage import binary_dilation

    base = np.asarray(base, dtype=np.float64)
    ok = ~np.asarray(defect, dtype=bool)
    h, w = base.shape
    ny, nx = h // block, w // block

    def blocks(a):
        return np.where(ok, a, 0.0)[: ny * block, : nx * block].reshape(ny, block, nx, block).sum(axis=(1, 3))

    nsite = ok[: ny * block, : nx * block].reshape(ny, block, nx, block).sum(axis=(1, 3))
    b_sum = blocks(base)
    flag = np.zeros((ny, nx), dtype=bool)
    worst, p50, p90 = [], [], []
    measurable = b_sum / np.maximum(nsite, 1) >= min_dn
    for f in frames:
        f_sum = blocks(np.asarray(f, dtype=np.float64))
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = f_sum / b_sum
        g = float(np.nansum(f_sum[measurable]) / np.nansum(b_sum[measurable]))
        dev = np.abs(ratio / g - 1.0)
        dev[~measurable] = 0.0
        flag |= dev > tol
        worst.append(float(np.nanmax(dev)))
        p50.append(float(np.median(dev[measurable])))
        p90.append(float(np.percentile(dev[measurable], 90)))
    flag = binary_dilation(flag, structure=np.ones((3, 3), dtype=bool))
    mask = np.zeros((h, w), dtype=bool)
    mask[: ny * block, : nx * block] = np.repeat(np.repeat(flag, block, axis=0), block, axis=1)
    info = {
        "block_px": block,
        "tol": tol,
        "flagged_fraction": float(flag.mean()),
        "measurable_fraction": float(measurable.mean()),
        "max_deviation": worst,
        "deviation_p50": p50,
        "deviation_p90": p90,
    }
    return mask, info


def cross_check_references(
    references: dict[str, ReferenceStack],
    saturation: dict[str, float],
    defect: np.ndarray,
    *,
    size: int = PATCH_SIZE,
    exclude: np.ndarray | None = None,
    lo_frac: float = 0.05,
    hi_frac: float = 0.85,
    min_dn: float = 50.0,
    max_texture: float = 0.04,
) -> dict[str, Any]:
    """Ratio of R between adjacent stacks, per colour plane, where both are well exposed.

    For every window and plane where both stacks sit between ``max(lo_frac·S, min_dn)``
    and ``hi_frac·S`` on at least half the sites (and the window is low-texture in the
    longer stack), the ratio of sums R_a/R_b is taken. The median ratio is the time-scale
    offset between the stacks; ``time_scale_floor_pct`` is the largest |median − 1|.
    """
    bs = size // 2
    bad_full = np.asarray(defect, dtype=bool)
    if exclude is not None:
        bad_full = bad_full | np.asarray(exclude, dtype=bool)
    levels = {"R": 16383.0, "Gr": 16199.0, "Gb": 16199.0, "B": 16383.0}
    levels.update({k: float(v) for k, v in (saturation or {}).items()})
    roles = [r for r in REF_ROLES if r in references]
    pairs = []
    for a, b in zip(roles[:-1], roles[1:]):
        ratios = []
        for ch, (row, col) in CHANNELS.items():
            sat = levels[ch]
            ra = references[a].radiance[row::2, col::2].astype(np.float64)
            rb = references[b].radiance[row::2, col::2].astype(np.float64)
            bad = _plane_blocks(bad_full[row::2, col::2], bs)
            lo_dn = max(lo_frac * sat, min_dn)
            ok = (
                ~bad
                & (_plane_blocks(ra * references[a].t_ref, bs) >= lo_dn)
                & (_plane_blocks(ra * references[a].t_ref, bs) <= hi_frac * sat)
                & (_plane_blocks(rb * references[b].t_ref, bs) >= lo_dn)
                & (_plane_blocks(rb * references[b].t_ref, bs) <= hi_frac * sat)
            )
            grad = _plane_blocks(relative_gradient(rb), bs)
            frac = ok.mean(axis=(2, 3))
            with np.errstate(invalid="ignore", divide="ignore"):
                tex = np.where(ok & np.isfinite(grad), grad, 0.0).sum(axis=(2, 3)) / ok.sum(axis=(2, 3))
                ratio = np.where(ok, _plane_blocks(ra, bs), 0.0).sum(axis=(2, 3)) / np.where(
                    ok, _plane_blocks(rb, bs), 0.0
                ).sum(axis=(2, 3))
            keep = (frac >= 0.5) & (tex <= max_texture) & np.isfinite(ratio)
            ratios.extend(ratio[keep].tolist())
        if ratios:
            r = np.asarray(ratios)
            pairs.append(
                {
                    "a": a,
                    "b": b,
                    "n_windows": int(r.size),
                    "median_ratio": float(np.median(r)),
                    "p16": float(np.percentile(r, 16)),
                    "p84": float(np.percentile(r, 84)),
                    "offset_pct": float((np.median(r) - 1.0) * 100.0),
                    "band": f"max({lo_frac:.2f}·S, {min_dn:g} DN) to {hi_frac:.2f}·S, per plane",
                }
            )
        else:
            pairs.append({"a": a, "b": b, "n_windows": 0, "note": "no window where both stacks are well exposed"})
    offsets = [abs(p["offset_pct"]) for p in pairs if "offset_pct" in p]
    return {"pairs": pairs, "time_scale_floor_pct": max(offsets) if offsets else float("nan")}


def patch_mask(
    shape: tuple[int, int],
    patch: Patch,
    defect: np.ndarray | None = None,
    exclude: np.ndarray | None = None,
) -> np.ndarray:
    """Boolean mask of scored sites inside a patch (optional single Bayer plane)."""
    mask = np.zeros(shape, dtype=bool)
    mask[patch.r0 : patch.r1, patch.c0 : patch.c1] = True
    if patch.channel is not None:
        plane = np.zeros(shape, dtype=bool)
        row, col = CHANNELS[patch.channel]
        plane[row::2, col::2] = True
        mask &= plane
    if defect is not None:
        mask &= ~np.asarray(defect, dtype=bool)
    if exclude is not None:
        mask &= ~np.asarray(exclude, dtype=bool)
    return mask


def score_patches(
    merged: np.ndarray,
    references: dict[str, ReferenceStack],
    patches: Sequence[Patch],
    defect: np.ndarray,
    *,
    exclude: np.ndarray | None = None,
) -> dict[str, Any]:
    """e(p) mean ± std over patches; each patch uses its assigned stack's R."""
    errors = []
    details = []
    for p in patches:
        ref = references[p.role]
        mask = patch_mask(merged.shape, p, defect, exclude)
        err = relative_rms(merged, ref.radiance, ref.variance, mask=mask)
        if not np.isfinite(err):
            continue
        errors.append(err)
        details.append(
            {
                "box": list(p.box),
                "role": p.role,
                "channel": p.channel,
                "mean_r": p.mean_r,
                "e": err,
            }
        )
    if not errors:
        return {"mean": float("nan"), "std": float("nan"), "n": 0, "patches": details}
    return {
        "mean": float(np.mean(errors)),
        "std": float(np.std(errors, ddof=1)) if len(errors) > 1 else 0.0,
        "n": len(errors),
        "patches": details,
    }
