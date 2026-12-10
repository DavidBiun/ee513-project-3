"""Step 9: temporal PTC on the night evaluation reference stacks.

Streams each reference stack (Welford mean and variance, one frame in memory),
drops blurred frames and frames taken during a light dip (gain more than 2 % from
the stack median), divides out the remaining per-frame gains measured with
``frame_ratio`` (so small level changes do not fake a q·μ² term), bins the
low-gradient sites by mean (mean variance per bin: unbiased), and fits
``Var = K·μ + σ_r² + q·μ²`` with ``q`` held at the stack's frame-to-frame jitter²
from Step 8 (``validation/shutter_times.json``). A free ``q`` trades against ``K``
over one stack's range of means, so the free fit is kept only as a diagnostic.

Decision stacks: 1/4 s and 4 s (in-range bins, good fits). The 1/60 s stack has
too little signal to fit a slope and the 30 s stack fits poorly (χ²/dof ≫ 1, slow
drift and lamp-edge motion), so both are reported as diagnostics only.
``K`` is the mean of the decision stacks; its systematic uncertainty is half the
range over stacks, frame halves (top / bottom) and gradient cuts (5 % / 2 %).
``σ_r²`` is not reported: the fit range starts near 5σ above the clipped black
floor, so the intercept is unconstrained; read noise stays from Project 1's darks.

Frames are left unwarped: bilinear warping would correlate neighbouring samples
and pull ``K`` down. Residual motion is handled by the gradient mask.

Per-stack moments are cached in ``validation/noise_cache/`` (git-ignored), so the
roles can be run one call at a time (``--roles ref_4s``) and combined later.

Writes ``validation/noise_model.json`` and ``validation/noise_model.png``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from hdr.config import load_set  # noqa: E402
from hdr.exposure import frame_ratio  # noqa: E402
from hdr.io import frame_paths, load_mosaic  # noqa: E402
from hdr.noise import (  # noqa: E402
    PROJECT1_K,
    PROJECT1_K_SPREAD,
    PROJECT1_SR2,
    decide_noise_model,
    fit_fixed_q,
    fit_moments,
)

REF_ROLES = ("ref_1_60s", "ref_1_4s", "ref_4s", "ref_30s")
DECISION_ROLES = ("ref_1_4s", "ref_4s")
DIAGNOSTIC_NOTES = {
    "ref_1_60s": "diagnostic only: means of a few DN, too little range to fit a slope",
    "ref_30s": "diagnostic only: poor fit (slow drift and lamp-edge motion over 30 s)",
}
GRAD_CUTS = (0.05, 0.02)
# Frames whose light level differs from the stack median by more than this are dropped:
# a 6 % lamp dip is not uniform over the scene, so one global gain leaves excess variance
# ∝ μ² (with the six dipped 4 s frames, K reads 0.46 and the free q is far above jitter²).
DIP_TOL = 0.02


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", default="bracket_03_night_eval")
    parser.add_argument("--roles", nargs="*", default=list(REF_ROLES))
    parser.add_argument("--saturation", default=str(ROOT / "validation" / "saturation.json"))
    parser.add_argument("--defects", default=str(ROOT / "validation" / "defect_mask.npz"))
    parser.add_argument("--shutter", default=str(ROOT / "validation" / "shutter_times.json"))
    parser.add_argument("--cache", default=str(ROOT / "validation" / "noise_cache"))
    parser.add_argument("--fresh", action="store_true", help="ignore cached stack moments")
    parser.add_argument("--moments-only", action="store_true", help="stream and cache, no fit")
    parser.add_argument("--out", default=str(ROOT / "validation"))
    args = parser.parse_args()

    config = load_set(args.set, root=ROOT)
    levels = json.loads(Path(args.saturation).read_text(encoding="utf-8"))["levels"]
    defect = np.load(args.defects)["defect_mask"].astype(bool)
    jitter = _jitter(Path(args.shutter))
    blurred = set(config.frames.get("blurred", []))
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)

    moments = {}
    for role in args.roles:
        moments[role] = _stack_moments(config, role, blurred, levels, defect, cache, args.fresh)
        mm = moments[role]
        print(
            f"{role}: {mm['n']} frames kept, gains {_range(mm['gains'])}; "
            f"dropped {len(mm['dropped_dip'])} dip frames, {len(mm['dropped_blurred'])} blurred",
            flush=True,
        )
    if args.moments_only:
        return 0
    for role in REF_ROLES:  # pick up roles cached by earlier calls
        if role not in moments:
            cached = _load_cache(cache, role)
            if cached is not None:
                moments[role] = cached

    stacks = []
    for role in REF_ROLES:
        if role not in moments:
            continue
        stacks.append(_fit_role(role, moments[role], levels, defect, jitter.get(role, 0.0)))
        s = stacks[-1]
        if s.get("error"):
            print(f"{role}: {s['error']}")
        else:
            f = s["fit"]
            print(
                f"{role}: K={f['K']:.4f}±{f['K_se']:.4f} (q fixed {f['q']:.2e}, χ²/dof {f['chi2_per_dof']:.2f}); "
                f"free-q K={s['fit_free_q']['K']:.4f}; variants {s.get('variants_K', {})}"
            )

    combined = _combine(stacks)
    print(
        f"combined K={combined['K']:.4f} ± {combined['K_sys']:.4f} (systematic, half-range of "
        f"{combined['n_variants']} fits {combined['K_min']:.4f}–{combined['K_max']:.4f}) → "
        f"{combined['decision']['decision']}"
    )
    payload = {
        "set": args.set,
        "roles": [s["role"] for s in stacks],
        "decision_roles": list(DECISION_ROLES),
        "binning": "mean variance per log-spaced bin of the temporal mean",
        "gains": "frame_ratio against the middle frame of each stack, normalized to median 1",
        "dip_tolerance": DIP_TOL,
        "q": "held at the Step 8 frame-to-frame jitter² of each stack",
        "sr2_note": (
            "σ_r² not reported: the fit range starts near 5σ above the clipped black floor, so the "
            "intercept is unconstrained; read noise stays from Project 1's darks"
        ),
        "unwarped": True,
        "stacks": stacks,
        "combined": combined,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "noise_model.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _plot(payload, out / "noise_model.png")
    print(f"wrote {out / 'noise_model.json'} and {out / 'noise_model.png'}")
    return 0


def _jitter(path: Path) -> dict[str, float]:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        r["role"]: float(r["jitter_frac"])
        for r in data.get("reference_match", [])
        if r.get("jitter_frac") is not None
    }


def _range(values) -> str:
    return f"{min(values):.4f}–{max(values):.4f}" if len(values) else "-"


def _load_cache(cache: Path, role: str) -> dict | None:
    path = cache / f"{role}.npz"
    if not path.is_file():
        return None
    data = np.load(path, allow_pickle=False)
    return {
        "mean": data["mean"].astype(np.float64),
        "var": data["var"].astype(np.float64),
        "n": int(data["n"]),
        "files": [str(f) for f in data["files"]],
        "kept": [str(f) for f in data["kept"]] if "kept" in data else [],
        "gains": [float(g) for g in data["gains"]],
        "all_gains": [float(g) for g in data["all_gains"]] if "all_gains" in data else [],
        "dropped_blurred": [str(f) for f in data["dropped"]],
        "dropped_dip": [str(f) for f in data["dipped"]] if "dipped" in data else [],
    }


def _stack_moments(config, role, blurred, levels, defect, cache: Path, fresh: bool) -> dict:
    all_paths = frame_paths(config, role)
    paths = [p for p in all_paths if p.name not in blurred]
    dropped = [p.name for p in all_paths if p.name in blurred]
    names = [p.name for p in paths]
    if not fresh:
        cached = _load_cache(cache, role)
        if cached is not None and cached["files"] == names and cached["kept"]:
            return cached
    middle = load_mosaic(paths[len(paths) // 2])
    raw = []
    for path in paths:  # pass 1: light level of every frame against the middle frame
        frame = load_mosaic(path)
        raw.append(float(frame_ratio(middle, frame, levels, defect)["ratio"]))
        del frame
    del middle
    scale = float(np.median(raw))
    all_gains = [g / scale for g in raw]
    keep = [abs(g - 1.0) <= DIP_TOL for g in all_gains]
    dipped = [p.name for p, k in zip(paths, keep) if not k]
    kept_paths = [p for p, k in zip(paths, keep) if k]
    gains = [g for g, k in zip(all_gains, keep) if k]
    mean = None
    m2 = None
    for n, (path, gain) in enumerate(zip(kept_paths, gains), start=1):  # pass 2: Welford
        x = load_mosaic(path).astype(np.float64) / gain
        if mean is None:
            mean = x.copy()
            m2 = np.zeros_like(x)
        else:
            delta = x - mean
            mean += delta / n
            m2 += delta * (x - mean)
        del x
    n = len(kept_paths)
    var = m2 / (n - 1)
    np.savez(
        cache / f"{role}.npz",
        mean=mean.astype(np.float32),
        var=var.astype(np.float32),
        n=n,
        files=np.array(names),
        kept=np.array([p.name for p in kept_paths]),
        gains=np.array(gains),
        all_gains=np.array(all_gains),
        dropped=np.array(dropped, dtype=str),
        dipped=np.array(dipped, dtype=str),
    )
    return _load_cache(cache, role)


def _fit_role(role: str, m: dict, levels, defect, jitter: float) -> dict:
    q = jitter * jitter
    base = {
        "role": role,
        "n_frames": m["n"],
        "files": m["files"],
        "dropped_blurred": m["dropped_blurred"],
        "dropped_dip": m["dropped_dip"],
        "gains_all_frames": [round(g, 4) for g in m["all_gains"]],
        "gains": m["gains"],
        "jitter_frac": jitter,
        "decision_stack": role in DECISION_ROLES,
    }
    if role in DIAGNOSTIC_NOTES:
        base["note"] = DIAGNOSTIC_NOTES[role]
    try:
        rep = fit_moments(m["mean"], m["var"], m["n"], levels, defect, q_fixed=q)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return {**base, "error": str(exc)}
    out = {
        **base,
        "fit": _clean(rep["fit"]),
        "fit_free_q": _clean(rep["fit_free_q"]),
        "mu_range": rep["mu_range"],
        "all_bins": rep["all_bins"],
        "channels": {
            name: {k: ch[k] for k in ("n_kept_pixels", "n_pixels", "saturation")}
            | {"n_bins_used": sum(1 for u in ch["used"] if u)}
            for name, ch in rep["channels"].items()
        },
    }
    out["fit"].pop("sr2", None)
    out["fit"].pop("sr2_se", None)
    out["fit"].pop("read_noise_dn", None)
    if role in DECISION_ROLES:
        h = m["mean"].shape[0] // 2 // 2 * 2  # even row keeps the RGGB phase
        variants = {"full_grad5": out["fit"]["K"]}
        for cut in GRAD_CUTS[1:]:
            variants[f"full_grad{int(cut * 100)}"] = fit_moments(
                m["mean"], m["var"], m["n"], levels, defect, q_fixed=q, grad_frac=cut
            )["fit"]["K"]
        for half, rows in (("top", slice(0, h)), ("bottom", slice(h, None))):
            variants[f"{half}_grad5"] = fit_moments(
                m["mean"][rows], m["var"][rows], m["n"], levels, defect[rows], q_fixed=q
            )["fit"]["K"]
        out["variants_K"] = {k: round(float(v), 4) for k, v in variants.items()}
        per_channel = {}
        for name, ch in rep["channels"].items():
            mu, var, used = (np.asarray(ch[k]) for k in ("mu", "var", "used"))
            if used.size and int(used.sum()) >= 3:
                f = fit_fixed_q(mu, var, used.astype(bool), q)
                per_channel[name] = {"K": round(f["K"], 4), "K_se": round(f["K_se"], 4)}
        # Greens read lower than R and B; kept as a finding, not used (one K per camera).
        out["per_channel_K"] = per_channel
    return out


def _clean(fit: dict) -> dict:
    return {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in fit.items()}


def _combine(stacks: list[dict]) -> dict:
    used = [s for s in stacks if s.get("decision_stack") and not s.get("error")]
    if not used:
        raise SystemExit("no decision stack fitted; run --roles ref_1_4s ref_4s first")
    central = float(np.mean([s["fit"]["K"] for s in used]))
    every = [v for s in used for v in s["variants_K"].values()]
    k_min, k_max = float(min(every)), float(max(every))
    k_sys = 0.5 * (k_max - k_min)
    stat = float(np.sqrt(np.mean([s["fit"]["K_se"] ** 2 for s in used])))
    fit = {"K": central, "K_se": k_sys, "q": 0.0, "q_se": 0.0, "q_fixed": True, "sr2": PROJECT1_SR2}
    decision = decide_noise_model(fit)
    decision["q_note"] = "q fixed per stack at the Step 8 jitter²: " + ", ".join(
        f"{s['role']} {100 * s['jitter_frac']:.2f} %" for s in used
    )
    decision["reason"] = (
        f"K = {central:.4f} ± {k_sys:.4f} (systematic) from the 1/4 s and 4 s stacks with q fixed at "
        f"the Step 8 jitter²; Project 1 K = {PROJECT1_K} ± {PROJECT1_K_SPREAD}"
        + (" agrees, so keep Project 1 constants" if decision["decision"] == "keep_project1" else " disagrees")
    )
    return {
        "K": central,
        "K_sys": k_sys,
        "K_stat": stat,
        "K_min": k_min,
        "K_max": k_max,
        "n_variants": len(every),
        "per_stack_K": {s["role"]: s["fit"]["K"] for s in used},
        "per_channel_K": {s["role"]: s["per_channel_K"] for s in used},
        "pct_vs_project1": 100.0 * (central / PROJECT1_K - 1.0),
        "decision": decision,
        "project1": {"K": PROJECT1_K, "K_spread": PROJECT1_K_SPREAD, "sr2": PROJECT1_SR2},
    }


def _plot(payload: dict, path: Path) -> None:
    stacks = [s for s in payload["stacks"] if not s.get("error")]
    combined = payload["combined"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    colors = {r: f"C{i}" for i, r in enumerate(REF_ROLES)}
    ax = axes[0]
    lo, hi = np.inf, 0.0
    for s in stacks:
        b = s["all_bins"]
        mu = np.asarray(b["mu"])
        var = np.asarray(b["var"])
        used = np.asarray(b["used"], dtype=bool)
        c = colors[s["role"]]
        label = s["role"] + ("" if s["decision_stack"] else " (diagnostic)")
        ax.scatter(mu[used], var[used], s=16, color=c, alpha=0.8 if s["decision_stack"] else 0.35, label=label)
        ax.scatter(mu[~used], var[~used], s=14, color=c, alpha=0.3, marker="x")
        if mu.size:
            lo, hi = min(lo, max(mu.min(), 0.5)), max(hi, mu.max())
        if s["decision_stack"]:
            g = np.geomspace(*s["mu_range"], 50)
            f = s["fit"]
            ax.plot(g, f["K"] * g + f["q"] * g * g + PROJECT1_SR2, color=c, lw=1.2, ls="--")
    grid = np.geomspace(lo, hi, 200)
    ax.plot(grid, PROJECT1_K * grid + PROJECT1_SR2, "k-", lw=1.4, label="Project 1")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("temporal mean μ (DN)")
    ax.set_ylabel("mean temporal variance (DN²)")
    ax.set_title("Photon transfer (× = outside fit range)")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(True, which="both", alpha=0.3)

    ax = axes[1]
    for s in stacks:
        b = s["all_bins"]
        mu = np.asarray(b["mu"])
        var = np.asarray(b["var"])
        used = np.asarray(b["used"], dtype=bool)
        ratio = (var - s["fit"]["q"] * mu * mu) / (PROJECT1_K * mu + PROJECT1_SR2)
        c = colors[s["role"]]
        ax.scatter(mu[used], ratio[used], s=16, color=c, alpha=0.8 if s["decision_stack"] else 0.35)
        ax.scatter(mu[~used], ratio[~used], s=14, color=c, alpha=0.3, marker="x")
    ax.axhline(1.0, color="k", lw=1.0)
    band = PROJECT1_K_SPREAD / PROJECT1_K
    ax.axhspan(1 - band, 1 + band, color="0.85", zorder=0, label="Project 1 K spread")
    ax.set_xscale("log")
    ax.set_ylim(0.0, 1.8)
    ax.set_xlabel("temporal mean μ (DN)")
    ax.set_ylabel("(var − q·μ²) / Project 1 model")
    ax.set_title("Ratio to Project 1 (jitter term removed)")
    ax.text(
        0.02, 0.02,
        "Low end: black-floor clipping removes the negative\nhalf of the read noise (excluded, μ ≲ 5σ).",
        transform=ax.transAxes, fontsize=7.5, va="bottom",
        bbox={"boxstyle": "round", "facecolor": "wheat", "alpha": 0.85},
    )
    ax.legend(fontsize=7, loc="upper right")
    ax.grid(True, which="both", alpha=0.3)
    fig.suptitle(
        f"Noise model: {combined['decision']['decision']} — K = {combined['K']:.3f} ± {combined['K_sys']:.3f} "
        f"(Project 1 {PROJECT1_K} ± {PROJECT1_K_SPREAD})",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
