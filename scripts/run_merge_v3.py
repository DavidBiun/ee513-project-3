"""Step 12: M3 noise-optimal weights (first-pass M2 → smoothed Φ̃ → inverse-variance).

Two streamed passes over bracket A:

1. M1 (hat) and M2 (hat, joint clipping) → Φ̃ = M2 box-smoothed per Bayer plane
   (defect sites left out of the average).
2. M3 (per-site cuts), M3j (joint 2×2-block cuts, no dilation) and M3e (M3 with EXIF
   times), all with ``w = t² / (K·t·Φ̃ + σ_r²)``, cuts on the prediction ``t·Φ̃`` and
   actual saturation rejected.

Predicted SNR is compared site by site: for every merge, ``Σw / sqrt(Σ w² v)`` with
``v = (K·x + σ_r²)/t²`` from the Project 1 noise model on the measured frames, so
joint clipping's cost shows up (a uniform-radiance table cannot show it). The moving
bracket's false-color pixels are counted for M1, M2, M3 and M3j on the Step 11 crop.

Writes ``validation/merge_v3.json``, ``merge_v3.npz`` (git-ignored) and ``merge_v3.png``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from hdr.align import SKIP_PX, load_alignment, shifts_for, warp_mosaic  # noqa: E402
from hdr.config import load_set  # noqa: E402
from hdr.io import bracket_rows, iter_mosaics  # noqa: E402
from hdr.merge import (  # noqa: E402
    CLIP_FRACTION,
    DEFAULT_HI_FRACTION,
    DEFAULT_LO_DN,
    WeightedMerge,
    hat_weight,
    hat_weight_joint,
    make_hi_map,
    optimal_weights,
    smooth_phi,
)
from hdr.noise import PROJECT1_K, PROJECT1_SR2  # noqa: E402

K, SR2 = PROJECT1_K, PROJECT1_SR2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", default="bracket_03_night_eval")
    parser.add_argument("--role", default="bracket_A")
    parser.add_argument("--alignment", default=str(ROOT / "validation" / "alignment.json"))
    parser.add_argument("--saturation", default=str(ROOT / "validation" / "saturation.json"))
    parser.add_argument("--defects", default=str(ROOT / "validation" / "defect_mask.npz"))
    parser.add_argument("--times", default=str(ROOT / "validation" / "shutter_times.json"))
    parser.add_argument("--operating-point", default=str(ROOT / "validation" / "operating_point.json"))
    parser.add_argument("--merge-v2", default=str(ROOT / "validation" / "merge_v2.json"))
    parser.add_argument("--out", default=str(ROOT / "validation"))
    args = parser.parse_args()

    config = load_set(args.set, root=ROOT)
    levels = json.loads(Path(args.saturation).read_text(encoding="utf-8"))["levels"]
    defect = np.load(args.defects)["defect_mask"].astype(bool)
    times_doc = json.loads(Path(args.times).read_text(encoding="utf-8"))
    op = json.loads(Path(args.operating_point).read_text(encoding="utf-8"))
    lo = float(op.get("lo_dn", DEFAULT_LO_DN))
    hi_fraction = float(op.get("hi_fraction", DEFAULT_HI_FRACTION))
    blurred = set(config.frames.get("blurred", []))
    alignment = load_alignment(args.alignment) if Path(args.alignment).is_file() else None

    paths, rows = bracket_rows(config, args.role, skip=blurred)
    files = [r["file"] for r in rows]
    nominal = np.array([float(r["nominal_t"]) for r in rows], dtype=np.float64)
    times = np.asarray(times_doc["merge_times_s"][args.role], dtype=np.float64)
    if len(times) != len(files):
        raise SystemExit(f"times {len(times)} != files {len(files)}")
    shifts = shifts_for(files, alignment) if alignment else [(0.0, 0.0)] * len(files)
    shape = defect.shape
    hi = make_hi_map(shape, levels, hi_fraction)
    clip = make_hi_map(shape, levels, CLIP_FRACTION)
    common = {"lo": lo, "defect": defect, "clip_level": clip}
    cache: dict[str, np.ndarray] = {}

    # ---- pass 1: M1 + M2, and their predicted-noise sums ----
    print(f"pass 1: M1/M2 on {args.role} ({len(files)} frames)...", flush=True)
    acc = {
        name: WeightedMerge(times, lambda x, i, n=name: cache[n], method=name, **common)
        for name in ("M1", "M2")
    }
    sv = {name: np.zeros(shape, dtype=np.float32) for name in acc}
    for i, frame in enumerate(_warped(paths, shifts)):
        cache["M1"] = np.where(defect, np.float32(0.0), hat_weight(frame, lo, hi))
        cache["M2"] = np.where(defect, np.float32(0.0), hat_weight_joint(frame, lo, hi, defect))
        _accumulate(acc, sv, cache, frame, i, times)
        print(f"  {files[i]}", flush=True)
        del frame
        cache.clear()
    results, snr_rel = {}, {}
    for name in list(acc):
        results[name] = acc.pop(name).finish()
        snr_rel[name] = _relative_snr(results[name].weight_sum, sv.pop(name))
        results[name].weight_sum = None
    phi = smooth_phi(results["M2"].radiance, defect=defect)
    print(f"  Φ̃ median={float(np.median(phi[~defect])):.4g} DN/s", flush=True)

    # ---- pass 2: M3 (per site), M3j (joint blocks), M3e (EXIF times) ----
    print("pass 2: M3 / M3j / M3e...", flush=True)
    acc = {
        "M3": WeightedMerge(times, lambda x, i: cache["M3"], method="M3", **common),
        "M3j": WeightedMerge(times, lambda x, i: cache["M3j"], method="M3j", **common),
        "M3e": WeightedMerge(nominal, lambda x, i: cache["M3e"], method="M3e", **common),
    }
    sv = {name: np.zeros(shape, dtype=np.float32) for name in ("M3", "M3j")}
    for i, frame in enumerate(_warped(paths, shifts)):
        kw = {"clip_level": clip, "defect": defect}
        cache["M3"] = optimal_weights(frame, times[i], phi, K, SR2, lo, hi, joint="none", **kw)
        cache["M3j"] = optimal_weights(frame, times[i], phi, K, SR2, lo, hi, joint="block", **kw)
        cache["M3e"] = optimal_weights(frame, nominal[i], phi, K, SR2, lo, hi, joint="none", **kw)
        for name in cache:
            cache[name][defect] = 0.0
        _accumulate({k: acc[k] for k in ("M3", "M3j")}, sv, cache, frame, i, times)
        acc["M3e"].add(frame, i)
        print(f"  {files[i]}", flush=True)
        del frame
        cache.clear()
    for name in list(acc):
        results[name] = acc.pop(name).finish()
        wsum = results[name].weight_sum
        var = np.full(shape, np.nan, dtype=np.float32)
        good = wsum > 0
        var[good] = 1.0 / wsum[good]
        results[name].variance = var
        if name in sv:
            snr_rel[name] = _relative_snr(wsum, sv.pop(name))
        results[name].weight_sum = None

    # ---- site-by-site predicted SNR ----
    ok = ~defect & np.isfinite(phi) & (phi > 0)
    for name in ("M1", "M2", "M3", "M3j"):
        ok &= ~results[name].filled & np.isfinite(snr_rel[name]) & (snr_rel[name] > 0)
    phi_ok = phi[ok].astype(np.float64)
    sitewise = {
        "n_sites": int(ok.sum()),
        "median_predicted_snr": {
            name: float(np.median(phi_ok * snr_rel[name][ok])) for name in snr_rel
        },
        "ratios": {},
        "note": "SNR = Φ̃·Σw/sqrt(Σw²v), v = (K·x + σ_r²)/t² on the measured frames; "
        "shot and read noise only.",
    }
    ratio_maps = {}
    for a, b in (("M3", "M1"), ("M3j", "M1"), ("M3", "M2"), ("M3j", "M2"), ("M3j", "M3")):
        r = snr_rel[a][ok] / snr_rel[b][ok]
        if b == "M1" and a in ("M3", "M3j"):
            ratio_maps[f"{a}/{b}"] = r[::4]  # every 4th site is plenty for the histogram
        sitewise["ratios"][f"{a}/{b}"] = {
            "median": float(np.median(r)),
            "p5": float(np.percentile(r, 5)),
            "pct_worse_gt_10": 100.0 * float(np.mean(r < 0.9)),
            "pct_better_gt_5": 100.0 * float(np.mean(r > 1.05)),
        }
    for name, value in sitewise["median_predicted_snr"].items():
        print(f"  median predicted SNR {name}: {value:.1f}")
    for key, s in sitewise["ratios"].items():
        print(
            f"  {key}: median {s['median']:.3f}, p5 {s['p5']:.3f}, "
            f"worse >10% on {s['pct_worse_gt_10']:.1f}%, better >5% on {s['pct_better_gt_5']:.1f}%"
        )
    del snr_rel, phi_ok

    # ---- moving bracket: false color on the Step 11 crop ----
    moving = _moving_false_color(config, alignment, levels, defect, lo, hi_fraction, Path(args.merge_v2))
    if moving:
        print("  moving crop false-color px (>20% of luminance): " + ", ".join(
            f"{k} {v}" for k, v in moving["false_color_px"].items()
        ))

    keep = ~defect & ~results["M3"].filled
    summary = {
        "set": args.set,
        "role": args.role,
        "files": files,
        "times_s": [float(t) for t in times],
        "nominal_s": [float(t) for t in nominal],
        "lo_dn": lo,
        "hi_fraction": hi_fraction,
        "K": K,
        "sr2": SR2,
        "joint_policy": (
            "M3 cuts per site (noise-optimal on a static scene). M3j cuts whole 2x2 blocks "
            "(no dilation): removes false color under motion at the cost of the other "
            "channels' long-frame samples where one channel nears hi. M2's dilation is "
            "not used in M3/M3j."
        ),
        "methods": {name: _stats(results[name], defect) for name in ("M1", "M2", "M3", "M3j", "M3e")},
        "sitewise_predicted_snr": sitewise,
        "moving": moving,
        "median_M3e_over_M3": float(
            np.median(results["M3e"].radiance[keep] / np.maximum(results["M3"].radiance[keep], 1e-6))
        ),
        "median_predicted_std_M3": float(np.nanmedian(np.sqrt(results["M3"].variance[keep]))),
    }
    for name in ("M1", "M2", "M3", "M3j", "M3e"):
        s = summary["methods"][name]
        print(f"  {name}: filled={s['n_filled']}  median={s['median_dn_per_s']:.4g} DN/s")
    print(
        f"  M3e/M3 median {summary['median_M3e_over_M3']:.4f}; "
        f"median σ̃(M3) {summary['median_predicted_std_M3']:.3g} DN/s"
    )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "merge_v3.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez_compressed(
        out / "merge_v3.npz",
        **{f"{n}_radiance": results[n].radiance for n in ("M1", "M2", "M3", "M3j", "M3e")},
        **{f"{n}_variance": results[n].variance for n in ("M3", "M3j")},
        **{f"{n}_filled": results[n].filled for n in ("M1", "M2", "M3", "M3j", "M3e")},
        phi_tilde=phi,
        defect=defect,
        times_s=times,
    )
    _plot(results["M3"], defect, ratio_maps, out / "merge_v3.png")
    print(f"wrote {out / 'merge_v3.json'}, merge_v3.npz, merge_v3.png")
    return 0


def _accumulate(acc: dict, sv: dict, cache: dict, frame: np.ndarray, i: int, times: np.ndarray) -> None:
    v = (np.float32(K) * np.maximum(frame, 0.0) + np.float32(SR2)) / np.float32(times[i] ** 2)
    for name, merge in acc.items():
        merge.add(frame, i)
        w = cache[name]
        sv[name] += w * w * v
    del v


def _relative_snr(wsum: np.ndarray, sv: np.ndarray) -> np.ndarray:
    """Σw / sqrt(Σw²v): predicted SNR divided by Φ."""
    out = np.full(wsum.shape, np.nan, dtype=np.float32)
    good = (wsum > 0) & (sv > 0)
    out[good] = wsum[good] / np.sqrt(sv[good])
    return out


def _warped(paths, shifts):
    for i, frame in enumerate(iter_mosaics(paths)):
        dx, dy = shifts[i]
        if np.hypot(dx, dy) >= SKIP_PX:
            frame = warp_mosaic(frame, dx, dy)
        yield frame


def _moving_false_color(config, alignment, levels, defect, lo, hi_fraction, v2_path: Path) -> dict | None:
    """M1, M2, M3, M3j on the Step 11 moving crop (with a margin): false-color pixel counts."""
    if not v2_path.is_file():
        return None
    import run_merge_v2 as v2

    box = json.loads(v2_path.read_text(encoding="utf-8"))["moving"]["box"]
    r0, c0, r1, c1 = box
    m = 48
    R0, C0 = max(r0 - m, 0), max(c0 - m, 0)
    R1, C1 = min(r1 + m, defect.shape[0]), min(c1 + m, defect.shape[1])
    paths, rows = bracket_rows(config, "moving", skip=set(config.frames.get("dim", [])))
    files = [r["file"] for r in rows]
    shifts = shifts_for(files, alignment) if alignment else [(0.0, 0.0)] * len(files)
    frames = [f[R0:R1, C0:C1].copy() for f in _warped(paths, shifts)]
    t = np.array([float(r["nominal_t"]) for r in rows], dtype=np.float64)
    d = defect[R0:R1, C0:C1]
    hi = make_hi_map(d.shape, levels, hi_fraction)
    clip = make_hi_map(d.shape, levels, CLIP_FRACTION)

    def run(fn):
        acc = WeightedMerge(t, fn, lo=lo, defect=d, clip_level=clip)
        for i, f in enumerate(frames):
            acc.add(f, i)
        return acc.finish().radiance

    m2 = run(lambda x, i: hat_weight_joint(x, lo, hi, d))
    phi = smooth_phi(m2, defect=d)
    variants = {
        "M1": lambda x, i: hat_weight(x, lo, hi),
        "M2": lambda x, i: hat_weight_joint(x, lo, hi, d),
        "M3": lambda x, i: optimal_weights(x, t[i], phi, K, SR2, lo, hi, clip_level=clip, defect=d),
        "M3j": lambda x, i: optimal_weights(
            x, t[i], phi, K, SR2, lo, hi, clip_level=clip, defect=d, joint="block"
        ),
    }
    inner = [r0 - R0, c0 - C0, r1 - R0, c1 - C0]
    counts = {}
    for name, fn in variants.items():
        rgb = v2._rgb(run(fn), d, inner)
        counts[name] = v2._false_color_stats(rgb)["n_rel_gt_20pct"]
    return {"box": box, "n_pixels": int((r1 - r0) * (c1 - c0)), "false_color_px": counts}


def _stats(result, defect: np.ndarray) -> dict:
    rad = result.radiance.astype(np.float64)
    keep = ~result.filled & ~defect & np.isfinite(rad) & (rad > 0)
    out = {
        "method": result.method,
        "n_filled": int(result.filled.sum()),
        "median_dn_per_s": float(np.median(rad[keep])) if np.any(keep) else None,
        "p10_dn_per_s": float(np.percentile(rad[keep], 10)) if np.any(keep) else None,
        "p90_dn_per_s": float(np.percentile(rad[keep], 90)) if np.any(keep) else None,
    }
    if getattr(result, "variance", None) is not None:
        std = np.sqrt(result.variance.astype(np.float64))
        out["median_predicted_std"] = float(np.nanmedian(std[keep])) if np.any(keep) else None
    return out


def _plot(m3, defect, ratio_maps: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    ax = axes[0]
    from run_merge_v1 import _preview

    block = _preview(m3.radiance, defect | m3.filled, step=4)
    pos = block[np.isfinite(block) & (block > 0)]
    vmin, vmax = float(np.percentile(pos, 5)), float(np.percentile(pos, 99))
    im = ax.imshow(np.log10(np.clip(block, vmin, None)), cmap="magma", vmin=np.log10(vmin), vmax=np.log10(vmax))
    ax.set_title(f"M3 radiance (filled {int(m3.filled.sum())})", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="log10 DN/s")
    ax = axes[1]
    bins = np.linspace(0.5, 1.3, 81)
    for key, color in (("M3/M1", "C0"), ("M3j/M1", "C3")):
        r = ratio_maps[key]
        ax.hist(np.clip(r, bins[0], bins[-1]), bins=bins, histtype="step", lw=1.5, color=color,
                weights=np.full(r.size, 100.0 / r.size), label=key)
    ax.axvline(1.0, color="k", lw=0.8)
    ax.set_xlabel("predicted SNR ratio, site by site (clipped to 0.5-1.3)")
    ax.set_ylabel("% of sites")
    ax.set_title("Per-site cuts (M3) vs joint blocks (M3j), against M1", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.suptitle("Step 12: noise-optimal merge on bracket A", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
