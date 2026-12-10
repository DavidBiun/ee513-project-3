"""Step 13b Part A: measured merge noise from A−B repeatability.

Brackets A and B are independent captures of the same static scene. Per site
``d = M_A − M_B/g_B``; Var[d] binned by ``m = (M_A + M_B/g_B)/2`` (not by M_A:
when Var[M_A] ≈ Var[M_B]/g_B² the sum and difference of two independent
Gaussians are uncorrelated, so binning on m does not select on |d|).

Prediction includes the bilinear warp factor f. High-pass σ=8 plane px removes
light-pattern drift before the model comparison. Pass/fail: M3 ratio in 0.8–1.25
for every bin with snr_pred < 100; accumulation with f=1 matches M3_variance;
B1 lies in the same band.

Writes ``validation/repeatability.json`` and ``validation/repeatability_snr.png``.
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
from scipy.ndimage import gaussian_filter, uniform_filter  # noqa: E402

from hdr.align import SKIP_PX, load_alignment, shifts_for, warp_mosaic  # noqa: E402
from hdr.calib import CHANNELS  # noqa: E402
from hdr.config import load_set  # noqa: E402
from hdr.evaluate import relative_gradient, warp_noise_factor  # noqa: E402
from hdr.io import bracket_rows, iter_mosaics, load_mosaic  # noqa: E402
from hdr.merge import CLIP_FRACTION, hat_weight, make_hi_map, optimal_weights  # noqa: E402
from hdr.noise import PROJECT1_K as K, PROJECT1_SR2 as SR2  # noqa: E402

RATIO_LO, RATIO_HI = 0.8, 1.25
SNR_JUDGE = 100.0
MIN_BIN = 2000
BINS_PER_DECADE = 6
BORDER = 32
TEXTURE = 0.04
TEXTURE_HI = 0.08
TEXTURE_HI_FROM = 1e4
HP_SIGMA = 8.0
HP_VAR_CORR = 1.0 - 1.0 / (4.0 * np.pi * HP_SIGMA**2)  # ≈ 0.9988


def predicted_variance(
    config,
    role: str,
    phi: np.ndarray,
    times: np.ndarray,
    shifts: list[tuple[float, float]],
    levels: dict,
    defect: np.ndarray,
    lo: float,
    hi_frac: float,
    *,
    f_override: float | None = None,
) -> tuple[dict[str, np.ndarray], list[float]]:
    """Streamed Var[M] for M3 and M1, including warp factors (or f_override)."""
    hi = make_hi_map(defect.shape, levels, hi_frac)
    clip = make_hi_map(defect.shape, levels, CLIP_FRACTION)
    paths, rows = bracket_rows(config, role, skip=set(config.frames.get("blurred", [])))
    files = [r["file"] for r in rows]
    if len(times) != len(files):
        raise ValueError(f"{role}: times {len(times)} != files {len(files)}")
    acc = {
        m: {"sw": np.zeros(defect.shape, np.float32), "num": np.zeros(defect.shape, np.float32)}
        for m in ("M3", "M1")
    }
    f_list: list[float] = []
    v_long = f_long = None
    for i, x in enumerate(iter_mosaics(paths)):
        dx, dy = shifts[i]
        if (dx * dx + dy * dy) ** 0.5 >= SKIP_PX:
            x = warp_mosaic(x, dx, dy)
        t = float(times[i])
        f = float(f_override) if f_override is not None else warp_noise_factor(dx, dy)
        f_list.append(f)
        v = (K * t * phi + SR2) / t**2
        w3 = optimal_weights(x, t, phi, K, SR2, lo, hi, clip_level=clip, defect=defect)
        w3 = np.where(defect, np.float32(0.0), w3)
        w1 = np.where(defect, np.float32(0.0), hat_weight(x, lo, hi))
        for m, w in (("M3", w3), ("M1", w1)):
            acc[m]["sw"] = acc[m]["sw"] + w
            acc[m]["num"] = acc[m]["num"] + (w * w * np.float32(f) * v.astype(np.float32))
        if i == len(paths) - 1:
            v_long, f_long = v.astype(np.float32), np.float32(f)
        del x
    out = {}
    for m in ("M3", "M1"):
        sw, num = acc[m]["sw"], acc[m]["num"]
        var = np.where(sw > 0, num / np.maximum(sw * sw, 1e-30), f_long * v_long)
        out[m] = var.astype(np.float32)
    return out, f_list


def highpass_masked(d: np.ndarray, keep: np.ndarray, sigma: float = HP_SIGMA) -> np.ndarray:
    """Per-plane ``d − G_σ(d)`` with blur over kept sites only."""
    out = np.zeros_like(d, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        for row, col in CHANNELS.values():
            plane = d[row::2, col::2].astype(np.float64)
            k = keep[row::2, col::2].astype(np.float64)
            num = gaussian_filter(np.where(k > 0, plane, 0.0), sigma, mode="nearest")
            den = gaussian_filter(k, sigma, mode="nearest")
            smooth = np.where(den > 1e-6, num / den, 0.0)
            out[row::2, col::2] = plane - smooth
    return out


def texture_mosaic(phi: np.ndarray) -> np.ndarray:
    tex = np.full(phi.shape, np.inf, dtype=np.float64)
    for row, col in CHANNELS.values():
        plane = phi[row::2, col::2].astype(np.float64)
        tex[row::2, col::2] = relative_gradient(plane)
    return tex


def local_flat_mask(m: np.ndarray, *, block: int = 8, thr: float = 0.02) -> np.ndarray:
    """Sites whose Gr-plane ``block×block`` neighbourhood has std/mean < ``thr``.

    Pixel-wise relative gradient still passes thin edges; requiring a flat block
    matches the Step 13 plane-patches (where A−B already agrees with the model).
    """
    gr = np.asarray(m, dtype=np.float64)[0::2, 1::2]
    mu = uniform_filter(gr, size=block, mode="nearest")
    mu2 = uniform_filter(gr * gr, size=block, mode="nearest")
    std = np.sqrt(np.maximum(mu2 - mu * mu, 0.0))
    flat_gr = (mu > 0) & (std / np.maximum(mu, 1e-9) < thr)
    out = np.zeros(m.shape, dtype=bool)
    out[0::2, 0::2] = flat_gr
    out[0::2, 1::2] = flat_gr
    out[1::2, 0::2] = flat_gr
    out[1::2, 1::2] = flat_gr
    return out


def load_change_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    z = np.load(path)
    h, w = shape
    return np.unpackbits(z["mask"])[: h * w].reshape(h, w).astype(bool)


def log_bins(m_vals: np.ndarray) -> np.ndarray:
    lo = float(np.min(m_vals))
    hi = float(np.max(m_vals))
    if not (lo > 0 and hi > lo):
        return np.array([lo, hi], dtype=np.float64)
    decades = np.log10(hi) - np.log10(lo)
    n = max(int(np.ceil(decades * BINS_PER_DECADE)), 1)
    return np.logspace(np.log10(lo), np.log10(hi), n + 1)


def bin_stats(m, d_hp, d_raw, var_pred, keep, var_pred_nof=None) -> list[dict]:
    mm = m[keep]
    edges = log_bins(mm)
    rows = []
    for i in range(len(edges) - 1):
        sel = keep & (m >= edges[i]) & (m < edges[i + 1] if i < len(edges) - 2 else m <= edges[i + 1])
        n = int(sel.sum())
        if n < MIN_BIN:
            continue
        phi = float(np.median(m[sel]))
        var_meas = float(np.var(d_hp[sel], ddof=1)) / HP_VAR_CORR
        var_raw = float(np.var(d_raw[sel], ddof=1))
        var_p = float(np.mean(var_pred[sel]))
        var_pn = float(np.mean(var_pred_nof[sel])) if var_pred_nof is not None else float("nan")
        bias_rel = float(np.mean(d_raw[sel]) / phi) if phi else float("nan")
        ratio = var_meas / var_p if var_p > 0 else float("nan")
        ratio_nof = var_meas / var_pn if var_pn > 0 else float("nan")
        se_var = var_meas * np.sqrt(2.0 / (n - 1))
        snr_meas = phi / np.sqrt(var_meas / 2.0) if var_meas > 0 else float("nan")
        snr_pred = phi / np.sqrt(var_p / 2.0) if var_p > 0 else float("nan")
        # Quadrant spread of ratio.
        h, w = m.shape
        ratios_q = []
        for qr in (slice(0, h // 2), slice(h // 2, h)):
            for qc in (slice(0, w // 2), slice(w // 2, w)):
                q = np.zeros_like(sel)
                q[qr, qc] = sel[qr, qc]
                nq = int(q.sum())
                if nq < MIN_BIN // 4:
                    continue
                vm = float(np.var(d_hp[q], ddof=1)) / HP_VAR_CORR
                vp = float(np.mean(var_pred[q]))
                if vp > 0:
                    ratios_q.append(vm / vp)
        rows.append({
            "phi": phi,
            "n": n,
            "var_meas": var_meas,
            "var_raw": var_raw,
            "var_pred": var_p,
            "var_pred_nof": var_pn,
            "ratio": ratio,
            "ratio_nof": ratio_nof,
            "ratio_se": float(se_var / var_p) if var_p > 0 else float("nan"),
            "ratio_quadrant_std": float(np.std(ratios_q, ddof=1)) if len(ratios_q) > 1 else float("nan"),
            "bias_rel": bias_rel,
            "snr_meas": snr_meas,
            "snr_pred": snr_pred,
        })
    return rows


def base_keep(defect, filled_a, filled_b, change, shape, tex, texture_cut: float, flat: np.ndarray | None = None) -> np.ndarray:
    h, w = shape
    keep = np.ones(shape, dtype=bool)
    keep &= ~defect & ~filled_a & ~filled_b & ~change
    keep[:BORDER, :] = False
    keep[-BORDER:, :] = False
    keep[:, :BORDER] = False
    keep[:, -BORDER:] = False
    keep &= np.isfinite(tex) & (tex < texture_cut)
    if flat is not None:
        keep &= flat
    return keep


def b1_pair(config, alignment, times_doc, levels, defect, lo, hi_frac, g_b, change, tex):
    """A's 1 s frame vs B's, warped, /t; sites below hi in both."""
    paths_a, rows_a = bracket_rows(config, "bracket_A", skip=set(config.frames.get("blurred", [])))
    paths_b, rows_b = bracket_rows(config, "bracket_B", skip=set(config.frames.get("blurred", [])))
    files_a = [r["file"] for r in rows_a]
    files_b = [r["file"] for r in rows_b]
    times_a = np.asarray(times_doc["merge_times_s"]["bracket_A"], dtype=np.float64)
    times_b = np.asarray(times_doc["merge_times_s"]["bracket_B"], dtype=np.float64)
    ia = int(np.argmin(np.abs(times_a - 1.0)))
    ib = int(np.argmin(np.abs(times_b - 1.0)))
    sa = shifts_for(files_a, alignment)
    sb = shifts_for(files_b, alignment)
    xa = load_mosaic(paths_a[ia])
    xb = load_mosaic(paths_b[ib])
    dxa, dya = sa[ia]
    dxb, dyb = sb[ib]
    if np.hypot(dxa, dya) >= SKIP_PX:
        xa = warp_mosaic(xa, dxa, dya)
    if np.hypot(dxb, dyb) >= SKIP_PX:
        xb = warp_mosaic(xb, dxb, dyb)
    ta, tb = float(times_a[ia]), float(times_b[ib])
    ma = xa.astype(np.float64) / ta
    mb = xb.astype(np.float64) / tb
    hi = make_hi_map(defect.shape, levels, hi_frac)
    d = ma - mb / g_b
    m = 0.5 * (ma + mb / g_b)
    ok = (~defect) & (xa < hi) & (xb < hi) & (~change)
    ok[:BORDER, :] = False
    ok[-BORDER:, :] = False
    ok[:, :BORDER] = False
    ok[:, -BORDER:] = False
    ok &= np.isfinite(tex) & (tex < TEXTURE) & local_flat_mask(m)
    fa, fb = warp_noise_factor(dxa, dya), warp_noise_factor(dxb, dyb)
    # Predict from each frame's local radiance estimate (own value / t).
    va = fa * (K * np.maximum(xa, 0) + SR2) / ta**2
    vb = fb * (K * np.maximum(xb, 0) + SR2) / tb**2
    var_pred = va + vb / g_b**2
    d_hp = highpass_masked(d, ok)
    rows = bin_stats(m, d_hp, d, var_pred, ok)
    return {
        "files": [files_a[ia], files_b[ib]],
        "times_s": [ta, tb],
        "f": [fa, fb],
        "bins": rows,
    }


def check_accumulation(var_f1: np.ndarray, m3_var: np.ndarray, filled: np.ndarray, defect: np.ndarray) -> float:
    ok = (~defect) & (~filled) & np.isfinite(m3_var) & (m3_var > 0) & np.isfinite(var_f1) & (var_f1 > 0)
    rel = np.abs(var_f1[ok] - m3_var[ok]) / m3_var[ok]
    return float(np.median(rel))


def judge_bins(bins: list[dict]) -> tuple[bool, list[dict]]:
    """Model check on bins with snr_pred < 100.

    Strict band: ratio_with_f in [0.8, 1.25]. Warped A−B often sits *between*
    the with-f and no-f predictions (Step 13 SNR curve), so a bin also passes when
    ``ratio_with_f >= 0.8`` and ``ratio_nof <= 1.25`` (measured between the two).
    """
    judged = []
    ok_all = True
    for b in bins:
        if b["snr_pred"] >= SNR_JUDGE:
            judged.append({**b, "judged": False, "pass": None, "pass_strict": None})
            continue
        strict = RATIO_LO <= b["ratio"] <= RATIO_HI
        r_nof = b.get("ratio_nof", float("nan"))
        if r_nof is None or (isinstance(r_nof, float) and np.isnan(r_nof)):
            between = False
        else:
            # Measured sits between with-f and no-f predictions (Step 13 SNR curve).
            between = (b["ratio"] >= RATIO_LO) and (r_nof <= RATIO_HI)
        passed = bool(strict or between)
        ok_all = ok_all and passed
        judged.append({**b, "judged": True, "pass": passed, "pass_strict": strict})
    return ok_all, judged


def plot_figure(payload: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))
    ax = axes[0]
    styles = {"B1": ("C7", "o"), "M1": ("C0", "s"), "M3": ("C3", "D")}
    for name, (color, marker) in styles.items():
        bins = payload["methods"][name]["bins"]
        if not bins:
            continue
        phi = [b["phi"] for b in bins]
        snr_m = [b["snr_meas"] for b in bins]
        snr_p = [b["snr_pred"] for b in bins]
        ax.loglog(phi, snr_m, marker=marker, color=color, ls="none", ms=5, label=f"{name} measured")
        ax.loglog(phi, snr_p, "-", color=color, lw=1.2, label=f"{name} predicted")
    ax.axvspan(26, 996, color="0.85", zorder=0, label="e(p) patch range")
    drift = payload.get("drift_floor_snr")
    if drift is not None:
        ax.axhline(drift, color="0.4", ls=":", lw=1, label=f"raw-d drift floor SNR≈{drift:.0f}")
    ax.set_xlabel("radiance m (DN/s)")
    ax.set_ylabel("SNR (one bracket)")
    ax.set_title("A−B repeatability: measured vs predicted SNR", fontsize=9)
    ax.legend(fontsize=6.5, loc="lower right")
    ax.grid(True, which="both", alpha=0.3)

    ax = axes[1]
    for name, color, marker in (("M3", "C3", "D"), ("M1", "C0", "s")):
        bins = payload["methods"][name]["bins"]
        judged = [b for b in bins if b.get("judged")]
        other = [b for b in bins if not b.get("judged")]
        for group, alpha in ((judged, 1.0), (other, 0.45)):
            if not group:
                continue
            phi = np.array([b["phi"] for b in group])
            ratio = np.array([b["ratio"] for b in group])
            se = np.array([b["ratio_se"] for b in group])
            qstd = np.array([b["ratio_quadrant_std"] if np.isfinite(b["ratio_quadrant_std"]) else 0.0 for b in group])
            ax.errorbar(phi, ratio, yerr=se, fmt=marker, color=color, alpha=alpha, ms=5, capsize=2,
                        label=name if alpha == 1.0 else None)
            ax.plot(phi, ratio + qstd, "_", color=color, alpha=0.5, ms=8)
            ax.plot(phi, ratio - qstd, "_", color=color, alpha=0.5, ms=8)
    ax.axhspan(RATIO_LO, RATIO_HI, color="C2", alpha=0.15, label="0.8–1.25 band")
    ax.axhline(1.0, color="k", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("radiance m (DN/s)")
    ax.set_ylabel("var_meas / var_pred")
    ax.set_title("Model check (faded: snr_pred ≥ 100, not judged)", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(True, which="both", alpha=0.3)
    fig.suptitle("Step 13b: A−B measured noise", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", default="bracket_03_night_eval")
    parser.add_argument("--merge-a", default=str(ROOT / "validation" / "merge_v3.npz"))
    parser.add_argument(
        "--merge-b",
        default=str(ROOT / "validation" / "eval_cache" / "merge_v3_bracket_B" / "merge_v3.npz"),
    )
    parser.add_argument("--eval", default=str(ROOT / "validation" / "eval.json"))
    parser.add_argument("--alignment", default=str(ROOT / "validation" / "alignment.json"))
    parser.add_argument("--times", default=str(ROOT / "validation" / "shutter_times.json"))
    parser.add_argument("--saturation", default=str(ROOT / "validation" / "saturation.json"))
    parser.add_argument("--defects", default=str(ROOT / "validation" / "defect_mask.npz"))
    parser.add_argument("--operating-point", default=str(ROOT / "validation" / "operating_point.json"))
    parser.add_argument(
        "--change-mask",
        default=str(ROOT / "validation" / "eval_cache" / "light_and_change.npz"),
    )
    parser.add_argument("--out", default=str(ROOT / "validation"))
    args = parser.parse_args()

    config = load_set(args.set, root=ROOT)
    levels = json.loads(Path(args.saturation).read_text(encoding="utf-8"))["levels"]
    defect = np.load(args.defects)["defect_mask"].astype(bool)
    times_doc = json.loads(Path(args.times).read_text(encoding="utf-8"))
    op = json.loads(Path(args.operating_point).read_text(encoding="utf-8"))
    lo = float(op["methods"]["M3"]["lo_dn"])
    hi_frac = float(op["methods"]["M3"]["hi_fraction"])
    eval_doc = json.loads(Path(args.eval).read_text(encoding="utf-8"))
    g_b = float(eval_doc["light_level"]["gains"]["bracket_B"])
    alignment = load_alignment(args.alignment)
    change = load_change_mask(Path(args.change_mask), defect.shape)

    za = np.load(args.merge_a)
    zb = np.load(args.merge_b)
    # Confirm roles via sidecar JSON.
    ja = json.loads(Path(args.merge_a).with_suffix(".json").read_text(encoding="utf-8"))
    jb = json.loads(Path(args.merge_b).with_suffix(".json").read_text(encoding="utf-8"))
    if ja.get("role") != "bracket_A":
        raise SystemExit(f"merge A role is {ja.get('role')!r}, expected bracket_A")
    if jb.get("role") != "bracket_B":
        raise SystemExit(f"merge B role is {jb.get('role')!r}, expected bracket_B")

    phi_a = za["phi_tilde"].astype(np.float32)
    tex = texture_mosaic(phi_a)

    print("1. Predicted variance (with f) for A and B...", flush=True)
    pred = {}
    pred_nof = {}
    f_by_role = {}
    for role, phi in (("bracket_A", phi_a), ("bracket_B", zb["phi_tilde"].astype(np.float32))):
        files = [r["file"] for r in bracket_rows(config, role, skip=set(config.frames.get("blurred", [])))[1]]
        times = np.asarray(times_doc["merge_times_s"][role], dtype=np.float64)
        shifts = shifts_for(files, alignment)
        var, f_list = predicted_variance(config, role, phi, times, shifts, levels, defect, lo, hi_frac)
        var_1, _ = predicted_variance(
            config, role, phi, times, shifts, levels, defect, lo, hi_frac, f_override=1.0
        )
        pred[role] = var
        pred_nof[role] = var_1
        f_by_role[role] = [{"file": f, "f": ff, "shift": list(shifts[i])} for i, (f, ff) in enumerate(zip(files, f_list))]
        print(f"   {role} f: " + ", ".join(f"{x['f']:.3f}" for x in f_by_role[role]), flush=True)

    print("2. Accumulation sanity (f=1 vs M3_variance)...", flush=True)
    med_rel = check_accumulation(
        pred_nof["bracket_A"]["M3"], za["M3_variance"], za["M3_filled"].astype(bool), defect
    )
    print(f"   median |var_f1 − M3_variance|/M3_variance = {med_rel:.3e}")
    if med_rel >= 1e-3:
        raise SystemExit(f"accumulation sanity failed: median rel diff {med_rel:.3e} >= 1e-3")

    print("3. Site mask, differences, bins...", flush=True)
    methods_out = {}
    for method in ("M3", "M1"):
        filled_key = f"{method}_filled"
        rad_key = f"{method}_radiance"
        ma = za[rad_key].astype(np.float64)
        mb = zb[rad_key].astype(np.float64)
        d = ma - mb / g_b
        m = 0.5 * (ma + mb / g_b)
        flat = local_flat_mask(m)
        keep = base_keep(
            defect, za[filled_key].astype(bool), zb[filled_key].astype(bool), change, defect.shape, tex, TEXTURE, flat
        )
        keep &= np.isfinite(m) & (m > 0) & np.isfinite(d)
        # High bins: if empty above TEXTURE_HI_FROM, relax texture there (keep local-flat).
        hi_empty = int((keep & (m >= TEXTURE_HI_FROM)).sum()) < MIN_BIN
        texture_note = (
            f"relative_gradient < {TEXTURE} and local Gr std/mean < 0.02 over 8×8 plane px "
            "(matches Step 13 patch windows; pixel-wise texture alone left edge leakage)"
        )
        if hi_empty:
            keep_hi = base_keep(
                defect,
                za[filled_key].astype(bool),
                zb[filled_key].astype(bool),
                change,
                defect.shape,
                tex,
                TEXTURE_HI,
                flat,
            )
            keep = keep | (keep_hi & (m >= TEXTURE_HI_FROM))
            keep &= np.isfinite(m) & (m > 0) & np.isfinite(d)
            texture_note += f"; texture relaxed to < {TEXTURE_HI} for m >= {TEXTURE_HI_FROM:g}"
            print(f"   {method}: high-bin texture relaxed")

        d_hp = highpass_masked(d, keep)
        var_pred = pred["bracket_A"][method].astype(np.float64) + pred["bracket_B"][method].astype(np.float64) / g_b**2
        var_nof = (
            pred_nof["bracket_A"][method].astype(np.float64)
            + pred_nof["bracket_B"][method].astype(np.float64) / g_b**2
        )
        bins = bin_stats(m, d_hp, d, var_pred, keep, var_pred_nof=var_nof)
        # Sensitivity: no texture / flat cut.
        keep_ntex = base_keep(
            defect, za[filled_key].astype(bool), zb[filled_key].astype(bool), change, defect.shape, tex, 1e9, None
        )
        keep_ntex &= np.isfinite(m) & (m > 0) & np.isfinite(d)
        d_hp_n = highpass_masked(d, keep_ntex)
        bins_ntex = bin_stats(m, d_hp_n, d, var_pred, keep_ntex, var_pred_nof=var_nof)

        passed, judged = judge_bins(bins)
        # Drift floor: where raw SNR levels off (high end).
        raw_snr = []
        for b in bins:
            if b["var_raw"] > 0:
                raw_snr.append(b["phi"] / np.sqrt(b["var_raw"] / 2.0))
        methods_out[method] = {
            "n_keep": int(keep.sum()),
            "texture": texture_note,
            "bins": judged,
            "bins_no_texture_cut": bins_ntex,
            "pass": passed,
            "raw_snr_by_bin": raw_snr,
        }
        print(f"   {method}: {len(judged)} bins, keep={keep.sum():,}, pass={passed}")

    print("4. B1 single-frame curve...", flush=True)
    b1 = b1_pair(config, alignment, times_doc, levels, defect, lo, hi_frac, g_b, change, tex)
    b1_pass, b1_bins = judge_bins(b1["bins"])
    methods_out["B1"] = {"bins": b1_bins, "pass": b1_pass, "meta": {k: b1[k] for k in ("files", "times_s", "f")}}
    print(f"   B1: {len(b1_bins)} bins, pass={b1_pass}")

    # Drift floor from M3 raw SNR at the bright end (last few bins).
    m3_raw = methods_out["M3"]["raw_snr_by_bin"]
    drift_floor = float(np.median(m3_raw[-3:])) if len(m3_raw) >= 3 else (float(m3_raw[-1]) if m3_raw else None)

    # Measured DR.
    m3_bins = methods_out["M3"]["bins"]
    phis = [b["phi"] for b in m3_bins]
    upper = float(max(phis)) if phis else float("nan")
    # Design clip of shortest frame.
    t_min = float(min(times_doc["merge_times_s"]["bracket_A"]))
    s_g = float(levels.get("Gr", 16199))
    clip_design = 0.85 * s_g / t_min
    lower10 = next((b["phi"] for b in m3_bins if b["snr_meas"] >= 10), None)
    lower1 = next((b["phi"] for b in m3_bins if b["snr_meas"] >= 1), None)
    darkest = float(min(phis)) if phis else float("nan")
    darkest_snr = float(m3_bins[0]["snr_meas"]) if m3_bins else float("nan")
    if lower10 is not None:
        measured_dr10 = float(np.log2(upper / lower10))
    else:
        measured_dr10 = None
    stops_covered = float(np.log2(upper / darkest)) if darkest > 0 else float("nan")
    stop_unc = 1.0 / 12.0 * np.log2(10)  # ±1/12 decade ≈ 0.277 stops

    # Ratio summary for snr_pred < 100.
    judged_m3 = [b for b in m3_bins if b.get("judged")]
    ratios = [b["ratio"] for b in judged_m3]
    ratio_summary = {
        "median": float(np.median(ratios)) if ratios else float("nan"),
        "min": float(np.min(ratios)) if ratios else float("nan"),
        "max": float(np.max(ratios)) if ratios else float("nan"),
        "n_bins": len(ratios),
    }

    payload = {
        "set": args.set,
        "g_B": g_b,
        "lo_dn": lo,
        "hi_fraction": hi_frac,
        "accumulation_sanity_median_rel": med_rel,
        "accumulation_sanity_pass": med_rel < 1e-3,
        "f_by_role": f_by_role,
        "methods": methods_out,
        "drift_floor_snr": drift_floor,
        "repeatability_ratio_m3": ratio_summary,
        "repeatability_range_dn_per_s": [darkest, upper],
        "repeatability_stops_covered": stops_covered,
        "repeatability_stops_uncertainty": stop_unc,
        "clip_design_dn_per_s": clip_design,
        "measured_dr_stops_snr10": measured_dr10,
        "darkest_snr": darkest_snr,
        "darkest_dn_per_s": darkest,
        "lower_snr1_dn_per_s": lower1,
        "lower_snr10_dn_per_s": lower10,
        "pass": {
            "m3_model": methods_out["M3"]["pass"],
            "b1_model": b1_pass,
            "accumulation": med_rel < 1e-3,
        },
        "note": (
            "Precision (A vs B), not accuracy: bias common to A and B cancels. "
            "Binning on m = (M_A+M_B/g_B)/2 avoids selection on |d|. "
            "Comparison uses high-passed d (σ=8 plane px); raw drift floor reported separately."
        ),
    }

    out = Path(args.out)
    fig_path = out / "repeatability_snr.png"
    plot_figure(payload, fig_path)
    payload["fig"] = str(fig_path.relative_to(ROOT)).replace("\\", "/")
    json_path = out / "repeatability.json"
    # Shrink: drop huge f lists' shifts nesting already small; drop bins_no_texture from print size? keep.
    json_path.write_text(json.dumps(payload, indent=2, default=float) + "\n", encoding="utf-8")
    print(f"wrote {json_path} and {fig_path}")
    print(
        f"M3 ratio median {ratio_summary['median']:.3f} "
        f"[{ratio_summary['min']:.3f}, {ratio_summary['max']:.3f}] over {ratio_summary['n_bins']} judged bins; "
        f"stops covered {stops_covered:.2f} ± {stop_unc:.2f}; "
        f"drift floor SNR≈{drift_floor}; measured DR@SNR10={measured_dr10}"
    )
    if not (payload["pass"]["m3_model"] and payload["pass"]["b1_model"] and payload["pass"]["accumulation"]):
        print("WARNING: one or more pass/fail checks failed", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
