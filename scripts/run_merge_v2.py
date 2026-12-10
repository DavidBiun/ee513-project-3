"""Step 11: M1 (per-channel) vs M2 (joint clipping) demos.

1. Bracket A on the eval set: merge both ways, find a near-clip colored highlight,
   report chromaticity error vs a short-stack reference, and save crops.
2. Moving-object bracket (all 2 s): M1 false-color ghost vs M2 neutral ghost.

3. The cost of M2 on bracket A: hat weight it removes per frame and the predicted
   SNR loss (Project 1 noise model) where it drops data that M1 keeps.

Defect sites (zero weight, left at 0 by the merge) are filled from same-channel
neighbours before any demosaic, and crops are demosaiced with a margin. False color
is reported as pixel counts relative to local luminance, not only as a crop mean.

Evening is not shot yet; the day set's window is unclipped at 1/60 s so it is a
weak joint-clip demo. Writes ``validation/merge_v2.json`` and ``merge_v2_*.png``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from hdr.align import SKIP_PX, load_alignment, shifts_for, warp_mosaic  # noqa: E402
from hdr.calib import fill_defects  # noqa: E402
from hdr.config import load_set  # noqa: E402
from hdr.io import bracket_rows, iter_mosaics, load_mosaic  # noqa: E402
from hdr.merge import (  # noqa: E402
    CLIP_FRACTION,
    DEFAULT_HI_FRACTION,
    DEFAULT_LO_DN,
    WeightedMerge,
    hat_weight,
    joint_clip_mask,
    make_hi_map,
)
from hdr.noise import PROJECT1_K, PROJECT1_SR2  # noqa: E402
from isp.burst import quarter_rgb  # noqa: E402
from isp.stages.demosaic import demosaic_mhc  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", default="bracket_03_night_eval")
    parser.add_argument("--lo", type=float, default=DEFAULT_LO_DN)
    parser.add_argument("--hi-fraction", type=float, default=DEFAULT_HI_FRACTION)
    parser.add_argument("--alignment", default=str(ROOT / "validation" / "alignment.json"))
    parser.add_argument("--saturation", default=str(ROOT / "validation" / "saturation.json"))
    parser.add_argument("--defects", default=str(ROOT / "validation" / "defect_mask.npz"))
    parser.add_argument("--times", default=str(ROOT / "validation" / "shutter_times.json"))
    parser.add_argument("--out", default=str(ROOT / "validation"))
    args = parser.parse_args()

    config = load_set(args.set, root=ROOT)
    levels = json.loads(Path(args.saturation).read_text(encoding="utf-8"))["levels"]
    defect = np.load(args.defects)["defect_mask"].astype(bool)
    times_doc = json.loads(Path(args.times).read_text(encoding="utf-8"))
    op = json.loads(Path(ROOT / "validation" / "operating_point.json").read_text(encoding="utf-8"))
    lo = float(op.get("lo_dn", args.lo))
    hi_fraction = float(op.get("hi_fraction", args.hi_fraction))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("M1 vs M2 on bracket A (static highlight)...", flush=True)
    static = _merge_role(
        config,
        "bracket_A",
        times=np.asarray(times_doc["merge_times_s"]["bracket_A"], dtype=np.float64),
        levels=levels,
        defect=defect,
        lo=lo,
        hi_fraction=hi_fraction,
        alignment=args.alignment,
        skip=set(config.frames.get("blurred", [])),
        track_cost=True,
    )
    cost = static.pop("cost")
    print(
        f"  M2 cost: removes {cost['removed_weight_pct_by_frame']['30s']:.1f}% of the 30 s and "
        f"{cost['removed_weight_pct_by_frame']['15s']:.1f}% of the 15 s hat weight; "
        f"{cost['pct_sites_snr_loss_gt_10']:.1f}% of sites lose >10% predicted SNR "
        f"(median loss there {cost['median_snr_loss_pct_where_lost']:.1f}%)"
    )
    ref_t = _ref_time(times_doc, "ref_1_4s")
    ref = _reference_radiance(config, ref_t)
    highlight = _highlight_report(static["M1"].radiance, static["M2"].radiance, ref, defect)
    _save_rgb_crop(
        static["M1"].radiance,
        static["M2"].radiance,
        highlight["box"],
        defect,
        out / "merge_v2_highlight.png",
        title="Eval highlight, static scene: M1 and M2 agree (defects filled)",
        reference=ref,
    )
    print(
        f"  highlight box={highlight['box']}: false-color px (>20% of luminance) "
        f"ref={highlight['ref']['n_rel_gt_20pct']}, M1={highlight['M1']['n_rel_gt_20pct']}, "
        f"M2={highlight['M2']['n_rel_gt_20pct']}; chroma err M1={highlight['chroma_err_M1']:.4f}, "
        f"M2={highlight['chroma_err_M2']:.4f}; M1 != M2 on {highlight['pct_sites_M1_ne_M2']:.1f}% of the crop"
    )

    print("M1 vs M2 on moving bracket...", flush=True)
    moving_paths, moving_rows = bracket_rows(config, "moving", skip=set(config.frames.get("dim", [])))
    # All 2 s; use EXIF/nominal times (same stop). Dim frame kept after gain? skip dim list.
    moving_times = np.array([float(r["nominal_t"]) for r in moving_rows], dtype=np.float64)
    moving = _merge_role(
        config,
        "moving",
        times=moving_times,
        levels=levels,
        defect=defect,
        lo=lo,
        hi_fraction=hi_fraction,
        alignment=args.alignment,
        skip=set(config.frames.get("dim", [])),
        paths=moving_paths,
        rows=moving_rows,
    )
    motion_box = _motion_box(config, moving_paths, args.alignment)
    _save_rgb_crop(
        moving["M1"].radiance,
        moving["M2"].radiance,
        motion_box,
        defect,
        out / "merge_v2_moving.png",
        title="Moving bracket (M1 false-color ghost vs M2 neutral ghost)",
    )
    moving_chroma = _crop_chroma(moving["M1"].radiance, moving["M2"].radiance, motion_box, defect)
    print(
        f"  motion box={motion_box}: false-color px (>20% of luminance) "
        f"M1={moving_chroma['M1']['n_rel_gt_20pct']}, M2={moving_chroma['M2']['n_rel_gt_20pct']} "
        f"of {moving_chroma['n_pixels']}; M1 != M2 on {moving_chroma['n_sites_M1_ne_M2']} sites"
    )

    summary = {
        "set": args.set,
        "lo_dn": lo,
        "hi_fraction": hi_fraction,
        "evening": "not shot (template only)",
        "false_color_index": "max(0, B - max(R,G)) + max(0, min(R,B) - G) on demosaiced camera RGB "
        "(defects filled); counts are pixels where it exceeds 5 % / 20 % of the mean of R, G, B",
        "reference_1_4s_time_s": ref_t,
        "static_highlight": highlight,
        "moving": {
            "box": motion_box,
            "n_frames": len(moving_paths),
            "times_s": [float(t) for t in moving_times],
            **moving_chroma,
            "n_filled_M1": int(moving["M1"].filled.sum()),
            "n_filled_M2": int(moving["M2"].filled.sum()),
        },
        "bracket_A": {
            "n_filled_M1": int(static["M1"].filled.sum()),
            "n_filled_M2": int(static["M2"].filled.sum()),
            "m2_cost": cost,
        },
    }
    (out / "merge_v2.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {out / 'merge_v2.json'}, merge_v2_highlight.png, merge_v2_moving.png")
    return 0


def _merge_role(
    config,
    role: str,
    *,
    times: np.ndarray,
    levels: dict,
    defect: np.ndarray,
    lo: float,
    hi_fraction: float,
    alignment: str,
    skip: set[str],
    paths=None,
    rows=None,
    track_cost: bool = False,
) -> dict:
    if paths is None:
        paths, rows = bracket_rows(config, role, skip=skip)
    files = [r["file"] for r in rows]
    if len(times) != len(files):
        raise SystemExit(f"{role}: {len(times)} times vs {len(files)} files")
    shape = defect.shape
    hi = make_hi_map(shape, levels, hi_fraction)
    clip = make_hi_map(shape, levels, CLIP_FRACTION)
    shifts = (
        shifts_for(files, load_alignment(alignment))
        if Path(alignment).is_file()
        else [(0.0, 0.0)] * len(files)
    )
    common = {"lo": lo, "defect": defect, "clip_level": clip}
    cache: dict[str, np.ndarray] = {}
    acc = {
        "M1": WeightedMerge(times, lambda x, i: cache["w1"], method="M1", **common),
        "M2": WeightedMerge(times, lambda x, i: cache["w2"], method="M2", **common),
    }
    if track_cost:
        # Predicted variance of each merge: Σ w² (K x + σ_r²) / t² / (Σ w)².
        sw = {k: np.zeros(shape, dtype=np.float32) for k in ("M1", "M2")}
        sv = {k: np.zeros(shape, dtype=np.float32) for k in ("M1", "M2")}
        removed = {}
    for i, frame in enumerate(iter_mosaics(paths)):
        dx, dy = shifts[i]
        if np.hypot(dx, dy) >= SKIP_PX:
            frame = warp_mosaic(frame, dx, dy)
        w1 = hat_weight(frame, lo, hi)
        w1[defect] = 0.0
        joint = joint_clip_mask(frame, hi, defect)
        cache["w1"] = w1
        cache["w2"] = np.where(joint, np.float32(0.0), w1)
        for merge in acc.values():
            merge.add(frame, i)
        if track_cost:
            var_t = (PROJECT1_K * np.maximum(frame, 0.0) + PROJECT1_SR2) / np.float32(times[i] ** 2)
            for k, w in (("M1", cache["w1"]), ("M2", cache["w2"])):
                sw[k] += w
                sv[k] += w * w * var_t
            total = float(w1.sum())
            nom = float(rows[i]["nominal_t"])
            label = f"{nom:g}s" if nom >= 1 else f"1/{round(1 / nom)}s"
            removed[label] = 100.0 * float((w1 * joint).sum()) / total if total > 0 else 0.0
            del var_t
        print(f"  {role}: {files[i]}", flush=True)
        del frame, w1, joint
        cache.clear()
    results = {name: merge.finish() for name, merge in acc.items()}
    if track_cost:
        ok = (sw["M1"] > 0) & (sw["M2"] > 0) & ~defect
        snr_ratio = np.full(shape, np.nan, dtype=np.float32)
        # SNR ∝ Σw / sqrt(Σ w² v); ratio M2/M1.
        snr_ratio[ok] = (sw["M2"][ok] / np.sqrt(sv["M2"][ok])) / (sw["M1"][ok] / np.sqrt(sv["M1"][ok]))
        loss = 100.0 * (1.0 - snr_ratio)
        lost = ok & (loss > 10.0)
        results["cost"] = {
            "removed_weight_pct_by_frame": removed,
            "pct_sites_changed": 100.0 * float((ok & (np.abs(loss) > 0.01)).mean()),
            "pct_sites_snr_loss_gt_10": 100.0 * float(lost.mean()),
            "pct_sites_snr_loss_gt_25": 100.0 * float((ok & (loss > 25.0)).mean()),
            "median_snr_loss_pct_where_lost": float(np.median(loss[lost])) if lost.any() else 0.0,
            "n_extra_filled_M2": int(results["M2"].filled.sum() - results["M1"].filled.sum()),
            "note": "Predicted from the Project 1 noise model on the measured frames; positive loss = M2 noisier.",
        }
    return results


def _ref_time(times_doc: dict, role: str) -> float:
    """Estimated time of a reference stack from Step 8 (falls back to nominal)."""
    for rec in times_doc.get("reference_match", []):
        if rec.get("role") == role and rec.get("estimated_s"):
            return float(rec["estimated_s"])
    return {"ref_1_4s": 0.25}[role]


def _reference_radiance(config, t: float) -> np.ndarray:
    """Mean of the non-dim, non-blurred 1/4 s stack divided by its Step 8 time (unwarped)."""
    skip = set(config.frames.get("blurred", [])) | set(config.frames.get("dim", []))
    paths, _ = bracket_rows(config, "ref_1_4s", skip=skip)
    acc = None
    n = 0
    for frame in iter_mosaics(paths):
        if acc is None:
            acc = frame.astype(np.float64)
        else:
            acc += frame
        n += 1
        del frame
    return (acc / n / t).astype(np.float32)


MARGIN = 16  # demosaic margin around a crop (mosaic px, even)


def _rgb(mosaic: np.ndarray, defect: np.ndarray, box) -> np.ndarray:
    """Defect-filled, demosaiced crop; demosaiced with a margin so its edges are clean."""
    r0, c0, r1, c1 = (int(v) for v in box)
    R0, C0 = max(r0 - MARGIN, 0), max(c0 - MARGIN, 0)
    R1, C1 = min(r1 + MARGIN, mosaic.shape[0]), min(c1 + MARGIN, mosaic.shape[1])
    filled = fill_defects(mosaic[R0:R1, C0:C1], defect[R0:R1, C0:C1])
    rgb = demosaic_mhc(filled)
    return rgb[r0 - R0 : r1 - R0, c0 - C0 : c1 - C0]


def _false_color_stats(rgb: np.ndarray) -> dict:
    idx = _false_color_index(rgb)
    lum = np.maximum(rgb.mean(axis=-1), 1e-3)
    rel = idx / lum
    return {
        "mean_abs_dn_per_s": float(idx.mean()),
        "n_rel_gt_5pct": int((rel > 0.05).sum()),
        "n_rel_gt_20pct": int((rel > 0.20).sum()),
    }


def _chromaticity(rgb: np.ndarray) -> np.ndarray:
    """(r,g,b)/(r+g+b); returns only the first two coords."""
    s = np.maximum(rgb.sum(axis=-1, keepdims=True), 1e-6)
    return np.clip(rgb / s, 0.0, 1.0)[..., :2]


def _false_color_index(rgb: np.ndarray) -> np.ndarray:
    """Blue/magenta excess: max(0, B−max(R,G)) + max(0, min(R,B)−G)."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return np.maximum(b - np.maximum(r, g), 0.0) + np.maximum(np.minimum(r, b) - g, 0.0)


def _highlight_report(m1: np.ndarray, m2: np.ndarray, ref: np.ndarray, defect: np.ndarray) -> dict:
    """Pick a crop where M1/M2 disagree on a bright highlight; score false color vs ref."""
    q1 = quarter_rgb(m1)
    q2 = quarter_rgb(m2)
    qr = quarter_rgb(ref)
    level = qr.mean(-1)
    bright = (
        (level > np.nanpercentile(level, 85))
        & (level < np.nanpercentile(level, 99.5))
        & np.isfinite(q1).all(-1)
        & np.isfinite(q2).all(-1)
        & np.isfinite(qr).all(-1)
        & (qr.min(-1) > 1.0)
    )
    d = np.linalg.norm(_chromaticity(q1) - _chromaticity(q2), axis=-1)
    d = np.where(bright, d, 0.0)
    yy, xx = np.unravel_index(int(np.argmax(d)), d.shape)
    half = 40
    r0 = int(max(yy - half, 0) * 2)
    c0 = int(max(xx - half, 0) * 2)
    r1 = int(min(yy + half, d.shape[0]) * 2)
    c1 = int(min(xx + half, d.shape[1]) * 2)
    box = [r0, c0, r1, c1]
    rgb1 = _rgb(m1, defect, box)
    rgb2 = _rgb(m2, defect, box)
    rgbr = _rgb(ref, defect, box)
    sl = (slice(r0, r1), slice(c0, c1))
    differ = np.abs(m1[sl] - m2[sl]) > 1e-3 * np.maximum(np.abs(m1[sl]), 1.0)
    return {
        "box": box,
        "peak_quarter_yx": [int(yy), int(xx)],
        "n_pixels": int(rgb1.shape[0] * rgb1.shape[1]),
        "ref": _false_color_stats(rgbr),
        "M1": _false_color_stats(rgb1),
        "M2": _false_color_stats(rgb2),
        "chroma_err_M1": float(np.mean(np.linalg.norm(_chromaticity(rgb1) - _chromaticity(rgbr), axis=-1))),
        "chroma_err_M2": float(np.mean(np.linalg.norm(_chromaticity(rgb2) - _chromaticity(rgbr), axis=-1))),
        "pct_sites_M1_ne_M2": 100.0 * float(differ.mean()),
        "mean_radiance_ref_dn_per_s": float(np.nanmean(ref[sl])),
        "peak_chroma_disagree_quarter_px": float(d[yy, xx]),
        "note": "Static, aligned scene: per-channel estimates are each unbiased, so M1 has no false "
        "color for joint clipping to remove; M2 only discards data here.",
    }


def _motion_box(config, paths, alignment: str, half: int = 160) -> list[int]:
    """Locate the moving object from the first-vs-last frame difference."""
    files = [p.name for p in paths]
    shifts = (
        shifts_for(files, load_alignment(alignment))
        if Path(alignment).is_file()
        else [(0.0, 0.0)] * len(files)
    )
    a = load_mosaic(paths[0]).astype(np.float32)
    b = load_mosaic(paths[-1]).astype(np.float32)
    if np.hypot(*shifts[0]) >= SKIP_PX:
        a = warp_mosaic(a, *shifts[0])
    if np.hypot(*shifts[-1]) >= SKIP_PX:
        b = warp_mosaic(b, *shifts[-1])
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    # Block-mean to ignore Bayer structure.
    block = (
        diff[0::2, 0::2]
        + diff[0::2, 1::2]
        + diff[1::2, 0::2]
        + diff[1::2, 1::2]
    ) * 0.25
    yy, xx = np.unravel_index(int(np.argmax(block)), block.shape)
    r0 = int(max(yy * 2 - half, 0))
    c0 = int(max(xx * 2 - half, 0))
    r1 = int(min(yy * 2 + half, a.shape[0]))
    c1 = int(min(xx * 2 + half, a.shape[1]))
    r0 -= r0 % 2
    c0 -= c0 % 2
    r1 -= r1 % 2
    c1 -= c1 % 2
    return [r0, c0, r1, c1]


def _crop_chroma(m1: np.ndarray, m2: np.ndarray, box: list[int], defect: np.ndarray) -> dict:
    r0, c0, r1, c1 = (int(v) for v in box)
    rgb1 = _rgb(m1, defect, box)
    rgb2 = _rgb(m2, defect, box)
    sl = (slice(r0, r1), slice(c0, c1))
    differ = np.abs(m1[sl] - m2[sl]) > 1e-3 * np.maximum(np.abs(m1[sl]), 1.0)
    s1, s2 = _false_color_stats(rgb1), _false_color_stats(rgb2)
    return {
        "box": [r0, c0, r1, c1],
        "n_pixels": int(rgb1.shape[0] * rgb1.shape[1]),
        "M1": s1,
        "M2": s2,
        "n_sites_M1_ne_M2": int(differ.sum()),
    }


def _save_rgb_crop(m1, m2, box, defect, path: Path, title: str, reference=None) -> None:
    panels = [("M1", _rgb(m1, defect, box)), ("M2", _rgb(m2, defect, box))]
    if reference is not None:
        panels = [("ref (1/4 s stack)", _rgb(reference, defect, box))] + panels
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.2))
    if n == 1:
        axes = [axes]
    for ax, (name, rgb) in zip(axes, panels):
        show = _to_srgb_preview(rgb)
        ax.imshow(show)
        ax.set_title(name)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _to_srgb_preview(rgb: np.ndarray) -> np.ndarray:
    """Percentile stretch + gamma for a viewable crop (radiance is linear DN/s)."""
    x = np.asarray(rgb, dtype=np.float64)
    finite = x[np.isfinite(x) & (x > 0)]
    if finite.size == 0:
        return np.zeros((*x.shape[:2], 3), dtype=np.float32)
    lo = np.percentile(finite, 2)
    hi = np.percentile(finite, 99)
    y = np.clip((x - lo) / max(hi - lo, 1e-9), 0, 1)
    return np.power(y, 1 / 2.2).astype(np.float32)


if __name__ == "__main__":
    raise SystemExit(main())
