"""Step 14: merge at the frozen operating point, demosaic, WB, CCM, save radiance.

Default: ``bracket_03_night_eval`` / ``bracket_B`` (M3). Also supports ``moving``
(M3j, equal 2 s times, dim frame dropped). Writes under ``outputs/<set>/<role>/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from hdr.align import SKIP_PX, load_alignment, shifts_for, warp_mosaic  # noqa: E402
from hdr.calib import fill_defects  # noqa: E402
from hdr.color import (  # noqa: E402
    apply_ccm_radiance,
    apply_white_balance,
    daylight_wb_gains,
    demosaic_hybrid,
    gamma_preview,
    hard_demosaic_mask,
    mosaic_channel_means,
    neutralize_clipped,
    render_color,
    rgb_patch_ratios,
    wb_gains_from_mosaic,
)
from hdr.config import load_set  # noqa: E402
from hdr.io import bracket_rows, iter_mosaics  # noqa: E402
from hdr.merge import (  # noqa: E402
    CLIP_FRACTION,
    DEFAULT_HI_FRACTION,
    DEFAULT_LO_DN,
    WeightedMerge,
    hat_weight_joint,
    make_hi_map,
    optimal_weights,
    smooth_phi,
)
from hdr.noise import PROJECT1_K, PROJECT1_SR2  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", default="bracket_03_night_eval")
    parser.add_argument("--role", default="bracket_B")
    parser.add_argument("--alignment", default=str(ROOT / "validation" / "alignment.json"))
    parser.add_argument("--saturation", default=str(ROOT / "validation" / "saturation.json"))
    parser.add_argument("--defects", default=str(ROOT / "validation" / "defect_mask.npz"))
    parser.add_argument("--times", default=str(ROOT / "validation" / "shutter_times.json"))
    parser.add_argument("--operating-point", default=str(ROOT / "validation" / "operating_point.json"))
    parser.add_argument("--out-root", default=str(ROOT / "outputs"))
    parser.add_argument("--wb-check", default=str(ROOT / "validation" / "wb_check"))
    parser.add_argument(
        "--recompute-wb", action="store_true",
        help="measure the set's white-balance gains on this role and overwrite outputs/<set>/wb_gains.json",
    )
    args = parser.parse_args()

    config = load_set(args.set, root=ROOT)
    method = _method_for_role(config, args.role)
    op = json.loads(Path(args.operating_point).read_text(encoding="utf-8"))
    lo, hi_fraction = _lo_hi(op, method)
    levels = json.loads(Path(args.saturation).read_text(encoding="utf-8"))["levels"]
    defect = np.load(args.defects)["defect_mask"].astype(bool)

    print(f"merge {args.set}/{args.role} as {method} (lo={lo}, hi={hi_fraction})...", flush=True)
    merge = _merge_role(
        config,
        args.role,
        method=method,
        lo=lo,
        hi_fraction=hi_fraction,
        levels=levels,
        defect=defect,
        times_path=args.times,
        alignment_path=args.alignment,
    )
    print(
        f"  filled={int(merge.filled.sum())} clipped={int(merge.clipped.sum()) if merge.clipped is not None else 0} "
        f"median={float(np.nanmedian(merge.radiance[~defect])):.4g} DN/s",
        flush=True,
    )

    set_gains = _set_wb_gains(Path(args.out_root) / args.set, config, args.role, merge.radiance, defect,
                              recompute=args.recompute_wb)
    print(f"color (WB gains from {set_gains['role']})...", flush=True)
    color = render_color(
        merge.radiance,
        defect=defect,
        filled=merge.filled,
        clipped=merge.clipped,
        wb_patch=config.wb_patch,
        wb_gains=tuple(set_gains["gains"]),
    )
    color.meta["wb_gains_from_role"] = set_gains["role"]
    # Explicit WB check before CCM (construction step 5).
    wb_check = _wb_validation(merge.radiance, defect, config.wb_patch, color.wb_gains)
    color.meta["wb_check"] = wb_check
    print(
        f"  WB gains R={color.wb_gains[0]:.3f} B={color.wb_gains[2]:.3f}; "
        f"hard={color.meta['n_hard_demosaic']} neg={color.n_negative_before_clamp}; "
        f"after WB R/G={wb_check.get('R_over_G', float('nan')):.4f} "
        f"B/G={wb_check.get('B_over_G', float('nan')):.4f}",
        flush=True,
    )

    out = Path(args.out_root) / args.set / args.role
    out.mkdir(parents=True, exist_ok=True)
    _save(out, merge, color, defect, method, lo, hi_fraction, args.set, args.role)
    _previews(out, Path(args.wb_check) / args.set / args.role, color, config.wb_patch)
    print(f"wrote {out}")
    return 0


def _set_wb_gains(set_dir: Path, config, role: str, mosaic, defect, *, recompute: bool = False) -> dict:
    """One set of white-balance gains per set, so every role renders the same colours.

    Measured on the wb_patch of the first role rendered (or ``--recompute-wb``) and cached
    in ``outputs/<set>/wb_gains.json``; the daylight preset needs no measurement.
    """
    path = set_dir / "wb_gains.json"
    if config.wb_patch == "daylight":
        return {"role": "daylight preset", "gains": list(daylight_wb_gains())}
    if path.is_file() and not recompute:
        cached = json.loads(path.read_text(encoding="utf-8"))
        if cached.get("wb_patch") == list(config.wb_patch):
            return cached
    gains = wb_gains_from_mosaic(mosaic, config.wb_patch, defect)
    out = {"role": role, "wb_patch": list(config.wb_patch), "gains": [float(g) for g in gains]}
    set_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def _method_for_role(config, role: str) -> str:
    if config.merge and role in config.merge:
        return config.merge[role]
    if role == "moving":
        return "M3j"
    return "M3"


def _lo_hi(op: dict, method: str) -> tuple[float, float]:
    methods = op.get("methods") or {}
    entry = methods.get(method) or methods.get("M3") or op
    return float(entry.get("lo_dn", op.get("lo_dn", DEFAULT_LO_DN))), float(
        entry.get("hi_fraction", op.get("hi_fraction", DEFAULT_HI_FRACTION))
    )


def _merge_role(
    config,
    role: str,
    *,
    method: str,
    lo: float,
    hi_fraction: float,
    levels: dict,
    defect: np.ndarray,
    times_path: str,
    alignment_path: str,
):
    skip = set(config.frames.get("blurred", []))
    if role == "moving":
        # Construction: drop the dim moving frame; use nominal 2 s times.
        skip |= set(config.frames.get("dim", []))
    paths, rows = bracket_rows(config, role, skip=skip)
    files = [r["file"] for r in rows]
    nominal = np.array([float(r["nominal_t"]) for r in rows], dtype=np.float64)
    times_doc = json.loads(Path(times_path).read_text(encoding="utf-8")) if Path(times_path).is_file() else {}
    merge_times = (times_doc.get("merge_times_s") or {}).get(role)
    if role == "moving" or merge_times is None:
        times = nominal.copy()
    else:
        times = np.asarray(merge_times, dtype=np.float64)
        if len(times) != len(files):
            # Times list may still include blurred frames; align by filename order after skip.
            raise SystemExit(f"{role}: times {len(times)} != files {len(files)} after skip")
    alignment = load_alignment(alignment_path) if Path(alignment_path).is_file() else None
    shifts = shifts_for(files, alignment) if alignment else [(0.0, 0.0)] * len(files)
    hi = make_hi_map(defect.shape, levels, hi_fraction)
    clip = make_hi_map(defect.shape, levels, CLIP_FRACTION)
    common = {"lo": lo, "defect": defect, "clip_level": clip}
    joint = "block" if method == "M3j" else "none"

    # Pass 1: M2 for Φ̃
    m2 = WeightedMerge(
        times, lambda x, i: hat_weight_joint(x, lo, hi, defect), method="M2", **common
    )
    for i, frame in enumerate(_warped(paths, shifts)):
        m2.add(frame, i)
        print(f"  pass1 {files[i]}", flush=True)
        del frame
    m2_res = m2.finish()
    phi = smooth_phi(m2_res.radiance, defect=defect)
    del m2_res

    # Pass 2: M3 / M3j
    cache: dict[str, np.ndarray] = {}
    acc = WeightedMerge(times, lambda x, i: cache["w"], method=method, **common)
    for i, frame in enumerate(_warped(paths, shifts)):
        cache["w"] = optimal_weights(
            frame,
            float(times[i]),
            phi,
            PROJECT1_K,
            PROJECT1_SR2,
            lo,
            hi,
            clip_level=clip,
            defect=defect,
            joint=joint,
        )
        acc.add(frame, i)
        print(f"  pass2 {files[i]}", flush=True)
        del frame
        cache.clear()
    result = acc.finish()
    wsum = result.weight_sum.astype(np.float64)
    var = np.full(wsum.shape, np.nan, dtype=np.float32)
    good = wsum > 0
    var[good] = (1.0 / wsum[good]).astype(np.float32)
    result.variance = var
    result.method = method
    result.meta = {
        **(result.meta or {}),
        "lo_dn": lo,
        "hi_fraction": hi_fraction,
        "files": files,
        "times_s": [float(t) for t in times],
        "joint": joint,
    }
    return result


def _warped(paths, shifts):
    for i, frame in enumerate(iter_mosaics(paths)):
        dx, dy = shifts[i]
        if np.hypot(dx, dy) >= SKIP_PX:
            frame = warp_mosaic(frame, dx, dy)
        yield frame


def _wb_validation(mosaic, defect, wb_patch, gains):
    if wb_patch == "daylight":
        return {"note": "daylight preset; no in-frame patch check"}
    # Demosaic a filled crop only for the check would be heavy; check mosaic gains invert ratios,
    # then a small hybrid demosaic of the patch after fill.
    pre = mosaic_channel_means(mosaic, wb_patch, defect)
    y0, x0, y1, x1 = wb_patch
    # Margin for demosaic.
    m = 8
    h, w = mosaic.shape
    r0, c0 = max(0, y0 - m), max(0, x0 - m)
    r1, c1 = min(h, y1 + m), min(w, x1 + m)
    crop = fill_defects(mosaic[r0:r1, c0:c1], defect[r0:r1, c0:c1])
    hard = hard_demosaic_mask(crop)
    rgb, _ = demosaic_hybrid(crop, hard)
    rgb = apply_white_balance(rgb, gains)
    iy0, ix0 = y0 - r0, x0 - c0
    iy1, ix1 = y1 - r0, x1 - c0
    after = rgb_patch_ratios(rgb, [iy0, ix0, iy1, ix1])
    # Quarters: colour uniformity.
    mid_y, mid_x = (iy0 + iy1) // 2, (ix0 + ix1) // 2
    quarters = []
    for box in (
        [iy0, ix0, mid_y, mid_x],
        [iy0, mid_x, mid_y, ix1],
        [mid_y, ix0, iy1, mid_x],
        [mid_y, mid_x, iy1, ix1],
    ):
        quarters.append(rgb_patch_ratios(rgb, box))
    rg = [q["R_over_G"] for q in quarters]
    bg = [q["B_over_G"] for q in quarters]
    return {
        "pre_mosaic": pre,
        "R_over_G": after["R_over_G"],
        "B_over_G": after["B_over_G"],
        "quarter_R_over_G_spread": float(np.max(rg) - np.min(rg)),
        "quarter_B_over_G_spread": float(np.max(bg) - np.min(bg)),
    }


def _save(out, merge, color, defect, method, lo, hi_fraction, set_name, role):
    np.save(out / "radiance.npy", color.rgb)
    # OpenCV Radiance HDR is BGR.
    bgr = np.ascontiguousarray(color.rgb[..., ::-1])
    if not cv2.imwrite(str(out / "radiance.hdr"), bgr):
        raise SystemExit("cv2.imwrite failed for radiance.hdr")
    np.savez_compressed(
        out / "mosaic_maps.npz",
        variance=merge.variance if merge.variance is not None else np.array([]),
        filled=merge.filled,
        clipped=merge.clipped if merge.clipped is not None else np.zeros_like(merge.filled),
        hard_demosaic=color.hard_mask,
        clipped_neutralized=color.clipped_mask,
        defect=defect,
        radiance_mosaic=merge.radiance,
    )
    summary = {
        "set": set_name,
        "role": role,
        "method": method,
        "lo_dn": lo,
        "hi_fraction": hi_fraction,
        "shading": False,
        "wb_gains": {"R": color.wb_gains[0], "G": color.wb_gains[1], "B": color.wb_gains[2]},
        "n_negative_before_clamp": color.n_negative_before_clamp,
        "merge_meta": merge.meta,
        "color": color.meta,
    }
    (out / "color.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def _previews(out: Path, wb_dir: Path, color, wb_patch):
    wb_dir.mkdir(parents=True, exist_ok=True)
    finite = color.rgb[np.isfinite(color.rgb) & (color.rgb > 0)]
    white = float(np.percentile(finite, 99)) if finite.size else 1.0
    for exp, name in ((1.0, "x1"), (1 / 64, "x1_64"), (64.0, "x64")):
        preview = gamma_preview(color.rgb, exposure=exp, white=white)
        path = out / f"preview_{name}.png"
        plt.imsave(path, preview)
        plt.imsave(wb_dir / f"preview_{name}.png", preview)
    # WB patch crop after full pipeline.
    if wb_patch != "daylight":
        y0, x0, y1, x1 = wb_patch
        crop = gamma_preview(color.rgb[y0:y1, x0:x1], exposure=1.0)
        plt.imsave(wb_dir / "wb_patch.png", crop)
        plt.imsave(out / "wb_patch.png", crop)


if __name__ == "__main__":
    raise SystemExit(main())
