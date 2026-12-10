"""Step 13: tune lo/hi on bracket A, freeze, score bracket B, SNR curve, DR.

1. Warped reference stacks (dip and blurred frames dropped, Step 8 times; cached).
2. Light level and scene changes between captures, from the 1 s frames: each
   bracket's 1 s anchor frame and the sharp bookends against bracket A's 1 s frame.
   Blocks whose brightness changed by more than 2 % (relative to the frame's global
   ratio) are excluded; each bracket's global light-level gain relative to bracket A
   (whose time scale the references share) is divided out before scoring and reported.
3. Patches chosen per colour plane on low relative gradient, spread over all four
   stacks (the 30 s stack down to 2 % of S for the shadows), windows not touching.
4. Cross-check of adjacent stacks (time-scale offsets).
5. Bracket crops (cached), grid search of lo/hi on bracket A, freeze, score A and B:
   e(p), split into level bias and scatter; predicted noise per patch.
6. SNR curve (measured vs predicted, with and without the warp factor), predicted
   dynamic range (no warp factor), unwarped M3 check on the lowest-texture windows.

Writes ``validation/eval.json``, ``validation/eval_snr.png``,
``validation/operating_point.json`` (when tuning) and updates existing keys of
``results3.json`` in place.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from hdr.align import SKIP_PX, load_alignment, shifts_for, warp_mosaic  # noqa: E402
from hdr.calib import CHANNELS  # noqa: E402
from hdr.config import load_set  # noqa: E402
from hdr.evaluate import (  # noqa: E402
    REF_ROLES,
    build_all_references,
    change_mask,
    choose_patches,
    cross_check_references,
    dynamic_range_stops,
    error_parts,
    predicted_merge_variance,
    predicted_snr_curve,
    snr_curve,
    warp_noise_factor,
)
from hdr.exposure import frame_ratio  # noqa: E402
from hdr.io import bracket_rows, frame_paths, iter_mosaics, load_mosaic  # noqa: E402
from hdr.merge import (  # noqa: E402
    CLIP_FRACTION,
    make_hi_map,
    merge_equal,
    merge_hat,
    merge_hat_joint,
    merge_optimal,
    optimal_weights,
    oracle_patch,
    single_frame,
    smooth_phi,
)
from hdr.noise import PROJECT1_K, PROJECT1_SR2  # noqa: E402

LO_GRID = [2.0, 5.0, 10.0, 20.0, 50.0]
HI_GRID = [0.70, 0.80, 0.85, 0.90, 0.95]
TUNE_METHODS = ("B3", "M1", "M2", "M3", "M3j", "M3e")
SCORE_METHODS = ("B1", "B2", "B3", "M1", "M2", "M3", "M3j", "M3e")
MARGIN = 2  # mosaic px around each window for M3's 3×3 per-plane smoothing
CHANGE_TOL = 0.05  # block brightness change (beyond the global ratio) that counts as a scene change
K, SR2 = PROJECT1_K, PROJECT1_SR2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", default="bracket_03_night_eval")
    parser.add_argument("--tune", action="store_true", help="grid-search lo/hi on bracket A")
    parser.add_argument("--prepare-only", action="store_true", help="build caches (refs, masks, crops) and stop")
    parser.add_argument("--alignment", default=str(ROOT / "validation" / "alignment.json"))
    parser.add_argument("--saturation", default=str(ROOT / "validation" / "saturation.json"))
    parser.add_argument("--defects", default=str(ROOT / "validation" / "defect_mask.npz"))
    parser.add_argument("--times", default=str(ROOT / "validation" / "shutter_times.json"))
    parser.add_argument("--out", default=str(ROOT / "validation"))
    parser.add_argument("--results", default=str(ROOT / "results3.json"))
    args = parser.parse_args()

    out = Path(args.out)
    cache = out / "eval_cache"
    cache.mkdir(parents=True, exist_ok=True)
    config = load_set(args.set, root=ROOT)
    levels = json.loads(Path(args.saturation).read_text(encoding="utf-8"))["levels"]
    defect = np.load(args.defects)["defect_mask"].astype(bool)
    times_doc = json.loads(Path(args.times).read_text(encoding="utf-8"))
    alignment = load_alignment(args.alignment) if Path(args.alignment).is_file() else None
    shape = defect.shape

    print("1. References...", flush=True)
    refs = build_all_references(
        config, shutter_path=args.times, saturation=levels, defect=defect,
        alignment_path=args.alignment, cache_dir=cache, warp=True,
    )
    ref_info = {
        role: {
            "t_ref": refs[role].t_ref,
            "n_frames": refs[role].n_frames,
            "dropped_dip": refs[role].dropped_dip,
            "median_relative_residual": refs[role].median_relative_residual,
            "f_median": float(np.median(refs[role].f_factors)),
        }
        for role in REF_ROLES
        if role in refs
    }
    for role, info in ref_info.items():
        print(f"   {role}: n={info['n_frames']}, residual {100 * info['median_relative_residual']:.2f}%")

    print("2. Light level and scene changes between captures...", flush=True)
    anchors = _anchors_and_changes(config, times_doc, alignment, levels, defect, cache)
    change = anchors.pop("mask")
    gains = anchors["gains"]
    ch = anchors["change"]
    print(
        "   light-pattern drift vs A's 1 s frame (median / p90 of |block deviation|): "
        + ", ".join(f"{n} {100 * a:.1f}/{100 * b:.1f}%" for n, a, b in zip(ch["frames"], ch["deviation_p50"], ch["deviation_p90"]))
    )
    print(
        f"   changed blocks (>{100 * CHANGE_TOL:g}%, dilated): {100 * anchors['change']['flagged_fraction']:.2f}% of the frame; "
        f"light level vs bracket A's 1 s frame: " + ", ".join(f"{k} {v:.4f}" for k, v in gains.items())
    )

    short = refs["ref_1_60s"]
    bulb = (short.radiance.astype(np.float64) * short.t_ref) >= 0.95 * make_hi_map(shape, levels, 1.0)
    excluded = bulb | change

    print("3. Patches...", flush=True)
    patches = choose_patches(refs, levels, defect, exclude=excluded)
    windows = sorted({p.box for p in patches})
    by_role = {r: sum(1 for p in patches if p.role == r) for r in REF_ROLES}
    print(f"   {len(patches)} plane-patches in {len(windows)} windows; per stack {by_role}")

    print("4. Cross-check of adjacent stacks...", flush=True)
    cross = cross_check_references(refs, levels, defect, exclude=excluded)
    for pair in cross["pairs"]:
        if "offset_pct" in pair:
            print(
                f"   {pair['a']}/{pair['b']}: median {pair['median_ratio']:.4f} "
                f"(p16–p84 {pair['p16']:.4f}–{pair['p84']:.4f}, n={pair['n_windows']})"
            )
        else:
            print(f"   {pair['a']}/{pair['b']}: {pair['note']}")

    # Keep only the reference crops we need, then free the full references.
    ref_crops = {
        win: {role: (refs[role].radiance[_sl(win)].astype(np.float64),
                     refs[role].variance[_sl(win)].astype(np.float64)) for role in refs}
        for win in windows
    }
    excl_crops = {win: excluded[_sl(win)] | defect[_sl(win)] for win in windows}
    del refs, short

    print("5. Bracket crops...", flush=True)
    crops = {
        role: _load_crops(config, role, times_doc, alignment, windows, shape, cache)
        for role in ("bracket_A", "bracket_B")
    }
    if args.prepare_only:
        print("   caches ready")
        return 0

    op_path = out / "operating_point.json"
    op = json.loads(op_path.read_text(encoding="utf-8")) if op_path.is_file() else {}
    if args.tune or op.get("provisional", True):
        print("6. Tune on bracket A...", flush=True)
        tune = _tune(crops["bracket_A"], ref_crops, excl_crops, patches, levels, defect, gains["bracket_A"])
        op = {
            "provisional": False,
            "set": args.set,
            "tune_role": "bracket_A",
            "lo_grid": LO_GRID,
            "hi_grid": HI_GRID,
            "selection_rule": (
                "near-best = mean e(p) within one standard error of the best; among those, the "
                "point closest to their centre in (log lo, hi). The surface is flat, so the "
                "rule matters more than the minimum."
            ),
            "methods": tune["chosen"],
            "sensitivity": tune["sensitivity"],
            "lo_dn": tune["chosen"]["M3"]["lo_dn"],
            "hi_fraction": tune["chosen"]["M3"]["hi_fraction"],
            "note": "Frozen on bracket A (Step 13). Per-method lo/hi; default keys are M3's.",
        }
        op_path.write_text(json.dumps(op, indent=2), encoding="utf-8")
        for name, ch in tune["chosen"].items():
            print(f"   {name}: lo={ch['lo_dn']:g} hi={ch['hi_fraction']:g} "
                  f"(e={100 * ch['mean_e']:.3f}%, {ch['n_near_best']} near-best points)")
    else:
        print(f"6. Using frozen {op_path}")

    print("7. Score brackets A and B...", flush=True)
    scores = {}
    for role in ("bracket_A", "bracket_B"):
        scores[role] = _score(crops[role], ref_crops, excl_crops, patches, levels, defect, op["methods"],
                              gains[role], with_prediction=True)
        print(f"   {role} (light-level gain {gains[role]:.4f} divided out):")
        for name in SCORE_METHODS:
            s = scores[role]["methods"][name]
            print(
                f"     {name:4s} e {100 * s['mean']:.2f} ± {100 * s['std']:.2f}%  "
                f"(bias {100 * s['bias_mean']:+.2f}%, range {100 * s['bias_min']:+.2f}..{100 * s['bias_max']:+.2f}%; "
                f"scatter {100 * s['scatter_mean']:.2f}%; without the gain e {100 * s['mean_raw']:.2f}%)"
            )
        p = scores[role]["predicted_noise_pct"]
        print(f"     predicted noise (median over patches): M3 {p['M3']:.2f}%, B1 {p['B1']:.2f}%")

    print("8. SNR curve and dynamic range...", flush=True)
    snr = _snr_and_dr(scores["bracket_B"], crops["bracket_B"], op["methods"], levels, ref_crops, patches)
    print(
        "   predicted DR (SNR=1 / 10): B1 {b1:.1f} / {b10:.1f} stops, M3 {m1:.1f} / {m10:.1f} stops".format(
            b1=snr["dynamic_range"]["B1_predicted"]["snr_1"], b10=snr["dynamic_range"]["B1_predicted"]["snr_10"],
            m1=snr["dynamic_range"]["M3_predicted"]["snr_1"], m10=snr["dynamic_range"]["M3_predicted"]["snr_10"],
        )
    )

    print("9. Unwarped M3 check...", flush=True)
    unwarped = _unwarped_check(config, times_doc, ref_crops, excl_crops, patches, levels, defect,
                               op["methods"]["M3"], gains["bracket_B"])
    for row in unwarped["windows"]:
        print(f"   {row['box']} {row['role']}: scatter {100 * row['scatter']:.2f}% vs predicted {100 * row['predicted']:.2f}% "
              f"(bias {100 * row['bias']:+.2f}%)")

    summary = {
        "set": args.set,
        "provisional": False,
        "references": ref_info,
        "light_level": anchors,
        "patches": [
            {"box": list(p.box), "role": p.role, "channel": p.channel, "mean_r": p.mean_r, "texture": p.texture}
            for p in patches
        ],
        "patch_texture_definition": "mean |∇R|/R per plane pixel over the window (misregistration of δ plane px gives ≈ δ·texture)",
        "cross_check": cross,
        "time_scale_floor_pct": cross["time_scale_floor_pct"],
        "operating_point": op["methods"],
        "tune_sensitivity": op.get("sensitivity", {}),
        "bracket_A": _public(scores["bracket_A"]),
        "bracket_B": _public(scores["bracket_B"]),
        "snr_curve": snr["curves"],
        "snr_predicted": snr["predicted"],
        "dynamic_range": snr["dynamic_range"],
        "unwarped_m3_check": unwarped,
        "notes": [
            "Each bracket is divided by its light-level gain (its 1 s frame against bracket A's) before "
            "scoring: the references share bracket A's time scale, and the light drifted between captures.",
            "e(p)² ≈ bias² + scatter²; scatter holds merge noise plus misregistration.",
            "Bilinear warping lowers per-pixel variance by f_i (smoothing, spatially correlated); predicted "
            "noise for the warped merges includes it, dynamic range does not.",
        ],
    }
    (out / "eval.json").write_text(json.dumps(summary, indent=2, default=_json_default), encoding="utf-8")
    _plot_snr(snr, out / "eval_snr.png", scores["bracket_B"])
    missing = _update_results(Path(args.results), summary, op)
    if missing:
        print(f"   results3.json: keys not present, not added: {missing}")
    print(f"wrote {out / 'eval.json'}, {out / 'eval_snr.png'}")
    return 0


# ---- light level and scene changes ----------------------------------------


def _anchor_index(times: np.ndarray) -> int:
    return int(np.argmin(np.abs(np.log(np.asarray(times, dtype=np.float64)))))


def _warped(path: Path, alignment) -> np.ndarray:
    frame = load_mosaic(path)
    if alignment:
        dx, dy = shifts_for([path.name], alignment)[0]
        if np.hypot(dx, dy) >= SKIP_PX:
            frame = warp_mosaic(frame, dx, dy)
    return frame


def _anchors_and_changes(config, times_doc, alignment, levels, defect, cache: Path) -> dict:
    path = cache / "light_and_change.npz"
    if path.is_file():
        z = np.load(path, allow_pickle=False)
        info = json.loads(str(z["info"]))
        if info.get("change", {}).get("tol") == CHANGE_TOL:  # rebuilt when the threshold changes
            info["mask"] = np.unpackbits(z["mask"])[: int(np.prod(defect.shape))].reshape(defect.shape).astype(bool)
            return info
    blurred = set(config.frames.get("blurred", []))
    anchor_paths = {}
    for role in ("bracket_A", "bracket_B"):
        paths, _rows = bracket_rows(config, role, skip=blurred)
        anchor_paths[role] = paths[_anchor_index(times_doc["merge_times_s"][role])]
    bookends = [p for p in frame_paths(config, "bookend") if p.name not in blurred]
    base = _warped(anchor_paths["bracket_A"], alignment)
    others = {"bracket_B": _warped(anchor_paths["bracket_B"], alignment)}
    for p in bookends:
        others[p.name] = _warped(p, alignment)
    mask, change = change_mask(list(others.values()), base, defect, tol=CHANGE_TOL)
    keep_out = defect | mask
    gains = {"bracket_A": 1.0}
    bookend_levels = {}
    for name, frame in others.items():
        g = float(frame_ratio(base, frame, levels, keep_out)["ratio"])
        if name == "bracket_B":
            gains["bracket_B"] = g
        else:
            bookend_levels[name] = g
    change["frames"] = list(others)
    info = {
        "anchor_files": {k: v.name for k, v in anchor_paths.items()},
        "gains": gains,
        "bookend_levels_vs_A_1s": bookend_levels,
        "change": change,
        "note": "Gain = Σ frame / Σ bracket A's 1 s frame on unclipped, unchanged sites. The references "
        "share bracket A's time scale, so each bracket's merge is divided by its gain before scoring.",
    }
    np.savez_compressed(path, mask=np.packbits(mask.ravel()), info=json.dumps(info))
    info["mask"] = mask
    return info


# ---- crops and per-window merges ------------------------------------------


def _sl(win):
    r0, c0, r1, c1 = win
    return np.s_[r0:r1, c0:c1]


def _bracket_meta(config, role, times_doc, alignment):
    blurred = set(config.frames.get("blurred", []))
    paths, rows = bracket_rows(config, role, skip=blurred)
    files = [r["file"] for r in rows]
    times = np.asarray(times_doc["merge_times_s"][role], dtype=np.float64)
    if len(times) != len(files):
        raise SystemExit(f"{role}: times {len(times)} != files {len(files)}")
    shifts = shifts_for(files, alignment) if alignment else [(0.0, 0.0)] * len(files)
    return {
        "role": role,
        "paths": paths,
        "files": files,
        "times": times,
        "nominal": np.array([float(r["nominal_t"]) for r in rows], dtype=np.float64),
        "shifts": shifts,
        "f": np.array([warp_noise_factor(dx, dy) for dx, dy in shifts], dtype=np.float64),
        "anchor": _anchor_index(times),
    }


def _padded(win, shape):
    r0, c0, r1, c1 = win
    h, w = shape
    pr0, pc0 = max(0, r0 - MARGIN), max(0, c0 - MARGIN)
    pr1, pc1 = min(h, r1 + MARGIN), min(w, c1 + MARGIN)
    return (pr0, pc0, pr1, pc1), (r0 - pr0, c0 - pc0, r1 - pr0, c1 - pc0)


def _load_crops(config, role, times_doc, alignment, windows, shape, cache: Path, warp: bool = True) -> dict:
    meta = _bracket_meta(config, role, times_doc, alignment)
    tag = "warped" if warp else "unwarped"
    path = cache / f"crops_{role}_{tag}.npz"
    key = np.array(windows, dtype=np.int64)
    if path.is_file():
        z = np.load(path)
        if np.array_equal(z["windows"], key) and list(z["files"]) == meta["files"]:
            meta["stacks"] = [z[f"w{k}"] for k in range(len(windows))]
            meta["windows"] = windows
            meta["pads"] = [_padded(w, shape) for w in windows]
            return meta
    pads = [_padded(w, shape) for w in windows]
    stacks = [[] for _ in windows]
    for i, frame in enumerate(iter_mosaics(meta["paths"])):
        dx, dy = meta["shifts"][i]
        if warp and np.hypot(dx, dy) >= SKIP_PX:
            frame = warp_mosaic(frame, dx, dy)
        for k, ((pr0, pc0, pr1, pc1), _inner) in enumerate(pads):
            stacks[k].append(frame[pr0:pr1, pc0:pc1].copy())
        print(f"   {role} {meta['files'][i]}", flush=True)
        del frame
    meta["stacks"] = [np.stack(s, axis=0) for s in stacks]
    meta["windows"] = windows
    meta["pads"] = pads
    np.savez_compressed(path, windows=key, files=np.array(meta["files"]),
                        **{f"w{k}": s for k, s in enumerate(meta["stacks"])})
    return meta


def _merge_window(stack, meta, pad, d_pad, lo, hi_frac, levels, method, want_weights=False):
    """One method on one padded window; returns inner-box arrays (and weights if asked)."""
    _outer, (ir0, ic0, ir1, ic1) = pad
    hi = make_hi_map(stack.shape[1:], levels, hi_frac)
    clip = make_hi_map(stack.shape[1:], levels, CLIP_FRACTION)
    t = meta["times"]
    w = None
    phi = None
    if method == "B1":
        a = meta["anchor"]
        res = single_frame(stack[a], float(t[a]), a, defect=d_pad, clip_level=clip, hi=hi)
        if want_weights:
            w = np.zeros(stack.shape, dtype=np.float32)
            w[a] = 1.0
            phi = res.radiance
    elif method == "B3":
        res = merge_equal(stack, t, lo, hi, defect=d_pad, clip_level=clip)
    elif method == "M1":
        res = merge_hat(stack, t, lo, hi, defect=d_pad, clip_level=clip)
    elif method == "M2":
        res = merge_hat_joint(stack, t, lo, hi, defect=d_pad, clip_level=clip)
    elif method in ("M3", "M3j", "M3e"):
        tt = meta["nominal"] if method == "M3e" else t
        joint = "block" if method == "M3j" else "none"
        m2 = merge_hat_joint(stack, tt, lo, hi, defect=d_pad, clip_level=clip)
        phi = smooth_phi(m2.radiance, defect=d_pad)
        res = merge_optimal(stack, tt, phi, K, SR2, lo, hi, defect=d_pad, clip_level=clip,
                            smooth=False, joint=joint)
        if want_weights:
            w = np.stack([
                optimal_weights(stack[i], float(tt[i]), phi, K, SR2, lo, hi, clip_level=clip,
                                defect=d_pad, joint=joint)
                for i in range(len(tt))
            ])
            w[:, d_pad] = 0.0
    else:
        raise ValueError(method)
    inner = np.s_[ir0:ir1, ic0:ic1]
    out = {
        "radiance": res.radiance[inner].astype(np.float64),
        "filled": res.filled[inner],
        "clipped": res.clipped[inner] if res.clipped is not None else np.zeros(res.filled[inner].shape, bool),
    }
    if want_weights and w is not None:
        out["weights"] = w[(slice(None),) + inner]
        out["phi"] = np.asarray(phi)[inner]
    return out


def _plane(arr, channel):
    row, col = CHANNELS[channel]
    return arr[row::2, col::2]


def _score(meta, ref_crops, excl_crops, patches, levels, defect, methods_op, gain, *, with_prediction=False,
           methods=SCORE_METHODS):
    """Merge every window with each method, then score each plane-patch against its stack."""
    results = {name: {} for name in methods}
    for k, win in enumerate(meta["windows"]):
        pad = meta["pads"][k]
        (pr0, pc0, pr1, pc1), (ir0, ic0, ir1, ic1) = pad
        d_pad = defect[pr0:pr1, pc0:pc1]
        stack = meta["stacks"][k]
        for name in methods:
            if name == "B2":
                continue
            op = methods_op.get(name) or methods_op["M3"]
            want = with_prediction and name in ("B1", "M3")
            results[name][win] = _merge_window(stack, meta, pad, d_pad, float(op["lo_dn"]),
                                               float(op["hi_fraction"]), levels, name, want_weights=want)
        if "B2" in methods:
            roles = [p.role for p in patches if p.box == win]
            role = max(set(roles), key=roles.count)
            op = methods_op.get("B2") or methods_op["M3"]
            inner = np.s_[ir0:ir1, ic0:ic1]
            hi = make_hi_map(stack.shape[1:], levels, float(op["hi_fraction"]))[inner]
            pick = oracle_patch(stack[(slice(None),) + inner], meta["times"], ref_crops[win][role][0],
                                lo=float(op["lo_dn"]), hi=hi, defect=d_pad[inner])
            rad = pick["radiance"] if pick else np.full(hi.shape, np.nan)
            results["B2"][win] = {"radiance": rad, "filled": np.zeros(hi.shape, bool), "clipped": np.zeros(hi.shape, bool)}

    # Common exclusion per window: changed/bulb/defect, and anything filled or clipped by a
    # merge (B1's own clipped sites are scored separately).
    common = {}
    for win in meta["windows"]:
        ex = excl_crops[win].copy()
        for name in methods:
            if name == "B1":
                continue
            ex |= results[name][win]["filled"] | results[name][win]["clipped"]
        common[win] = ex

    out = {"methods": {}, "gain": gain}
    per_patch = []
    per_patch_all: dict[str, list] = {}
    pred = {"M3": [], "B1": []}
    for name in methods:
        rows = []
        for p in patches:
            win = p.box
            r, v = ref_crops[win][p.role]
            m = results[name][win]["radiance"] / gain
            mask = ~common[win]
            parts = error_parts(_plane(m, p.channel), _plane(r, p.channel), _plane(v, p.channel), _plane(mask, p.channel))
            raw = error_parts(_plane(m * gain, p.channel), _plane(r, p.channel), _plane(v, p.channel), _plane(mask, p.channel))
            parts["e_raw"] = raw["e"]
            rows.append(parts)
            per_patch_all.setdefault(name, []).append(
                {"box": list(win), "channel": p.channel, **{k: float(parts[k]) for k in ("e", "bias", "scatter")}}
            )
            if with_prediction and name in pred and "weights" in results[name][win]:
                res = results[name][win]
                var = predicted_merge_variance(res["weights"], meta["nominal"] if name == "M3e" else meta["times"],
                                               np.maximum(res["phi"], 1e-6), f=meta["f"])
                rel = np.sqrt(var) / np.maximum(res["phi"], 1e-6)
                rel = _plane(rel, p.channel)[_plane(mask, p.channel)]
                pred[name].append(float(np.nanmedian(rel)) if rel.size else float("nan"))
            if name == "M3":
                per_patch.append({"box": list(win), "role": p.role, "channel": p.channel, "mean_r": p.mean_r,
                                  "texture": p.texture, **{k: parts[k] for k in ("e", "bias", "scatter", "e_raw")}})
        e = np.array([x["e"] for x in rows])
        ok = np.isfinite(e)
        bias = np.array([x["bias"] for x in rows])[ok]
        out["methods"][name] = {
            "mean": float(np.mean(e[ok])),
            "std": float(np.std(e[ok], ddof=1)) if ok.sum() > 1 else 0.0,
            "n": int(ok.sum()),
            "bias_mean": float(np.mean(bias)),
            "bias_min": float(np.min(bias)),
            "bias_max": float(np.max(bias)),
            "scatter_mean": float(np.mean([x["scatter"] for x in np.array(rows)[ok]])),
            "mean_raw": float(np.nanmean([x["e_raw"] for x in rows])),
        }
    if "B1" in methods:
        # B1 including its own clipped sites (inside the patches).
        n_clip = 0
        for p in patches:
            n_clip += int(_plane(results["B1"][p.box]["clipped"] & ~excl_crops[p.box], p.channel).sum())
        out["B1_clipped_sites_in_patches"] = n_clip
    if with_prediction:
        out["predicted_noise_pct"] = {k: 100.0 * float(np.nanmedian(v)) if v else float("nan") for k, v in pred.items()}
        out["per_patch_M3"] = per_patch
    # Same patch order for every method (patches iterated in fixed order).
    boxes0 = [r["box"] for r in next(iter(per_patch_all.values()), [])]
    for name, rows in per_patch_all.items():
        assert [r["box"] for r in rows] == boxes0, f"patch order mismatch for {name}"
    out["per_patch"] = per_patch_all
    out["_results"] = results
    out["_common"] = common
    return out


def _public(score: dict) -> dict:
    return {k: v for k, v in score.items() if not k.startswith("_")}


# ---- tuning -----------------------------------------------------------------


def _tune(meta, ref_crops, excl_crops, patches, levels, defect, gain) -> dict:
    sensitivity = {m: [] for m in TUNE_METHODS}
    for lo in LO_GRID:
        for hi in HI_GRID:
            op = {m: {"lo_dn": lo, "hi_fraction": hi} for m in TUNE_METHODS}
            sc = _score(meta, ref_crops, excl_crops, patches, levels, defect, op, gain, methods=TUNE_METHODS)
            for m in TUNE_METHODS:
                s = sc["methods"][m]
                sensitivity[m].append({"lo_dn": lo, "hi_fraction": hi, "mean_e": s["mean"], "std_e": s["std"], "n": s["n"]})
            print(f"   lo={lo:g} hi={hi:g}: M1 {100 * sc['methods']['M1']['mean']:.3f}%, "
                  f"M3 {100 * sc['methods']['M3']['mean']:.3f}%", flush=True)
    chosen = {}
    for m in TUNE_METHODS:
        rows = [r for r in sensitivity[m] if np.isfinite(r["mean_e"])]
        best = min(rows, key=lambda r: r["mean_e"])
        se = best["std_e"] / np.sqrt(max(best["n"], 1))
        near = [r for r in rows if r["mean_e"] <= best["mean_e"] + se]
        ll = np.log([r["lo_dn"] for r in near])
        hh = np.array([r["hi_fraction"] for r in near])
        span_l = np.log(LO_GRID[-1] / LO_GRID[0])
        span_h = HI_GRID[-1] - HI_GRID[0]
        d = ((ll - ll.mean()) / span_l) ** 2 + ((hh - hh.mean()) / span_h) ** 2
        pick = near[int(np.argmin(d))]
        chosen[m] = {
            "lo_dn": pick["lo_dn"],
            "hi_fraction": pick["hi_fraction"],
            "mean_e": pick["mean_e"],
            "std_e": pick["std_e"],
            "n": pick["n"],
            "best_mean_e": best["mean_e"],
            "best_at": [best["lo_dn"], best["hi_fraction"]],
            "standard_error": se,
            "n_near_best": len(near),
            "spread_pct_points": 100.0 * (max(r["mean_e"] for r in rows) - best["mean_e"]),
        }
    chosen["B1"] = {"lo_dn": chosen["M3"]["lo_dn"], "hi_fraction": chosen["M3"]["hi_fraction"], "mean_e": float("nan"),
                    "n_near_best": 0, "note": "B1 is the 1 s frame; hi only marks its clipped sites."}
    chosen["B2"] = {"lo_dn": chosen["M3"]["lo_dn"], "hi_fraction": chosen["M3"]["hi_fraction"], "mean_e": float("nan"),
                    "n_near_best": 0, "note": "Oracle qualifies frames with M3's lo/hi."}
    return {"chosen": chosen, "sensitivity": sensitivity}


# ---- SNR curve and dynamic range -------------------------------------------


def _snr_and_dr(score, meta, methods_op, levels, ref_crops, patches) -> dict:
    results = score["_results"]
    common = score["_common"]
    gain = score["gain"]
    # The windows' patch planes, all together (each plane-patch once).
    curves = {}
    for name in SCORE_METHODS:
        ms, rs, vs = [], [], []
        for p in patches:
            win = p.box
            r, v = ref_crops[win][p.role]
            m = results[name][win]["radiance"] / gain
            mask = _plane(~common[win], p.channel)
            ms.append(_plane(m, p.channel)[mask])
            rs.append(_plane(r, p.channel)[mask])
            vs.append(_plane(v, p.channel)[mask])
        curves[name] = snr_curve(np.concatenate(ms), np.concatenate(rs), np.concatenate(vs), n_bins=12, min_count=200)

    times, f = meta["times"], meta["f"]
    a = meta["anchor"]
    op = methods_op["M3"]
    lo, hi_frac = float(op["lo_dn"]), float(op["hi_fraction"])
    hi_s = float(np.median([levels[c] for c in CHANNELS])) * hi_frac

    def w_b1(x, t, phi):
        w = np.zeros_like(t)
        w[a] = 1.0
        return w

    def w_m3(x, t, phi, lo_cut=lo):
        pred = t * phi
        w = t**2 / (K * pred + SR2)
        w[(pred < lo_cut) | (pred >= hi_s)] = 0.0
        return w

    grid = np.geomspace(2.0, 5000.0, 24)
    predicted = {
        "B1": predicted_snr_curve(times, grid, w_b1, f=f),
        "M3": predicted_snr_curve(times, grid, w_m3, f=f),
        "M3_no_warp_smoothing": predicted_snr_curve(times, grid, w_m3, f=np.ones_like(f)),
        "B1_no_warp_smoothing": predicted_snr_curve(times, grid, w_b1, f=np.ones_like(f)),
    }
    s_min = float(min(levels.values()))
    bright_b1 = CLIP_FRACTION * s_min / float(times[a])
    bright_m3 = CLIP_FRACTION * s_min / float(times.min())
    phi_dr = np.geomspace(1e-3, bright_m3, 200)
    ones = np.ones_like(f)

    def arrays(rows):
        return np.array([r["snr"] for r in rows]), np.array([r["radiance"] for r in rows])

    b1_snr, b1_rad = arrays(predicted_snr_curve(times, phi_dr, w_b1, f=ones))
    m3_snr, m3_rad = arrays(predicted_snr_curve(times, phi_dr, lambda x, t, p: w_m3(x, t, p, 0.0), f=ones))
    measured_range = [float(min(min(c["radiance"]) for c in curves.values() if c["radiance"])),
                      float(max(max(c["radiance"]) for c in curves.values() if c["radiance"]))]
    dr = {
        "B1_predicted": dynamic_range_stops(b1_snr, b1_rad, bright_limit=bright_b1),
        "M3_predicted": dynamic_range_stops(m3_snr, m3_rad, bright_limit=bright_m3),
        "bright_limit_B1_dn_per_s": bright_b1,
        "bright_limit_M3_dn_per_s": bright_m3,
        "measured_patch_radiance_range_dn_per_s": measured_range,
        "note": "Predicted from the noise model without warp smoothing (f = 1), B1 = the 1 s frame; the "
        "shadow end uses lo = 0 so SNR = 1 is reachable. The patches span only the measured range above, "
        "so no dynamic range is measured.",
    }
    return {"curves": curves, "predicted": predicted, "dynamic_range": dr}


# ---- unwarped check ---------------------------------------------------------


def _unwarped_check(config, times_doc, ref_crops, excl_crops, patches, levels, defect, op, gain) -> dict:
    """M3 on bracket B without warping, on the four lowest-texture windows; f = 1."""
    best = {}
    for p in patches:
        if p.box not in best or p.texture < best[p.box].texture:
            best[p.box] = p
    picks = sorted(best.values(), key=lambda p: p.texture)[:4]
    windows = [p.box for p in picks]
    meta = _load_crops(config, "bracket_B", times_doc, None, windows, defect.shape,
                       ROOT / "validation" / "eval_cache", warp=False)
    meta["f"] = np.ones(len(meta["times"]))
    rows = []
    for k, (win, p) in enumerate(zip(windows, picks)):
        pad = meta["pads"][k]
        (pr0, pc0, pr1, pc1), _inner = pad
        d_pad = defect[pr0:pr1, pc0:pc1]
        res = _merge_window(meta["stacks"][k], meta, pad, d_pad, float(op["lo_dn"]), float(op["hi_fraction"]),
                            levels, "M3", want_weights=True)
        r, v = ref_crops[win][p.role]
        mask = ~(excl_crops[win] | res["filled"] | res["clipped"])
        parts = error_parts(_plane(res["radiance"] / gain, p.channel), _plane(r, p.channel),
                            _plane(v, p.channel), _plane(mask, p.channel))
        var = predicted_merge_variance(res["weights"], meta["times"], np.maximum(res["phi"], 1e-6), f=meta["f"])
        rel = _plane(np.sqrt(var) / np.maximum(res["phi"], 1e-6), p.channel)[_plane(mask, p.channel)]
        rows.append({"box": list(win), "role": p.role, "channel": p.channel, "texture": p.texture,
                     "e": parts["e"], "bias": parts["bias"], "scatter": parts["scatter"],
                     "predicted": float(np.nanmedian(rel))})
    return {"windows": rows, "note": "Unwarped M3 on bracket B, lowest-texture windows; f = 1 in the prediction. "
            "Scatter should match the predicted noise if misregistration is negligible there."}


# ---- outputs ------------------------------------------------------------------


def _plot_snr(snr, path: Path, score_b: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    ax = axes[0]
    styles = {"B1": ("C7", "o"), "M1": ("C0", "s"), "M3": ("C3", "D"), "M3j": ("C1", "^"), "M3e": ("C2", "v")}
    for name, (color, marker) in styles.items():
        c = snr["curves"].get(name) or {}
        if c.get("radiance"):
            ax.loglog(c["radiance"], c["snr"], marker=marker, ls="-", color=color, ms=4, lw=1, label=f"{name} measured")
    for name, color, ls in (("B1", "C7", "--"), ("M3", "C3", "--"), ("M3_no_warp_smoothing", "C3", ":")):
        pred = snr["predicted"][name]
        ax.loglog([p["radiance"] for p in pred], [p["snr"] for p in pred], ls, color=color, lw=1.2,
                  label=f"{name.replace('_', ' ')} predicted")
    ax.set_xlabel("reference radiance (DN/s)")
    ax.set_ylabel("SNR = mean(R) / corrected RMS(M − R)")
    ax.set_title("Bracket B patches (light-level gain divided out)", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(True, which="both", alpha=0.3)
    ax = axes[1]
    rows = score_b["per_patch_M3"]
    r = np.array([x["mean_r"] for x in rows])
    ax.semilogx(r, [100 * x["scatter"] for x in rows], "o", color="C3", ms=4, label="M3 scatter")
    ax.semilogx(r, [100 * x["bias"] for x in rows], "x", color="C0", ms=5, label="M3 bias")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("patch mean radiance (DN/s)")
    ax.set_ylabel("% of mean(R)")
    ax.set_title("Bracket B, per plane-patch: bias vs scatter (M3)", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(True, which="both", alpha=0.3)
    fig.suptitle("Step 13 evaluation", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _set_top_level(path: Path, updates: dict) -> list[str]:
    """Replace the values of existing top-level keys in place, keeping the file's layout."""
    lines = path.read_text(encoding="utf-8").split("\n")
    starts = [i for i, l in enumerate(lines) if re.match(r'^  "[^"]+": ', l)]
    missing = []
    for key, value in updates.items():
        idx = next((i for i in starts if lines[i].startswith(f'  "{key}": ')), None)
        if idx is None:
            missing.append(key)
            continue
        nxt = next((j for j in starts if j > idx), None)
        end = (nxt if nxt is not None else len(lines) - 1) - 1
        while end > idx and lines[end].strip() in ("", "}"):
            end -= 1
        comma = lines[end].rstrip().endswith(",")
        lines[idx : end + 1] = [f'  "{key}": {json.dumps(value, ensure_ascii=False, default=_json_default)}' + ("," if comma else "")]
        starts = [i for i, l in enumerate(lines) if re.match(r'^  "[^"]+": ', l)]
    path.write_text("\n".join(lines), encoding="utf-8")
    json.loads(path.read_text(encoding="utf-8"))  # still valid JSON
    return missing


def _update_results(path: Path, summary: dict, op: dict) -> list[str]:
    if not path.is_file():
        return []
    b = summary["bracket_B"]["methods"]
    dr = summary["dynamic_range"]
    refs = summary["references"]
    mapping = {
        "error_B1_single": "B1", "error_B2_oracle": "B2", "error_B3_equal": "B3",
        "error_M1_hat_per_channel": "M1", "error_M2_hat_joint": "M2", "error_M3_optimal": "M3",
        "error_M3j_optimal_joint": "M3j", "error_M3e_exif_times": "M3e",
    }
    updates = {key: [round(b[m]["mean"], 5), round(b[m]["std"], 5)] for key, m in mapping.items()}
    updates.update({
        "operating_point_lo_dn": op["methods"]["M3"]["lo_dn"],
        "operating_point_hi_fraction": op["methods"]["M3"]["hi_fraction"],
        "operating_point_provisional": False,
        "operating_point_per_method": {k: {"lo_dn": v["lo_dn"], "hi_fraction": v["hi_fraction"]} for k, v in op["methods"].items()},
        "reference_residual_relative_short": refs["ref_1_60s"]["median_relative_residual"],
        "reference_residual_relative_1_4s": refs["ref_1_4s"]["median_relative_residual"],
        "reference_residual_relative_mid": refs["ref_4s"]["median_relative_residual"],
        "reference_residual_relative_long": refs["ref_30s"]["median_relative_residual"],
        "eval_time_scale_floor_pct": summary["time_scale_floor_pct"],
        "dynamic_range_stops_single_snr1": dr["B1_predicted"]["snr_1"],
        "dynamic_range_stops_merge_snr1": dr["M3_predicted"]["snr_1"],
        "dynamic_range_stops_merge_snr10": dr["M3_predicted"]["snr_10"],
        "dynamic_range_predicted": True,
        "eval_path": "validation/eval.json",
    })
    return _set_top_level(path, updates)


def _json_default(obj):
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, tuple):
        return list(obj)
    raise TypeError(type(obj))


if __name__ == "__main__":
    raise SystemExit(main())
