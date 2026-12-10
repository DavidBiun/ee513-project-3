"""Command line: ``python -m hdr`` (Step 19).

Merges a NEF bracket (or the committed ``sample/`` crop) to radiance + a
tone-mapped PNG. Defaults match the frozen operating point and the Step 18
shipped tone map (local / Durand).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

# Shipped operator (Step 18 ship decision on bracket_02_night).
SHIPPED_TONEMAP = "local"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hdr",
        description="Merge a NEF bracket to a radiance map and a tone-mapped PNG.",
    )
    parser.add_argument("bracket_folder", help="Folder of NEFs, a set name, or sample/")
    parser.add_argument("--out", required=True, help="Directory for radiance, variance, and PNG")
    parser.add_argument(
        "--weights",
        choices=("optimal", "hat", "equal"),
        default="optimal",
    )
    parser.add_argument(
        "--joint",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Cut a whole Bayer block when any channel nears clipping (M3j). "
        "Default off: per-site cuts (M3).",
    )
    parser.add_argument(
        "--times",
        choices=("estimated", "exif"),
        default="estimated",
    )
    parser.add_argument(
        "--tonemap",
        choices=("local", "global"),
        default=SHIPPED_TONEMAP,
    )
    parser.add_argument(
        "--lo", type=float, default=None,
        help="Low-signal threshold in DN (default: validation/operating_point.json)",
    )
    parser.add_argument(
        "--hi", type=float, default=None,
        help="Clip threshold as a fraction of saturation (default: operating_point.json)",
    )
    parser.add_argument(
        "--alignment",
        default=None,
        help="Alignment JSON (default: validation/alignment.json or alignment_<set>.json)",
    )
    parser.add_argument(
        "--times-file",
        default=None,
        help="Shutter-times JSON (default: validation/shutter_times.json or shutter_times_<set>.json)",
    )
    parser.add_argument("--role", default=None, help="Frame role to merge (default: from set.yaml merge:)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}

    sample = _is_sample(args.bracket_folder)
    if sample:
        return _run_sample(args, out, timings)

    from hdr.config import load_set

    set_name, config = _resolve_set(args.bracket_folder)
    role = args.role or _default_role(config)
    method = _method_name(args.weights, args.joint)

    op = json.loads((ROOT / "validation" / "operating_point.json").read_text(encoding="utf-8"))
    lo, hi_fraction = _lo_hi(op, method, args.lo, args.hi)
    levels = json.loads((ROOT / "validation" / "saturation.json").read_text(encoding="utf-8"))["levels"]
    defect = np.load(ROOT / "validation" / "defect_mask.npz")["defect_mask"].astype(bool)

    alignment_path = Path(
        args.alignment
        or _prefer(
            ROOT / "validation" / f"alignment_{set_name}.json",
            ROOT / "validation" / "alignment.json",
        )
    )
    times_path = Path(
        args.times_file
        or _prefer(
            ROOT / "validation" / f"shutter_times_{set_name}.json",
            ROOT / "validation" / "shutter_times.json",
        )
    )

    info: dict[str, Any] = {}
    t0 = time.perf_counter()
    merge, files, times_s, shifts = _merge_role(
        config,
        role,
        method=method,
        weights=args.weights,
        joint=args.joint,
        lo=lo,
        hi_fraction=hi_fraction,
        levels=levels,
        defect=defect,
        times_mode=args.times,
        times_path=times_path,
        alignment_path=alignment_path,
        timings=timings,
        info=info,
    )
    timings["merge_total_ms"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    from hdr.color import daylight_wb_gains, render_color, wb_gains_from_mosaic

    wb_path = ROOT / "outputs" / set_name / "wb_gains.json"
    if config.wb_patch == "daylight":
        gains = daylight_wb_gains()
    elif wb_path.is_file():
        gains = tuple(float(g) for g in json.loads(wb_path.read_text(encoding="utf-8"))["gains"])
    else:
        gains = wb_gains_from_mosaic(merge.radiance, config.wb_patch, defect)
    color = render_color(
        merge.radiance,
        defect=defect,
        filled=merge.filled,
        clipped=merge.clipped,
        wb_patch=config.wb_patch,
        wb_gains=gains,
    )
    timings["demosaic_color_ms"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    from hdr.tonemap import durand, reinhard, to_uint8

    encoded = durand(color.rgb) if args.tonemap == "local" else reinhard(color.rgb)
    timings["tonemap_ms"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    np.save(out / "radiance.npy", color.rgb.astype(np.float32))
    cv2.imwrite(str(out / "radiance.hdr"), np.ascontiguousarray(color.rgb[..., ::-1]))
    if merge.variance is not None:
        np.save(out / "variance.npy", merge.variance)
    cv2.imwrite(str(out / "tonemapped.png"), to_uint8(encoded)[:, :, ::-1])
    timings["write_ms"] = (time.perf_counter() - t0) * 1000.0

    run = {
        "set": set_name,
        "role": role,
        "method": method,
        "weights": args.weights,
        "joint": args.joint,
        "times_mode": args.times,
        "times_source": info.get("times_source"),
        "tonemap": args.tonemap,
        "lo_dn": lo,
        "hi_fraction": hi_fraction,
        "files": files,
        "times_s": times_s,
        "shifts": [{"dx": float(dx), "dy": float(dy)} for dx, dy in shifts],
        "wb_gains": {"R": gains[0], "G": gains[1], "B": gains[2]},
        "n_filled": int(merge.filled.sum()),
        "n_clipped": int(merge.clipped.sum()) if merge.clipped is not None else 0,
        "timings_ms": timings,
        "alignment": str(alignment_path),
        "times_file": str(times_path),
    }
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} (tonemap={args.tonemap}, method={method})")
    return 0


def _run_sample(args: argparse.Namespace, out: Path, timings: dict[str, float]) -> int:
    """End-to-end on ``sample/bracket.npz`` (no NEF decode)."""
    sample_path = ROOT / "sample" / "bracket.npz"
    if not sample_path.is_file():
        raise SystemExit(f"missing {sample_path}")
    t0 = time.perf_counter()
    data = np.load(sample_path, allow_pickle=True)
    stack = np.asarray(data["mosaics"], dtype=np.float32)
    times_s = np.asarray(data["times_s"], dtype=np.float64)
    levels = {k: float(v) for k, v in zip(("R", "Gr", "Gb", "B"), data["levels"])}
    defect = np.asarray(data["defect"], dtype=bool)
    timings["nef_decode_ms"] = (time.perf_counter() - t0) * 1000.0
    timings["align_ms"] = 0.0
    timings["time_estimation_ms"] = 0.0

    from hdr.merge import (
        CLIP_FRACTION,
        WeightedMerge,
        hat_weight,
        hat_weight_joint,
        make_hi_map,
        optimal_weights,
        smooth_phi,
    )
    from hdr.noise import PROJECT1_K, PROJECT1_SR2

    op = json.loads((ROOT / "validation" / "operating_point.json").read_text(encoding="utf-8"))
    method = _method_name(args.weights, args.joint)
    lo, hi_fraction = _lo_hi(op, method, args.lo, args.hi)
    hi = make_hi_map(stack.shape[1:], levels, hi_fraction)
    clip = make_hi_map(stack.shape[1:], levels, CLIP_FRACTION)

    t0 = time.perf_counter()
    if args.weights == "equal":
        def wfn(x, i):
            return np.ones(x.shape, dtype=np.float64)
    elif args.weights == "hat":
        wfn = (
            (lambda x, i: hat_weight_joint(x, lo, hi, defect))
            if args.joint
            else (lambda x, i: hat_weight(x, lo, hi))
        )
    else:
        m2 = WeightedMerge(
            times_s,
            lambda x, i: hat_weight_joint(x, lo, hi, defect),
            lo=lo,
            defect=defect,
            clip_level=clip,
            method="M2",
        )
        for i, frame in enumerate(stack):
            m2.add(frame, i)
        phi = smooth_phi(m2.finish().radiance, defect=defect)
        cache: dict[str, np.ndarray] = {}
        wfn = lambda x, i: cache.setdefault(
            "w",
            optimal_weights(
                x, float(times_s[i]), phi, PROJECT1_K, PROJECT1_SR2, lo, hi,
                clip_level=clip, defect=defect, joint="block" if args.joint else "none",
            ),
        )

    acc = WeightedMerge(times_s, wfn, lo=lo, defect=defect, clip_level=clip, method=method)
    for i, frame in enumerate(stack):
        if args.weights == "optimal":
            cache.clear()
        acc.add(frame, i)
    merge = acc.finish()
    if args.weights == "optimal":
        wsum = merge.weight_sum.astype(np.float64)
        var = np.full(wsum.shape, np.nan, dtype=np.float32)
        good = wsum > 0
        var[good] = (1.0 / wsum[good]).astype(np.float32)
        merge.variance = var
    timings["merge_total_ms"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    from hdr.color import render_color
    from hdr.tonemap import durand, reinhard, to_uint8

    # Same Step 14 path as a full run (fill, hybrid demosaic, set gains, neutralize
    # merge-clipped sites, CCM); the crop has no wb_patch, so the set's gains are given.
    gains = tuple(float(g) for g in data["wb_gains"])
    rgb = render_color(
        merge.radiance,
        defect=defect,
        filled=merge.filled,
        clipped=merge.clipped,
        wb_patch="daylight",
        wb_gains=gains,
    ).rgb
    timings["demosaic_color_ms"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    encoded = durand(rgb) if args.tonemap == "local" else reinhard(rgb)
    timings["tonemap_ms"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    np.save(out / "radiance.npy", rgb.astype(np.float32))
    cv2.imwrite(str(out / "radiance.hdr"), np.ascontiguousarray(rgb[..., ::-1]))
    if merge.variance is not None:
        np.save(out / "variance.npy", merge.variance)
    cv2.imwrite(str(out / "tonemapped.png"), to_uint8(encoded)[:, :, ::-1])
    timings["write_ms"] = (time.perf_counter() - t0) * 1000.0
    (out / "run.json").write_text(
        json.dumps(
            {
                "sample": True,
                "method": method,
                "tonemap": args.tonemap,
                "lo_dn": lo,
                "hi_fraction": hi_fraction,
                "times_s": [float(t) for t in times_s],
                "timings_ms": timings,
                "shape": list(stack.shape),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {out} (sample, tonemap={args.tonemap})")
    return 0


def _is_sample(folder: str) -> bool:
    p = Path(folder)
    return folder in {"sample", "sample/"} or (p.name == "sample" and (ROOT / "sample").is_dir())


def _resolve_set(folder: str):
    from hdr.config import load_set, load_set_file

    p = Path(folder)
    if (ROOT / "images" / folder / "set.yaml").is_file():
        return folder, load_set(folder, root=ROOT)
    if p.is_dir() and (p / "set.yaml").is_file():
        cfg = load_set_file(p / "set.yaml")
        return cfg.name, cfg
    raise SystemExit(f"cannot resolve set from {folder!r}")


def _default_role(config) -> str:
    if config.merge:
        return next(iter(config.merge))
    for cand in ("bracket_B", "bracket_full", "bracket"):
        if cand in config.frames:
            return cand
    return next(iter(config.frames))


def _method_name(weights: str, joint: bool) -> str:
    if weights == "equal":
        return "B3"
    if weights == "hat":
        return "M2" if joint else "M1"
    return "M3j" if joint else "M3"


def _lo_hi(op: dict, method: str, lo: float | None, hi: float | None) -> tuple[float, float]:
    methods = op.get("methods") or {}
    entry = methods.get(method) or methods.get("M3") or op
    return (
        float(lo if lo is not None else entry.get("lo_dn", op.get("lo_dn", 10.0))),
        float(hi if hi is not None else entry.get("hi_fraction", op.get("hi_fraction", 0.85))),
    )


def _prefer(primary: Path, fallback: Path) -> Path:
    return primary if primary.is_file() else fallback


def _merge_role(
    config,
    role: str,
    *,
    method: str,
    weights: str,
    joint: bool,
    lo: float,
    hi_fraction: float,
    levels: dict,
    defect: np.ndarray,
    times_mode: str,
    times_path: Path,
    alignment_path: Path,
    timings: dict[str, float],
    info: dict[str, Any],
):
    from hdr.align import SKIP_PX, load_alignment, shifts_for, warp_mosaic
    from hdr.io import bracket_rows, iter_mosaics
    from hdr.merge import (
        CLIP_FRACTION,
        WeightedMerge,
        hat_weight,
        hat_weight_joint,
        make_hi_map,
        optimal_weights,
        smooth_phi,
    )
    from hdr.noise import PROJECT1_K, PROJECT1_SR2

    skip = set(config.frames.get("blurred", []))
    paths, rows = bracket_rows(config, role, skip=skip)
    files = [r["file"] for r in rows]
    nominal = np.array([float(r["nominal_t"]) for r in rows], dtype=np.float64)

    t0 = time.perf_counter()
    if times_mode == "exif":
        times, times_source = nominal.copy(), "exif (requested)"
    elif not times_path.is_file():
        times, times_source = nominal.copy(), f"exif: no times file {times_path.name}"
    else:
        doc = json.loads(times_path.read_text(encoding="utf-8"))
        merge_times = (doc.get("merge_times_s") or {}).get(role)
        if merge_times is None or len(merge_times) != len(files):
            times = nominal.copy()
            times_source = f"exif: {times_path.name} has no merge_times_s for {role} ({len(files)} frames)"
        else:
            times = np.asarray(merge_times, dtype=np.float64)
            times_source = f"estimated: {times_path.name}"
    if times_source.startswith("exif:"):
        print(f"warning: --times estimated but {times_source[6:]}; using EXIF times", flush=True)
    timings["time_estimation_ms"] = (time.perf_counter() - t0) * 1000.0
    info["times_source"] = times_source

    t0 = time.perf_counter()
    alignment = load_alignment(alignment_path) if alignment_path.is_file() else {}
    shifts = shifts_for(files, alignment) if alignment else [(0.0, 0.0)] * len(files)
    timings["align_ms"] = (time.perf_counter() - t0) * 1000.0

    hi = make_hi_map(defect.shape, levels, hi_fraction)
    clip = make_hi_map(defect.shape, levels, CLIP_FRACTION)
    common = {"lo": lo, "defect": defect, "clip_level": clip}
    joint_mode = "block" if joint else "none"

    # Load and warp every frame once (decode and warp timed separately).
    t_dec = t_warp = 0.0
    frames_list = []
    frame_iter = iter_mosaics(paths)
    for i in range(len(paths)):
        t1 = time.perf_counter()
        frame = next(frame_iter)
        t_dec += time.perf_counter() - t1
        dx, dy = shifts[i]
        if np.hypot(dx, dy) >= SKIP_PX:
            t1 = time.perf_counter()
            frame = warp_mosaic(frame, dx, dy)
            t_warp += time.perf_counter() - t1
        frames_list.append(frame)
    timings["nef_decode_ms"] = t_dec * 1000.0
    timings["align_ms"] += t_warp * 1000.0  # reading shifts + warping

    if weights == "equal":
        wfn = lambda x, i: np.ones(x.shape, dtype=np.float64)
        acc = WeightedMerge(times, wfn, method=method, **common)
        for i, frame in enumerate(frames_list):
            acc.add(frame, i)
        return acc.finish(), files, [float(t) for t in times], shifts

    if weights == "hat":
        wfn = (
            (lambda x, i: hat_weight_joint(x, lo, hi, defect))
            if joint
            else (lambda x, i: hat_weight(x, lo, hi))
        )
        acc = WeightedMerge(times, wfn, method=method, **common)
        for i, frame in enumerate(frames_list):
            acc.add(frame, i)
        return acc.finish(), files, [float(t) for t in times], shifts

    m2 = WeightedMerge(
        times, lambda x, i: hat_weight_joint(x, lo, hi, defect), method="M2", **common
    )
    for i, frame in enumerate(frames_list):
        m2.add(frame, i)
    phi = smooth_phi(m2.finish().radiance, defect=defect)
    cache: dict[str, np.ndarray] = {}
    acc = WeightedMerge(times, lambda x, i: cache["w"], method=method, **common)
    for i, frame in enumerate(frames_list):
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
            joint=joint_mode,
        )
        acc.add(frame, i)
        cache.clear()
    result = acc.finish()
    wsum = result.weight_sum.astype(np.float64)
    var = np.full(wsum.shape, np.nan, dtype=np.float32)
    good = wsum > 0
    var[good] = (1.0 / wsum[good]).astype(np.float32)
    result.variance = var
    result.method = method
    return result, files, [float(t) for t in times], shifts


if __name__ == "__main__":
    raise SystemExit(main())
