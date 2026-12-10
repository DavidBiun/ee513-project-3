"""Step 10: run B1, B3 and M1 (and B2 if a reference is available) on a bracket.

Streams the bracket one frame at a time (warped by the session shifts, blurred frames
dropped, estimated shutter times), merges with
``lo`` / ``hi_fraction`` from ``operating_point.json`` when present (writes a
provisional file only if none exists yet), and records coverage / fill stats
plus a log-radiance preview.

Writes ``validation/merge_v1.json``, ``validation/merge_v1.npz`` and
``validation/merge_v1.png``.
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

from hdr.align import load_alignment, shifts_for, warp_mosaic  # noqa: E402
from hdr.align import SKIP_PX  # noqa: E402
from hdr.config import load_set  # noqa: E402
from hdr.io import bracket_rows, iter_mosaics  # noqa: E402
from hdr.merge import (  # noqa: E402
    CLIP_FRACTION,
    DEFAULT_HI_FRACTION,
    DEFAULT_LO_DN,
    MergeResult,
    WeightedMerge,
    equal_weight,
    hat_weight,
    make_hi_map,
    middle_index,
    oracle_patch,
    single_frame,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", default="bracket_03_night_eval")
    parser.add_argument("--role", default="bracket_A")
    parser.add_argument("--lo", type=float, default=None, help="override operating_point lo_dn")
    parser.add_argument(
        "--hi-fraction", type=float, default=None, help="override operating_point hi_fraction"
    )
    parser.add_argument("--alignment", default=str(ROOT / "validation" / "alignment.json"))
    parser.add_argument("--saturation", default=str(ROOT / "validation" / "saturation.json"))
    parser.add_argument("--defects", default=str(ROOT / "validation" / "defect_mask.npz"))
    parser.add_argument("--times", default=str(ROOT / "validation" / "shutter_times.json"))
    parser.add_argument("--linearity", default=str(ROOT / "validation" / "linearity.json"))
    parser.add_argument("--out", default=str(ROOT / "validation"))
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    op_path = out / "operating_point.json"
    op = {}
    if op_path.is_file():
        op = json.loads(op_path.read_text(encoding="utf-8"))
    # Prefer a frozen per-method default (M3) when present; else legacy single lo/hi.
    methods_op = op.get("methods") or {}
    default_op = methods_op.get("M3") or methods_op.get("M1") or op
    lo = float(
        args.lo if args.lo is not None else default_op.get("lo_dn", DEFAULT_LO_DN)
    )
    hi_fraction = float(
        args.hi_fraction
        if args.hi_fraction is not None
        else default_op.get("hi_fraction", DEFAULT_HI_FRACTION)
    )

    config = load_set(args.set, root=ROOT)
    levels = json.loads(Path(args.saturation).read_text(encoding="utf-8"))["levels"]
    defect = np.load(args.defects)["defect_mask"].astype(bool)
    times_doc = json.loads(Path(args.times).read_text(encoding="utf-8"))
    blurred = set(config.frames.get("blurred", []))

    all_paths, _ = bracket_rows(config, args.role)  # metadata checks on every file
    paths, rows = bracket_rows(config, args.role, skip=blurred)
    files = [row["file"] for row in rows]
    dropped = [p.name for p in all_paths if p.name in blurred]
    nominal = [float(row["nominal_t"]) for row in rows]

    merge_times = times_doc.get("merge_times_s", {}).get(args.role)
    if merge_times is None or len(merge_times) != len(files):
        raise SystemExit(
            f"merge_times_s[{args.role}] length {None if merge_times is None else len(merge_times)} "
            f"!= {len(files)} frames after dropping blurred"
        )
    times = np.asarray(merge_times, dtype=np.float64)
    alignment_path = Path(args.alignment)
    shifts = (
        shifts_for(files, load_alignment(alignment_path))
        if alignment_path.is_file()
        else [(0.0, 0.0)] * len(files)
    )

    shape = (defect.shape[0], defect.shape[1])
    hi = make_hi_map(shape, levels, hi_fraction)
    clip = make_hi_map(shape, levels, CLIP_FRACTION)
    mid = middle_index(times)
    print(
        f"  N={len(files)} (dropped {dropped or 'none'}); "
        f"middle={files[mid]} t={times[mid]:.4f}s; lo={lo}, hi_fraction={hi_fraction}"
        + (f" (from {op_path.name})" if op_path.is_file() else " (defaults)"),
        flush=True,
    )

    # One pass over the frames: B3 and M1 accumulate, B1 keeps the middle frame,
    # B2 keeps only its patch crops.
    common = {"lo": lo, "defect": defect, "clip_level": clip}
    acc = {
        "B3": WeightedMerge(times, lambda x, i: equal_weight(x, lo, hi), method="B3", **common),
        "M1": WeightedMerge(times, lambda x, i: hat_weight(x, lo, hi), method="M1", **common),
    }
    patches = _linearity_patches(Path(args.linearity))
    crops: list[list[np.ndarray]] = [[] for _ in patches]
    results: dict[str, MergeResult] = {}
    for i, frame in enumerate(iter_mosaics(paths)):
        dx, dy = shifts[i]
        if np.hypot(dx, dy) >= SKIP_PX:
            frame = warp_mosaic(frame, dx, dy)
        for merge in acc.values():
            merge.add(frame, i)
        if i == mid:
            results["B1"] = single_frame(frame, times[i], i, defect=defect, clip_level=clip, hi=hi)
        for k, (r0, c0, r1, c1) in enumerate(patches):
            crops[k].append(frame[r0:r1, c0:c1].copy())
        print(f"  merged {files[i]}", flush=True)
        del frame
    for name in list(acc):
        results[name] = acc.pop(name).finish()

    if patches:
        # Smoke check only: scored against M1, which is dominated by the long frames,
        # so the oracle picks a long frame by construction. Step 13 scores against the
        # reference stacks.
        m1 = results["M1"].radiance
        b2 = np.full(shape, np.nan, dtype=np.float32)
        b2_w = np.zeros(shape, dtype=np.float32)
        chosen = []
        for (r0, c0, r1, c1), stack in zip(patches, crops):
            pick = oracle_patch(
                np.stack(stack), times, m1[r0:r1, c0:c1], lo=lo, hi=hi[r0:r1, c0:c1],
                defect=defect[r0:r1, c0:c1],
            )
            if pick is None:
                continue
            b2[r0:r1, c0:c1] = pick.pop("radiance")
            b2_w[r0:r1, c0:c1] = 1.0
            chosen.append({"box": [r0, c0, r1, c1], **pick})
        results["B2"] = MergeResult(
            radiance=b2, weight_sum=b2_w, filled=np.zeros(shape, dtype=bool), method="B2",
            meta={
                "patches": chosen,
                "n_patches": len(chosen),
                "note": "Scored against M1 on linearity patches: a smoke check only (circular; "
                "picks long frames by construction). Step 13 uses the reference stacks.",
            },
        )

    summary = {
        "set": args.set,
        "role": args.role,
        "files": files,
        "nominal_s": nominal,
        "times_s": [float(t) for t in times],
        "dropped_blurred": dropped,
        "middle_index": mid,
        "middle_file": files[mid],
        "lo_dn": lo,
        "hi_fraction": hi_fraction,
        "clip_fraction": CLIP_FRACTION,
        "predicted_snr_at_40_dn_per_s": _predicted_snr(40.0, times, mid, lo, hi.max()),
        "methods": {},
    }
    for name, result in results.items():
        stats = _stats(result, defect)
        summary["methods"][name] = stats
        print(
            f"  {name}: covered={100*stats['covered_fraction']:.3f}%  "
            f"filled={stats['n_filled']}  clipped={stats['n_clipped']}  "
            f"median={stats['median_dn_per_s']:.4g} DN/s  "
            f"p99={stats['p99_dn_per_s']:.4g} DN/s"
        )
    snr = summary["predicted_snr_at_40_dn_per_s"]
    print(f"  predicted SNR at 40 DN/s: B1 {snr['B1']:.1f}, M1 {snr['M1']:.1f}")

    if not op_path.is_file():
        provisional = {
            "lo_dn": lo,
            "hi_fraction": hi_fraction,
            "provisional": True,
            "note": "Provisional operating point from Step 10; freeze on bracket A in Step 13.",
            "set": args.set,
            "role": args.role,
        }
        op_path.write_text(json.dumps(provisional, indent=2), encoding="utf-8")
        print(f"wrote provisional {op_path}")
    else:
        print(f"left existing {op_path} unchanged (provisional={op.get('provisional')})")
    (out / "merge_v1.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez_compressed(
        out / "merge_v1.npz",
        **{f"{name}_radiance": result.radiance for name, result in results.items()},
        **{f"{name}_filled": result.filled for name, result in results.items()},
        **{f"{name}_clipped": result.clipped for name, result in results.items() if result.clipped is not None},
        defect=defect,
        times_s=times,
    )
    _plot(results, defect, out / "merge_v1.png")
    print(f"wrote {out / 'merge_v1.json'}, {out / 'merge_v1.npz'}, {out / 'merge_v1.png'}")
    return 0


def _predicted_snr(phi: float, times: np.ndarray, mid: int, lo: float, hi: float) -> dict[str, float]:
    """Predicted SNR at radiance ``phi`` (DN/s) from the Project 1 noise model.

    B1: the middle frame alone. M1: hat weights on the expected values, variance of
    ``Σ w x/t / Σ w`` with independent frames.
    """
    from hdr.noise import PROJECT1_K, PROJECT1_SR2

    x = phi * times
    var_x = PROJECT1_K * x + PROJECT1_SR2
    b1 = float(x[mid] / np.sqrt(var_x[mid]))
    w = hat_weight(x, lo, hi).astype(np.float64)
    if w.sum() <= 0:
        return {"B1": b1, "M1": float("nan")}
    var_m = float(np.sum(w**2 * var_x / times**2) / w.sum() ** 2)
    return {"B1": b1, "M1": float(phi / np.sqrt(var_m))}


def _linearity_patches(path: Path) -> list[list[int]]:
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    boxes = []
    seen = set()
    for channel in data.get("channels", {}).values():
        for patch in channel:
            box = tuple(patch["box"])
            if box in seen:
                continue
            seen.add(box)
            boxes.append(list(box))
    return boxes


def _stats(result, defect: np.ndarray) -> dict:
    rad = result.radiance.astype(np.float64)
    weighed = result.weight_sum > 0
    clipped = result.clipped if result.clipped is not None else np.zeros(rad.shape, dtype=bool)
    keep = weighed & ~result.filled & ~clipped & ~defect & np.isfinite(rad) & (rad > 0)
    values = rad[keep]
    meta = result.meta or {}
    # Drop per-patch rows from the JSON summary (large); keep counts.
    meta_out = {key: value for key, value in meta.items() if key != "patches"}
    if "patches" in meta and isinstance(meta["patches"], list):
        meta_out["n_patches"] = len(meta["patches"])
        meta_out["patch_indices"] = [p["index"] for p in meta["patches"]]
    return {
        "method": result.method,
        "covered_fraction": float(weighed.mean()),
        "n_filled": int(result.filled.sum()),
        "n_clipped": int(clipped.sum()),
        "filled_fraction": float(result.filled.mean()),
        "median_dn_per_s": float(np.median(values)) if values.size else None,
        "p10_dn_per_s": float(np.percentile(values, 10)) if values.size else None,
        "p90_dn_per_s": float(np.percentile(values, 90)) if values.size else None,
        "p99_dn_per_s": float(np.percentile(values, 99)) if values.size else None,
        "meta": meta_out,
    }


def _preview(radiance: np.ndarray, hide: np.ndarray, step: int = 4) -> np.ndarray:
    """Mean of each 2x2 Bayer block (hidden sites left out), every ``step``-th block.

    Showing the mosaic itself would draw the Bayer pattern, and rendering 24 Mpx costs
    about 0.8 GB per panel.
    """
    h, w = radiance.shape
    total = np.zeros((h // 2, w // 2), dtype=np.float32)
    count = np.zeros((h // 2, w // 2), dtype=np.float32)
    for row in (0, 1):
        for col in (0, 1):
            ok = ~hide[row::2, col::2]
            total += np.where(ok, radiance[row::2, col::2], 0.0)
            count += ok
    with np.errstate(invalid="ignore", divide="ignore"):
        block = np.where(count > 0, total / count, np.nan)
    return block[::step, ::step]


def _plot(results: dict, defect: np.ndarray, path: Path) -> None:
    names = [n for n in ("B1", "B3", "M1") if n in results]
    fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 3.6))
    if len(names) == 1:
        axes = [axes]
    for ax, name in zip(axes, names):
        clipped = results[name].clipped
        hide = defect | results[name].filled | (clipped if clipped is not None else False)
        show = _preview(results[name].radiance, hide)
        positive = show[np.isfinite(show) & (show > 0)]
        vmin = float(np.percentile(positive, 5)) if positive.size else 1.0
        vmax = float(np.percentile(positive, 99)) if positive.size else 10.0
        im = ax.imshow(
            np.log10(np.clip(show, vmin, None)),
            cmap="magma",
            vmin=np.log10(vmin),
            vmax=np.log10(vmax),
        )
        n_clip = 0 if clipped is None else int(clipped.sum())
        ax.set_title(f"{name}  (filled {results[name].filled.sum()}, clipped {n_clip})", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="log10 DN/s")
    fig.suptitle("Step 10 merges (log radiance, 2x2-block mean; filled, clipped and defect sites left out)", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
