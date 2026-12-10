"""Step 8, shutter times: ratio of sums on the night bracket, anchored at 1 s.

1/8 s and longer: adjacent-pair ratio of sums on bracket A (blurred frames dropped,
alignment applied), checked on bracket B and against the reference stacks.
Shorter than 0.1 s: only lamp-edge sites overlap in this dim scene, and a sub-pixel
misregistration moves those ratios by a few percent, so the times come from the even
linearity patches instead (flagged low confidence), checked on bracket B.
Also measures frame-to-frame jitter in each reference stack (flicker check) and redoes
the linearity intercept test. Writes ``validation/shutter_times.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from hdr.align import SKIP_PX, apply_shifts, load_alignment, shifts_for, warp_mosaic  # noqa: E402
from hdr.config import load_set  # noqa: E402
from hdr.exposure import (  # noqa: E402
    SHORT_SPLIT_S,
    estimate_times_report,
    frame_ratio,
    linearity_patches,
    power_of_two_time,
    short_times_from_patches,
    stack_jitter,
)
from hdr.io import exif_table, frame_paths, load_bracket, load_mosaic  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", default="bracket_03_night_eval")
    parser.add_argument("--role", default="bracket_A")
    parser.add_argument(
        "--check-role",
        default="bracket_B",
        help='Second bracket for a B-vs-A check. Pass "none" to skip (demo sets).',
    )
    parser.add_argument(
        "--ref-roles",
        nargs="*",
        default=None,
        help="Reference stacks to match. Omit the flag's values (empty) or pass 'none' to skip.",
    )
    parser.add_argument("--alignment", default=str(ROOT / "validation" / "alignment.json"))
    parser.add_argument("--saturation", default=str(ROOT / "validation" / "saturation.json"))
    parser.add_argument("--defects", default=str(ROOT / "validation" / "defect_mask.npz"))
    parser.add_argument("--linearity", default=str(ROOT / "validation" / "linearity.json"))
    parser.add_argument(
        "--eval-times",
        default=str(ROOT / "validation" / "shutter_times.json"),
        help="Eval-set times used as fallback for short stops when no linearity patches exist.",
    )
    parser.add_argument(
        "--short-times",
        choices=("auto", "ratio"),
        default="auto",
        help="Frames below the split: 'auto' = linearity patches if this set has them, else the "
        "eval set's times (fine under steady lamps). 'ratio' = keep the adjacent-pair ratio chain "
        "for every frame, so short frames get effective exposures too (needed when the light "
        "drifts, e.g. the day set: eval-set times would ignore the drift between the short "
        "frames and the 1 s anchor).",
    )
    parser.add_argument("--out", default=str(ROOT / "validation" / "shutter_times.json"))
    args = parser.parse_args()
    check_role = (args.check_role or "").strip()
    if check_role.lower() in {"", "none", "-"}:
        check_role = ""
    if args.ref_roles is None:
        ref_roles = ["ref_1_60s", "ref_1_4s", "ref_4s", "ref_30s"]
    elif args.ref_roles == [] or args.ref_roles == ["none"]:
        ref_roles = []
    else:
        ref_roles = list(args.ref_roles)

    config = load_set(args.set, root=ROOT)
    levels = json.loads(Path(args.saturation).read_text(encoding="utf-8"))["levels"]
    defect = np.load(args.defects)["defect_mask"].astype(bool)
    alignment = load_alignment(args.alignment) if Path(args.alignment).is_file() else {}
    blurred = set(config.frames.get("blurred", []))
    dim = set(config.frames.get("dim", []))
    patches: dict[str, list] = {}
    lin_path = Path(args.linearity) if args.linearity else Path()
    # Demo sets have no linearity.json; skip patches unless the file exists and is for this set.
    if lin_path.is_file():
        previous = json.loads(lin_path.read_text(encoding="utf-8"))
        if previous.get("set") in (None, config.name):
            patches = {
                name: [p["box"] for p in fitted] for name, fitted in previous["channels"].items()
            }

    # ---------------- primary role: ratio of sums; short frames from patches or eval fallback ----
    print(f"estimating on {args.role}...", flush=True)
    stack_a, rows_a, dropped_a = _load_role(config, args.role, blurred, alignment)
    nominal_a = np.array([row["nominal_t"] for row in rows_a])
    report = estimate_times_report(stack_a, nominal_a, levels, defect)
    ratio_s = report["estimated_s"]
    if args.short_times == "ratio":
        short_a = {}
        print(f"  --short-times ratio: frames < {SHORT_SPLIT_S:g} s keep the ratio-of-sums chain", flush=True)
    elif patches:
        short_a = short_times_from_patches(stack_a, ratio_s, patches, levels, defect)
    else:
        short_a = _short_from_eval(nominal_a, Path(args.eval_times))
        print(
            f"  no linearity patches; short stops (<{SHORT_SPLIT_S:g} s) from eval-set estimated times",
            flush=True,
        )
    final_s, table = _final_table(report["table"], short_a)
    for row in table:
        print(
            f"  {row['nominal_s']:8.5f}s  ratio {row['ratio_of_sums_s']:8.5f}s  final {row['final_s']:8.5f}s "
            f"({row['pct_vs_nominal']:+6.2f}% vs label, {row['pct_vs_power_of_two']:+6.2f}% vs 2^n)  "
            f"{row['source']}, {row['confidence']}"
        )

    lin_ratio = lin_final = None
    if patches:
        lin_ratio = linearity_patches(stack_a, ratio_s, patches, levels, defect)["diagnosis"]
        lin_final = linearity_patches(stack_a, final_s, patches, levels, defect)["diagnosis"]
        print(
            f"  linearity, ratio times: intercepts {lin_ratio['intercept_min']:.2f}..{lin_ratio['intercept_max']:.2f} DN, "
            f"{lin_ratio['n_intercepts_within_2se']}/{lin_ratio['n_intercepts']} within 2 SE"
        )
        print(
            f"  linearity, final times: intercepts {lin_final['intercept_min']:.2f}..{lin_final['intercept_max']:.2f} DN, "
            f"{lin_final['n_intercepts_within_2se']}/{lin_final['n_intercepts']} within 2 SE, shared rms {lin_final['shared_rms']:.4f}"
        )

    # ---------------- reference stacks (optional) ----------------
    by_nominal = {_key(n): i for i, n in enumerate(nominal_a)}
    anchor = int(report["anchor_index"])
    ref_rows = []
    if ref_roles:
        print("matching reference stacks...", flush=True)
        for role in ref_roles:
            if role not in config.frames:
                print(f"  skip {role}: not in set.yaml", flush=True)
                continue
            rows_r = [r for r in exif_table(frame_paths(config, role)) if r["file"] not in blurred | dim]
            if not rows_r:
                continue
            nom = float(rows_r[0]["nominal_t"])
            match = by_nominal.get(_key(nom), anchor)
            bridge = "same_nominal" if _key(nom) in by_nominal else f"via_{rows_a[anchor]['file']}"
            ratios = []
            for r in rows_r:
                frame = load_mosaic(r["path"])
                dx, dy = shifts_for([r["file"]], alignment)[0] if alignment else (0.0, 0.0)
                if np.hypot(dx, dy) >= SKIP_PX:
                    frame = warp_mosaic(frame, dx, dy)
                ratios.append(frame_ratio(stack_a[match], frame, levels, defect)["ratio"])
                del frame
            med = float(np.median(ratios))
            est_ref = float(ratio_s[match] * med)
            row = {
                "role": role,
                "nominal_s": nom,
                "bridge": bridge,
                "bracket_file": rows_a[match]["file"],
                "n_frames": len(rows_r),
                "median_ratio_to_bracket": med,
                "estimated_s": est_ref,
                "pct_vs_bracket_A_ratio_estimate": (
                    float(100 * (est_ref / ratio_s[match] - 1)) if bridge == "same_nominal" else None
                ),
                "pct_vs_power_of_two": float(100 * (est_ref / power_of_two_time(nom) - 1)),
                "jitter_frac": stack_jitter(ratios),
            }
            ref_rows.append(row)
            print(
                f"  {role}: est {est_ref:.5f}s ({row['pct_vs_power_of_two']:+.2f}% vs 2^n), "
                f"jitter {100 * row['jitter_frac']:.2f}%, n={len(rows_r)}, {bridge}"
            )

    files_a = [row["file"] for row in rows_a]
    del stack_a

    # ---------------- optional check role ----------------
    check_rows = []
    dropped_b: list[str] = []
    dim_b: list[str] = []
    merge_times = {args.role: [float(t) for t in final_s]}
    merged = list(table)
    clean: list[float] = []
    long_clean: list[float] = []
    if check_role:
        print(f"checking on {check_role}...", flush=True)
        stack_b, rows_b, dropped_b = _load_role(config, check_role, blurred, alignment)
        nominal_b = np.array([row["nominal_t"] for row in rows_b])
        report_b = estimate_times_report(stack_b, nominal_b, levels, defect)
        if patches:
            short_b = short_times_from_patches(stack_b, report_b["estimated_s"], patches, levels, defect)
        else:
            short_b = _short_from_eval(nominal_b, Path(args.eval_times))
        final_b, table_b = _final_table(report_b["table"], short_b)
        del stack_b
        merge_times[check_role] = [float(t) for t in final_b]
        by_b = {_key(row["nominal_s"]): row for row in table_b}
        dim_b = [row["file"] for row in rows_b if row["file"] in dim]
        for row_a in table:
            row_b = by_b.get(_key(row_a["nominal_s"]))
            if row_b is None:
                continue
            check_rows.append(
                {
                    "nominal_s": row_a["nominal_s"],
                    "final_A": row_a["final_s"],
                    "final_B": row_b["final_s"],
                    "source": row_a["source"],
                    "pct_B_vs_A": float(100 * (row_b["final_s"] / row_a["final_s"] - 1)),
                    "B_frame_dim": rows_b[
                        [_key(r["nominal_t"]) for r in rows_b].index(_key(row_a["nominal_s"]))
                    ]["file"]
                    in dim,
                }
            )
        for row_b in table_b:
            if _key(row_b["nominal_s"]) not in by_nominal:
                check_rows.append(
                    {
                        "nominal_s": row_b["nominal_s"],
                        "final_A": None,
                        "final_B": row_b["final_s"],
                        "source": row_b["source"],
                        "pct_B_vs_A": None,
                        "B_frame_dim": False,
                    }
                )
        for c in check_rows:
            pct = "—" if c["pct_B_vs_A"] is None else f"{c['pct_B_vs_A']:+.2f}%"
            print(
                f"  {c['nominal_s']:8.5f}s  B vs A {pct}  "
                f"({c['source']}{', B dim' if c['B_frame_dim'] else ''})"
            )
        filled = [row for row in table_b if _key(row["nominal_s"]) not in by_nominal]
        merged = sorted(
            table + [dict(row, source=row["source"] + " (from bracket B)") for row in filled],
            key=lambda r: r["nominal_s"],
        )
        clean = [c["pct_B_vs_A"] for c in check_rows if c["pct_B_vs_A"] is not None and not c["B_frame_dim"]]
        long_clean = [
            c["pct_B_vs_A"]
            for c in check_rows
            if c["pct_B_vs_A"] is not None and not c["B_frame_dim"] and c["nominal_s"] >= SHORT_SPLIT_S
        ]

    if args.short_times == "ratio":
        short_note = "also from the adjacent-pair ratio chain (--short-times ratio: effective exposures under drifting light)"
    elif patches:
        short_note = "from the even linearity patches"
    else:
        short_note = "from the eval-set estimated times for matching nominal stops (no linearity patches on this set)"
    payload = {
        "set": config.name,
        "role": args.role,
        "files": files_a,
        "dropped_blurred": dropped_a,
        "check_role": check_role or None,
        "check_dropped_blurred": dropped_b,
        "check_dim_frames": dim_b,
        "method": (
            f"Frames >= {SHORT_SPLIT_S:g} s: adjacent-pair ratio of sums on sites with "
            f"{report['lo_dn']:.0f} DN < value < {report['hi_fraction']:.2f}*S in both frames, outside the "
            "defect mask; channel ratios weighted by site count; chained and anchored at "
            f"{report['anchor_s']:g} s. Frames < {SHORT_SPLIT_S:g} s: {short_note}."
        ),
        "split_s": SHORT_SPLIT_S,
        "max_channel_spread_frac": report["max_channel_spread_frac"],
        "table": merged,
        "merge_times_s": merge_times,
        "pairs": report["pairs"],
        "bracket_B_check": check_rows,
        "B_vs_A_max_abs_pct_no_dips": max(map(abs, clean)) if clean else None,
        "B_vs_A_max_abs_pct_long_no_dips": max(map(abs, long_clean)) if long_clean else None,
        "reference_match": ref_rows,
        "linearity_with_ratio_times": _lin(lin_ratio) if lin_ratio else None,
        "linearity_with_final_times": _lin(lin_final) if lin_final else None,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return 0


def _short_from_eval(nominal: np.ndarray, eval_times_path: Path) -> dict[int, dict]:
    """Map short nominal stops to the eval set's final estimated times (by nearest label)."""
    out: dict[int, dict] = {}
    if not eval_times_path.is_file():
        for i, nom in enumerate(nominal):
            if float(nom) < SHORT_SPLIT_S:
                out[i] = {"time_s": None, "n_patches": 0, "spread_frac": None}
        return out
    table = json.loads(eval_times_path.read_text(encoding="utf-8")).get("table") or []
    by_nom = {_key(row["nominal_s"]): float(row["final_s"]) for row in table}
    for i, nom in enumerate(nominal):
        if float(nom) >= SHORT_SPLIT_S:
            continue
        t = by_nom.get(_key(nom))
        out[i] = {"time_s": t, "n_patches": 0, "spread_frac": None, "from_eval_set": True}
    return out


def _final_table(ratio_table: list[dict], short: dict[int, dict]) -> tuple[np.ndarray, list[dict]]:
    final, rows = [], []
    for row in ratio_table:
        i = row["index"]
        nom = row["nominal_s"]
        if i in short and short[i]["time_s"] is not None:
            src = "eval-set times" if short[i].get("from_eval_set") else "linearity patches"
            t, source, conf = short[i]["time_s"], src, "low"
            extra = {"n_patches": short[i]["n_patches"], "patch_spread_frac": short[i]["spread_frac"]}
        elif i in short:
            t, source, conf = power_of_two_time(nom), "power of two (no patch in range)", "low"
            extra = {"n_patches": 0, "patch_spread_frac": None}
        else:
            t, source, conf = row["estimated_s"], "ratio of sums", "high"
            extra = {}
        final.append(t)
        rows.append(
            {
                "nominal_s": nom,
                "ratio_of_sums_s": row["estimated_s"],
                "final_s": float(t),
                "source": source,
                "confidence": conf,
                "pct_vs_nominal": float(100 * (t / nom - 1)),
                "pct_vs_power_of_two": float(100 * (t / power_of_two_time(nom) - 1)),
                **extra,
            }
        )
    return np.array(final), rows


def _lin(diag: dict) -> dict:
    keep = ("intercept_min", "intercept_max", "n_intercepts_within_2se", "n_intercepts", "shared_rms",
            "within_rms", "within_dark_minus_bright", "shared_by_time")
    return {k: diag.get(k) for k in keep}


def _load_role(config, role: str, exclude: set[str], alignment: dict):
    stack, rows = load_bracket(config, role)
    keep = [i for i, row in enumerate(rows) if row["file"] not in exclude]
    dropped = [rows[i]["file"] for i in range(len(rows)) if i not in keep]
    stack = stack[keep]
    rows = [rows[i] for i in keep]
    if alignment and rows:
        stack = apply_shifts(stack, shifts_for([row["file"] for row in rows], alignment))
    return stack, rows, dropped


def _key(nominal: float) -> float:
    return round(float(nominal), 6)


if __name__ == "__main__":
    raise SystemExit(main())
