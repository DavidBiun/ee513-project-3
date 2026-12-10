"""Day set: do the estimated effective exposures follow the measured light drift?

Under drifting daylight the adjacent-pair ratio chain (``run_shutter_times.py
--short-times ratio``) gives each frame's *effective* exposure: shutter time × light
level, relative to the 1 s anchor frame. Dividing by the shutter time measured under
steady lamps (the evaluation set's ``shutter_times.json``) leaves the light level each
frame saw. The 1 s bookends measure the same light level independently, at four times.
This script compares the two: each bracket frame's implied light level against the
bookend levels interpolated linearly to the middle of its exposure (clock times from the
capture log).

Agreement to a few percent supports the effective-exposure correction; a frame far off
marks where the light changed faster than the bookends sample, or not uniformly.

Writes ``validation/day_drift_check.json`` and ``validation/day_drift_check.png``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SET = "bracket_01_cloudy_day"
ROLE = "bracket_full"
ANCHOR = "bookend3_t01000ms_1s_DSC_0020.NEF"
# Regions for the non-uniform drift test (mosaic rows, cols): the window (daylight) and the
# room to its left (lamps plus some daylight).
REGIONS = {"window": (900, 3500, 2600, 5800), "interior": (1000, 0, 3600, 3200)}


def region_levels(config, files: list[str]) -> dict:
    """Bookend means per region, on sites in 200 DN < x < 0.7·S in every bookend."""
    from hdr.io import load_mosaic  # noqa: PLC0415

    folder = ROOT / config.folder if not Path(config.folder).is_absolute() else Path(config.folder)
    ms = [load_mosaic(folder / f) for f in files]
    ok = np.ones(ms[0].shape, dtype=bool)
    for m in ms:
        ok &= (m > 200) & (m < 0.7 * 16199)
    out = {}
    for name, (y0, x0, y1, x1) in REGIONS.items():
        reg = np.zeros_like(ok)
        reg[y0:y1, x0:x1] = True
        sel = ok & reg
        out[name] = {"box": [y0, x0, y1, x1], "n_sites": int(sel.sum()),
                     "levels": [float(m[sel].mean()) for m in ms]}
    return out


def _key(t: float) -> float:
    return round(float(t), 6)


def clock_times(log_path: Path) -> dict[str, datetime]:
    """File name → clock time from the capture log's frame table."""
    out = {}
    pat = re.compile(r"\|\s*DSC_\d+\s*\|\s*(\S+\.NEF)\s*\|.*\|\s*(\d{1,2}:\d{2}:\d{2})\s*\|\s*$")
    for line in log_path.read_text(encoding="utf-8").splitlines():
        m = pat.match(line.strip())
        if m:
            out[m.group(1)] = datetime.strptime(m.group(2), "%H:%M:%S")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--times", default=str(ROOT / "validation" / f"shutter_times_{SET}.json"))
    parser.add_argument("--night-times", default=str(ROOT / "validation" / "shutter_times.json"))
    parser.add_argument("--drift", default=str(ROOT / "validation" / "bookend_drift.json"))
    parser.add_argument("--log", default=str(ROOT / "images" / SET / "capture_log.md"))
    parser.add_argument("--out", default=str(ROOT / "validation"))
    args = parser.parse_args()

    day = json.loads(Path(args.times).read_text(encoding="utf-8"))
    if day.get("set") != SET or day.get("role") != ROLE:
        raise SystemExit(f"{args.times} is not {SET}/{ROLE}")
    if "ratio chain" not in day.get("method", ""):
        print("warning: day times were not made with --short-times ratio; short frames may ignore the drift")
    night = json.loads(Path(args.night_times).read_text(encoding="utf-8"))
    night_by_nom = {_key(r["nominal_s"]): float(r["final_s"]) for r in night["table"]}
    drift = json.loads(Path(args.drift).read_text(encoding="utf-8"))[SET]
    clocks = clock_times(Path(args.log))

    # Bookend light levels, renormalised to the anchor (bookend 3 = 1).
    b_files = drift["files"]
    b_levels = np.asarray(drift["ratios"], dtype=np.float64)
    b_levels = b_levels / b_levels[b_files.index(ANCHOR)]
    t0 = min(clocks[f] for f in b_files)
    b_t = np.array([(clocks[f] - t0).total_seconds() + 0.5 for f in b_files])  # mid of a 1 s exposure

    from hdr.config import load_set  # noqa: PLC0415

    regions = region_levels(load_set(SET, root=ROOT), b_files)
    i3 = b_files.index(ANCHOR)
    for name, reg in regions.items():
        reg["levels_vs_bookend3"] = [lv / reg["levels"][i3] for lv in reg["levels"]]
        print(f"  {name}: bookend light vs bookend 3 = "
              + ", ".join(f"{v:.3f}" for v in reg["levels_vs_bookend3"]))

    rows = []
    for row, f in zip(day["table"], day["files"]):
        nom = float(row["nominal_s"])
        eff = float(row["final_s"])
        shutter = night_by_nom.get(_key(nom))
        if shutter is None or f not in clocks:
            continue
        mid = (clocks[f] - t0).total_seconds() + shutter / 2.0
        light_measured = eff / shutter
        light_bookends = float(np.interp(mid, b_t, b_levels))
        rows.append({
            "file": f,
            "nominal_s": nom,
            "night_shutter_s": shutter,
            "effective_s": eff,
            "mid_exposure_s_from_start": mid,
            "light_from_ratio_chain": light_measured,
            "light_from_bookends": light_bookends,
            "pct_diff": 100.0 * (light_measured / light_bookends - 1.0),
            "source": row.get("source"),
        })

    diffs = np.array([r["pct_diff"] for r in rows])
    not_anchor = np.array([r["file"] != ANCHOR for r in rows])
    summary = {
        "n_frames": int(not_anchor.sum()),
        "median_abs_pct": float(np.median(np.abs(diffs[not_anchor]))) if not_anchor.any() else None,
        "max_abs_pct": float(np.max(np.abs(diffs[not_anchor]))) if not_anchor.any() else None,
        "rms_pct": float(np.sqrt(np.mean(diffs[not_anchor] ** 2))) if not_anchor.any() else None,
        "bookend_light_range": [float(b_levels.min()), float(b_levels.max())],
    }
    payload = {
        "set": SET,
        "role": ROLE,
        "anchor": ANCHOR,
        "method": (
            "light_from_ratio_chain = effective exposure (adjacent-pair ratio chain, anchored at the 1 s "
            "bookend 3) / shutter time measured under steady lamps (eval set). light_from_bookends = bookend "
            "levels (common-mask means, bookend_drift.json) renormalised to bookend 3, interpolated linearly "
            "to each frame's mid-exposure clock time (capture log). Bookends sample the light only four times, "
            "so a fast change between them shows up as a difference here."
        ),
        "summary": summary,
        "regions": regions,
        "region_note": (
            "Window (daylight) and interior (lamps + some daylight) drift differently between bookends, "
            "so one effective exposure per frame cannot be right for both: the ratio chain is a site-weighted "
            "mix of the two, and so is the whole-frame bookend level."
        ),
        "frames": rows,
    }

    out = Path(args.out)
    (out / "day_drift_check.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    tt = np.linspace(b_t.min(), max(b_t.max(), max(r["mid_exposure_s_from_start"] for r in rows)), 200)
    ax.plot(b_t / 60, b_levels, "ks", ms=7, label="1 s bookends")
    ax.plot(tt / 60, np.interp(tt, b_t, b_levels), "k--", lw=1, label="bookends, interpolated")
    sc = ax.scatter([r["mid_exposure_s_from_start"] / 60 for r in rows],
                    [r["light_from_ratio_chain"] for r in rows],
                    c=np.log2([r["nominal_s"] for r in rows]), cmap="viridis", s=36, zorder=3,
                    label="bracket frames (effective / night shutter time)")
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("log2 shutter time (s)")
    ax.set_xlabel("minutes from the first bookend")
    ax.set_ylabel("light level (bookend 3 = 1)")
    ax.set_title("Light level: ratio chain vs bookends", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.axhline(0, color="k", lw=0.8)
    ax.plot([r["nominal_s"] for r in rows], diffs, "o-", color="C3")
    ax.set_xscale("log")
    ax.set_xlabel("shutter time (s)")
    ax.set_ylabel("ratio chain − bookends (%)")
    ax.set_title(f"Difference (median |Δ| {summary['median_abs_pct']:.1f} %)", fontsize=9)
    ax.grid(True, which="both", alpha=0.3)
    fig.suptitle(f"{SET}: effective exposures vs measured light drift", y=1.02)
    fig.tight_layout()
    fig.savefig(out / "day_drift_check.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    for r in rows:
        print(f"  {r['nominal_s']:8.4f} s  t={r['mid_exposure_s_from_start']:6.1f} s  "
              f"chain {r['light_from_ratio_chain']:.3f}  bookends {r['light_from_bookends']:.3f}  "
              f"{r['pct_diff']:+6.2f} %")
    print(f"median |Δ| {summary['median_abs_pct']:.2f} %, max {summary['max_abs_pct']:.2f} %")
    print(f"wrote {out / 'day_drift_check.json'} and day_drift_check.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
