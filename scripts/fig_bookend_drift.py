"""Step 8: bookend-drift plot for every captured set.

Loads the 1 s bookends, measures each frame's mean over one common mask (sites below
0.7*S in every bookend of the set), and plots the ratio to a reference bookend against clock time. Night
sets use the median bookend as the reference (so a warm-up frame shows as a
dip); the day set uses the first bookend (so the rainy-light curve starts at 1).

Writes ``validation/bookend_drift.json`` and ``validation/bookend_drift.png``.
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

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from hdr.config import load_set  # noqa: E402
from hdr.exposure import bookend_drift, bookend_ratios  # noqa: E402
from hdr.io import load_bracket  # noqa: E402

_SETS = (
    ("bracket_03_night_eval", "median", "Night eval (lamps)"),
    ("bracket_02_night", "median", "Night demo (lamps)"),
    ("bracket_01_cloudy_day", "first", "Day (rainy window)"),
)

_CLOCK = re.compile(
    r"\|\s*DSC_\d+\s*\|\s*(?P<file>\S+\.NEF)\s*\|[^|]*\|[^|]*\|\s*(?P<clock>\d{1,2}:\d{2}:\d{2})"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sets", nargs="*", default=[name for name, _, _ in _SETS])
    parser.add_argument("--saturation", default=str(ROOT / "validation" / "saturation.json"))
    parser.add_argument("--defects", default=str(ROOT / "validation" / "defect_mask.npz"))
    parser.add_argument("--out", default=str(ROOT / "validation"))
    args = parser.parse_args()

    levels = json.loads(Path(args.saturation).read_text(encoding="utf-8"))["levels"]
    defect = np.load(args.defects)["defect_mask"].astype(bool)
    meta = {name: (ref, label) for name, ref, label in _SETS}

    reports = {}
    for name in args.sets:
        reference, label = meta.get(name, ("median", name))
        print(f"bookends: {name} (ref={reference})...", flush=True)
        config = load_set(name, root=ROOT)
        stack, rows = load_bracket(config, "bookend")
        clocks = _clocks(config.folder_path / "capture_log.md", [row["file"] for row in rows])
        measured = bookend_ratios(stack, levels, defect, reference=reference)
        first_last = bookend_drift(stack[0], stack[-1], levels, defect)
        minutes = _minutes_from_start(clocks)
        report = {
            "set": name,
            "label": label,
            "reference": reference,
            "files": [row["file"] for row in rows],
            "clock_times": clocks,
            "minutes_from_start": minutes,
            "levels_dn": measured["levels_dn"],
            "ratios": measured["ratios"],
            "drift": measured["drift"],
            "max_abs_drift": measured["max_abs_drift"],
            "first_to_last_drift": first_last,
            "reference_dn": measured["reference_dn"],
            "n_mask_sites": measured["n_mask_sites"],
            "mask_fraction": measured["mask_fraction"],
            "mask": "one common mask: sites below 0.7*S in every bookend of the set, outside the defect mask",
        }
        reports[name] = report
        for file, clock, ratio, drift in zip(
            report["files"], clocks, measured["ratios"], measured["drift"]
        ):
            print(f"  {file}: {clock}  ratio={ratio:.4f}  drift={100*drift:+.2f}%")
        print(
            f"  max |drift|={100*measured['max_abs_drift']:.2f}%, "
            f"first→last={100*first_last:+.2f}%"
        )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "bookend_drift.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    _plot(reports, out / "bookend_drift.png")
    print(f"wrote {out / 'bookend_drift.json'} and {out / 'bookend_drift.png'}")
    return 0


def _clocks(log_path: Path, files: list[str]) -> list[str | None]:
    by_file = {}
    if log_path.is_file():
        for match in _CLOCK.finditer(log_path.read_text(encoding="utf-8")):
            by_file[match.group("file")] = match.group("clock")
    return [by_file.get(name) for name in files]


def _minutes_from_start(clocks: list[str | None]) -> list[float | None]:
    parsed = []
    for clock in clocks:
        if clock is None:
            parsed.append(None)
            continue
        parsed.append(datetime.strptime(clock, "%H:%M:%S"))
    start = next((t for t in parsed if t is not None), None)
    if start is None:
        return [None] * len(clocks)
    out = []
    for t in parsed:
        out.append(None if t is None else (t - start).total_seconds() / 60.0)
    return out


def _plot(reports: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, len(reports), figsize=(4.2 * len(reports), 3.6), sharey=True)
    if len(reports) == 1:
        axes = [axes]
    for ax, (name, report) in zip(axes, reports.items()):
        minutes = report["minutes_from_start"]
        ratios = report["ratios"]
        if all(m is not None for m in minutes):
            x = minutes
            xlabel = "minutes from first bookend"
        else:
            x = list(range(1, len(ratios) + 1))
            xlabel = "bookend index"
        ax.axhline(1.0, color="0.5", lw=0.8)
        ax.axhline(0.995, color="0.7", ls="--", lw=0.6)
        ax.axhline(1.005, color="0.7", ls="--", lw=0.6)
        ax.plot(x, ratios, "o-", ms=6)
        for xi, yi, drift in zip(x, ratios, report["drift"]):
            ax.annotate(
                f"{100*drift:+.1f}%",
                (xi, yi),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=8,
            )
        ax.set_title(report["label"])
        ax.set_xlabel(xlabel)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0.78, 1.06)
    axes[0].set_ylabel("bookend level / reference")
    fig.suptitle("Bookend drift (1 s frames; dashed = ±0.5%)", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
