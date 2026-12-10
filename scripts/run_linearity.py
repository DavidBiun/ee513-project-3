"""Step 8, linearity: patch mean vs nominal shutter time on the night bracket.

Drops frames listed under ``blurred`` (a blurred mean is not the exposure).
Warps by the recorded alignment shifts first, so a patch does not slide off
its scene. Writes validation/linearity.json and two figures.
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

from hdr.align import apply_shifts, load_alignment, shifts_for  # noqa: E402
from hdr.config import load_set  # noqa: E402
from hdr.exposure import choose_patches, linearity_patches  # noqa: E402
from hdr.io import load_bracket  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", default="bracket_03_night_eval")
    parser.add_argument("--role", default="bracket_A")
    parser.add_argument("--n-patches", type=int, default=8)
    parser.add_argument("--patch", type=int, default=128, help="Mosaic patch size in pixels")
    parser.add_argument("--alignment", default=str(ROOT / "validation" / "alignment.json"))
    parser.add_argument("--saturation", default=str(ROOT / "validation" / "saturation.json"))
    parser.add_argument("--defects", default=str(ROOT / "validation" / "defect_mask.npz"))
    parser.add_argument("--out", default=str(ROOT / "validation"))
    args = parser.parse_args()

    config = load_set(args.set, root=ROOT)
    stack, rows = load_bracket(config, args.role)
    blurred = set(config.frames.get("blurred", []))
    keep = [i for i, row in enumerate(rows) if row["file"] not in blurred]
    dropped = [rows[i]["file"] for i in range(len(rows)) if i not in keep]
    stack = stack[keep]
    rows = [rows[i] for i in keep]
    times = np.array([row["nominal_t"] for row in rows])
    files = [row["file"] for row in rows]

    alignment_path = Path(args.alignment)
    if alignment_path.is_file():
        shifts = shifts_for(files, load_alignment(alignment_path))
        stack = apply_shifts(stack, shifts)
    else:
        shifts = [(0.0, 0.0)] * len(files)

    levels = json.loads(Path(args.saturation).read_text(encoding="utf-8"))["levels"]
    defect = np.load(args.defects)["defect_mask"].astype(bool)
    print(f"{args.role}: {len(files)} frames, dropped {dropped or 'none'}", flush=True)
    patches = choose_patches(stack, times, levels, defect, n_patches=args.n_patches, mosaic_size=args.patch)
    result = linearity_patches(stack, times, patches, levels, defect)
    corrected = _power_of_two(times)
    checked = linearity_patches(stack, corrected, patches, levels, defect)
    result["power_of_two"] = {
        "times": [float(t) for t in corrected],
        "note": (
            "Same patches, with 1/60, 1/30, 1/15, 15 and 30 s replaced by "
            "1/64, 1/32, 1/16, 16 and 32 s. A check of the shutter hypothesis, "
            "not the time estimate (that is the rest of Step 8)."
        ),
        "diagnosis": checked["diagnosis"],
        "intercepts": [
            {"channel": name, "box": patch["box"], "intercept": patch["intercept"], "se": patch["intercept_se"]}
            for name, fitted in checked["channels"].items()
            for patch in fitted
            if patch["intercept"] is not None
        ],
    }
    result["weighting"] = (
        "Both fits weighted by 1/(K*mean + read_var) (Project 1 noise model); "
        "standard errors scaled by the weighted scatter."
    )
    result["set"] = config.name
    result["role"] = args.role
    result["files"] = files
    result["nominal_t"] = [float(t) for t in times]
    result["dropped_blurred"] = dropped
    result["shifts"] = [{"file": name, "dx": float(dx), "dy": float(dy)} for name, (dx, dy) in zip(files, shifts)]
    _spans(result)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "linearity.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    _plot_means(result, out / "linearity_mean.png")
    _plot_residuals(result, checked, out / "linearity_residual.png")
    diagnosis = result["diagnosis"]
    print(
        f"intercepts {diagnosis['intercept_min']:.2f} to {diagnosis['intercept_max']:.2f} DN, "
        f"{diagnosis['n_intercepts_within_2se']}/{diagnosis['n_intercepts']} within 2 SE of 0"
    )
    print(
        f"fractional residual: shared rms {diagnosis['shared_rms']:.4f}, "
        f"within-time rms {diagnosis['within_rms']:.4f}, "
        f"level correlation {diagnosis['level_correlation']:.3f}, "
        f"dark-minus-bright {diagnosis['within_dark_minus_bright']:+.4f}"
    )
    alt = result["power_of_two"]["diagnosis"]
    print(
        f"power-of-two times: intercepts {alt['intercept_min']:.2f} to {alt['intercept_max']:.2f} DN, "
        f"{alt['n_intercepts_within_2se']}/{alt['n_intercepts']} within 2 SE, "
        f"shared rms {alt['shared_rms']:.4f}, within rms {alt['within_rms']:.4f}, "
        f"level correlation {alt['level_correlation']:.3f}, dark-minus-bright {alt['within_dark_minus_bright']:+.4f}"
    )
    for name, fitted in result["channels"].items():
        n_fit = sum(patch["n"] >= 3 for patch in fitted)
        span = result["radiance_span_stops"][name]
        print(f"  {name}: {n_fit} patches with a free fit, span {span:.2f} stops")
    print(f"wrote {out / 'linearity.json'}")
    return 0


def _power_of_two(times: np.ndarray) -> np.ndarray:
    """The power-of-two reading of Nikon's 1/60, 1/30, 1/15, 15 and 30 s labels."""
    pairs = ((1 / 60, 1 / 64), (1 / 30, 1 / 32), (1 / 15, 1 / 16), (15.0, 16.0), (30.0, 32.0))
    out = []
    for t in times:
        replacement = float(t)
        for nominal, actual in pairs:
            if abs(float(t) - nominal) <= 0.02 * nominal:
                replacement = actual
                break
        out.append(replacement)
    return np.array(out)


def _spans(result: dict) -> None:
    spans = {}
    for name, fitted in result["channels"].items():
        slopes = [patch["origin_slope"] for patch in fitted if patch["origin_slope"]]
        spans[name] = float(np.log2(max(slopes) / min(slopes))) if len(slopes) >= 2 else 0.0
    result["radiance_span_stops"] = spans


def _plot_means(result: dict, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=True)
    for ax, name in zip(axes.ravel(), ("R", "Gr", "Gb", "B")):
        for patch in result["channels"][name]:
            if patch["n"] < 2:
                continue
            t = np.array(patch["times"])
            y = np.array(patch["means"])
            ax.plot(t, y, "o", ms=3)
            tt = np.linspace(t.min(), t.max(), 50)
            ax.plot(tt, patch["origin_slope"] * tt, "-", lw=0.6, color="0.4")
        ax.set_title(name)
        ax.set_ylabel("patch mean (DN)")
        ax.grid(True, alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("nominal shutter time (s)")
    fig.suptitle(f"{result['set']} {result['role']}: mean vs time, line through the origin")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


CHANNEL_COLORS = {"R": "#d62728", "Gr": "#2ca02c", "Gb": "#17becf", "B": "#1f77b4"}


def _plot_residuals(result: dict, checked: dict, path: Path) -> None:
    """Fractional residuals vs time, nominal times (left) and the power-of-two check (right).

    Colors are channels. Filled markers: the patch's fit includes a 15 s or 30 s frame,
    which pins its slope; open markers: the patch clips before 15 s. The two groups sit
    at different levels on nominal times because of that anchor, not because of brightness.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    panels = (
        (axes[0], result["channels"], "nominal times"),
        (axes[1], checked["channels"], "1/60, 1/30, 1/15, 15, 30 s read as 1/64, 1/32, 1/16, 16, 32 s"),
    )
    nominal = {name: [patch["times"] for patch in fitted] for name, fitted in result["channels"].items()}
    for ax, channels, title in panels:
        for name in ("R", "Gr", "Gb", "B"):
            for index, patch in enumerate(channels[name]):
                if patch["n"] < 2:
                    continue
                long_anchor = max(nominal[name][index]) >= 15.0
                ax.semilogx(
                    nominal[name][index],
                    patch["fractional_residual"],
                    "o",
                    ms=4,
                    alpha=0.75,
                    color=CHANNEL_COLORS[name],
                    markerfacecolor=CHANNEL_COLORS[name] if long_anchor else "none",
                )
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xlabel("nominal shutter time (s)")
        ax.set_title(title, fontsize=9)
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("fractional residual of the weighted origin fit")
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], marker="o", ls="", color=c, label=n) for n, c in CHANNEL_COLORS.items()]
    handles += [
        Line2D([], [], marker="o", ls="", color="0.3", label="fit includes 15 or 30 s"),
        Line2D([], [], marker="o", ls="", color="0.3", markerfacecolor="none", label="clips before 15 s"),
    ]
    axes[1].legend(handles=handles, frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(f"{result['set']} {result['role']}: shared across patches = shutter time; spread by brightness = nonlinearity", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
