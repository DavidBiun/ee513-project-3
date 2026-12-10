"""Paired per-patch comparison of merge methods (Step 13b, Part B).

Pre-registered reading for M3 − M1 on bracket B:
- If the 95% CI of mean δ contains 0, report a tie (as predicted: median sitewise
  predicted SNR ratio M3/M1 ≈ 1 at these radiances). The CI is the size of any
  difference these data could have hidden.
- If the CI excludes 0 in M3's favour, report the size and whether it matches the
  predicted ratio.
- If it excludes 0 in M1's favour, that contradicts the model: inspect bias vs
  scatter and which patches drive it before writing anything.

Reads ``validation/eval.json`` (needs ``per_patch`` from ``run_eval.py``).
Writes ``validation/paired_eval.json`` and ``validation/paired_eval.png``.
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
from scipy import stats  # noqa: E402

# Pairs: (X, Y) → δ = e_X − e_Y in percentage points; negative favours X.
PAIRS = (
    ("M3", "M1"),
    ("M3", "M3j"),
    ("M3e", "M3"),
    ("M1", "B3"),
    ("M3", "B1"),
)

# Student-t critical value for 95% CI, df = 13 (n = 14).
T_975_13 = 2.160


def paired_delta(ex: np.ndarray, ey: np.ndarray) -> dict:
    """Paired difference δ = 100·(e_x − e_y) in percentage points."""
    ok = np.isfinite(ex) & np.isfinite(ey)
    dx = 100.0 * (ex[ok] - ey[ok])
    n = int(dx.size)
    if n < 2:
        return {
            "mean": float("nan"),
            "se": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "n": n,
            "n_negative": 0,
            "wilcoxon_p": float("nan"),
            "deltas_pp": [],
        }
    mean = float(np.mean(dx))
    se = float(np.std(dx, ddof=1) / np.sqrt(n))
    tcrit = float(stats.t.ppf(0.975, n - 1)) if n != 14 else T_975_13
    # Wilcoxon needs non-zero differences; zero diffs are dropped by default.
    if np.allclose(dx, 0.0):
        p = 1.0
    else:
        p = float(stats.wilcoxon(dx, alternative="two-sided").pvalue)
    return {
        "mean": mean,
        "se": se,
        "ci_low": mean - tcrit * se,
        "ci_high": mean + tcrit * se,
        "n": n,
        "n_negative": int(np.sum(dx < 0)),
        "wilcoxon_p": p,
        "deltas_pp": [float(v) for v in dx],
    }


def _rows(bracket: dict, method: str) -> list[dict]:
    pp = bracket.get("per_patch") or {}
    if method not in pp:
        raise KeyError(
            f"eval.json is missing per_patch[{method!r}]; re-run scripts/run_eval.py"
        )
    return pp[method]


def compare_bracket(bracket: dict) -> dict:
    out: dict = {"pairs": {}, "bias_scatter": {}, "ratio_m3_over_m1": {}}
    for x, y in PAIRS:
        rx, ry = _rows(bracket, x), _rows(bracket, y)
        assert [r["box"] for r in rx] == [r["box"] for r in ry]
        ex = np.array([r["e"] for r in rx], dtype=np.float64)
        ey = np.array([r["e"] for r in ry], dtype=np.float64)
        key = f"{x}_minus_{y}"
        out["pairs"][key] = paired_delta(ex, ey)
        if (x, y) == ("M3", "M1"):
            # |bias|: a signed difference only says which way M3 shifts, not which is better.
            bx = np.abs(np.array([r["bias"] for r in rx], dtype=np.float64))
            by = np.abs(np.array([r["bias"] for r in ry], dtype=np.float64))
            sx = np.array([r["scatter"] for r in rx], dtype=np.float64)
            sy = np.array([r["scatter"] for r in ry], dtype=np.float64)
            out["bias_scatter"] = {
                "abs_bias": paired_delta(bx, by),
                "signed_bias_shift": paired_delta(
                    np.array([r["bias"] for r in rx], dtype=np.float64),
                    np.array([r["bias"] for r in ry], dtype=np.float64),
                ),
                "scatter": paired_delta(sx, sy),
            }
            ratio = np.where(ey > 0, ex / ey, np.nan)
            ok = np.isfinite(ratio)
            out["ratio_m3_over_m1"] = {
                "median": float(np.median(ratio[ok])),
                "iqr": [
                    float(np.percentile(ratio[ok], 25)),
                    float(np.percentile(ratio[ok], 75)),
                ],
                "n": int(ok.sum()),
            }
    return out


def _reading(m3_m1: dict) -> str:
    lo, hi = m3_m1["ci_low"], m3_m1["ci_high"]
    mean = m3_m1["mean"]
    if lo <= 0.0 <= hi:
        return (
            f"tie, as predicted: 95% CI [{lo:.4f}, {hi:.4f}] pp contains 0 "
            f"(mean {mean:.4f} ± {m3_m1['se']:.4f} pp); median sitewise M3/M1 SNR ≈ 1"
        )
    if hi < 0.0:
        return (
            f"M3 lower e(p): mean {mean:.4f} pp, 95% CI [{lo:.4f}, {hi:.4f}] pp "
            "(excludes 0 in M3's favour)"
        )
    return (
        f"M1 lower e(p): mean {mean:.4f} pp, 95% CI [{lo:.4f}, {hi:.4f}] pp "
        "(excludes 0 in M1's favour — check bias vs scatter)"
    )


def _plot(eval_doc: dict, paired: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4), gridspec_kw={"width_ratios": [1.0, 1.1, 0.8]})
    ax = axes[0]
    b = eval_doc["bracket_B"]
    m1 = _rows(b, "M1")
    m3 = _rows(b, "M3")
    roles = {tuple(r["box"]): next(
        (p["role"] for p in eval_doc["patches"] if p["box"] == r["box"]), "ref_4s"
    ) for r in m1}
    for r1, r3 in zip(m1, m3):
        e1, e3 = 100.0 * r1["e"], 100.0 * r3["e"]
        role = roles.get(tuple(r1["box"]), "ref_4s")
        color = "C0" if role == "ref_4s" else "C3"
        ax.plot([0, 1], [e1, e3], "-", color=color, alpha=0.7, lw=1)
        ax.plot(0, e1, "o", color=color, ms=4)
        ax.plot(1, e3, "o", color=color, ms=4)
    ax.set_xticks([0, 1], ["M1", "M3"])
    ax.set_ylabel("e(p) (%)")
    ax.set_title("Bracket B: per-patch e(p), M1 → M3", fontsize=9)
    ax.plot([], [], "o-", color="C0", label="ref_4s")
    ax.plot([], [], "o-", color="C3", label="ref_30s")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    groups = (
        (axes[1], [("M3", "M1"), ("M3", "M3j"), ("M1", "B3")], "Small effects: paired Δe ± 95% CI"),
        (axes[2], [("M3e", "M3"), ("M3", "B1")], "Large effects"),
    )
    for ax, pairs, title in groups:
        pair_keys = [f"{x}_minus_{y}" for x, y in pairs]
        labels = [f"{x}−{y}" for x, y in pairs]
        x = np.arange(len(pair_keys))
        for bracket, marker, fill in (("bracket_B", "o", True), ("bracket_A", "s", False)):
            means = [paired[bracket]["pairs"][k]["mean"] for k in pair_keys]
            lo = [paired[bracket]["pairs"][k]["ci_low"] for k in pair_keys]
            hi = [paired[bracket]["pairs"][k]["ci_high"] for k in pair_keys]
            yerr = np.vstack([np.array(means) - np.array(lo), np.array(hi) - np.array(means)])
            offset = -0.12 if bracket == "bracket_B" else 0.12
            ax.errorbar(
                x + offset, means, yerr=yerr, fmt=marker, color="C0", ecolor="C0",
                markerfacecolor="C0" if fill else "white", markeredgecolor="C0",
                ms=6, capsize=3, label=bracket.replace("bracket_", ""),
            )
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x, labels, rotation=20, ha="right")
        ax.set_ylabel("paired Δe (pp)")
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
    fig.suptitle("Step 13b: paired per-patch comparison", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", default="bracket_03_night_eval")
    parser.add_argument("--eval", default=str(ROOT / "validation" / "eval.json"))
    parser.add_argument("--out", default=str(ROOT / "validation"))
    args = parser.parse_args()

    eval_doc = json.loads(Path(args.eval).read_text(encoding="utf-8"))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    paired = {
        "set": args.set,
        "note": (
            "δ = e_X − e_Y in percentage points on the same patches; negative favours X. "
            "SE = sd(δ)/sqrt(n); 95% CI uses Student-t. bias_scatter compares |bias| and scatter "
            "(negative favours M3); signed_bias_shift is only the direction of M3's shift. "
            "Wilcoxon drops zero differences (M3−M3j is exactly 0 on patches with no clipped block)."
        ),
        "bracket_B": compare_bracket(eval_doc["bracket_B"]),
        "bracket_A": compare_bracket(eval_doc["bracket_A"]),
    }
    m3_m1 = paired["bracket_B"]["pairs"]["M3_minus_M1"]
    paired["reading_m3_minus_m1"] = _reading(m3_m1)
    print(paired["reading_m3_minus_m1"])
    for key, row in paired["bracket_B"]["pairs"].items():
        print(
            f"  B {key}: {row['mean']:+.4f} ± {row['se']:.4f} pp "
            f"CI [{row['ci_low']:+.4f}, {row['ci_high']:+.4f}] "
            f"n_neg={row['n_negative']}/{row['n']} W p={row['wilcoxon_p']:.3g}"
        )

    fig_path = out_dir / "paired_eval.png"
    _plot(eval_doc, paired, fig_path)
    paired["fig"] = str(fig_path.relative_to(ROOT)).replace("\\", "/")

    json_path = out_dir / "paired_eval.json"
    # Drop large per-patch delta lists from the committed JSON? Keep them — useful, small.
    json_path.write_text(json.dumps(paired, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {json_path} and {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
