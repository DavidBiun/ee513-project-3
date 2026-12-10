"""Report figure: the same linearity data fitted with three sets of exposure times.

Each patch's mean is fitted with a line through the origin against the exposure times;
the plot shows how far each point falls from its line, in percent. The data are the
same in all three panels; only the times used in the fit change:

1. the labelled (EXIF) times;
2. the labels read as powers of two (1/60 → 1/64, 15 → 16, 30 → 32 s, ...);
3. the times estimated from the frames (Section 4, ``shutter_times.json``).

Points are coloured by the patch's brightness. A deviation shared by every patch at one
time (all colours together) means the time is wrong; colours sorting vertically would
mean the sensor response depends on brightness. The black line is the median over
patches at each time (the shared part).

Writes ``validation/linearity_times.png``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

from hdr.exposure import _fit_patch  # noqa: E402

POW2 = {1 / 60: 1 / 64, 1 / 30: 1 / 32, 1 / 15: 1 / 16, 15.0: 16.0, 30.0: 32.0}


def _key(t: float) -> float:
    return round(float(t), 6)


def main() -> int:
    lin = json.loads((ROOT / "validation" / "linearity.json").read_text(encoding="utf-8"))
    st = json.loads((ROOT / "validation" / "shutter_times.json").read_text(encoding="utf-8"))
    est = {_key(r["nominal_s"]): float(r["final_s"]) for r in st["table"]}
    pow2 = {_key(k): v for k, v in POW2.items()}

    mappings = (
        ("labelled (EXIF) times", lambda t: t),
        ("labels read as powers of two", lambda t: pow2.get(_key(t), t)),
        ("times estimated from the frames (Section 4)", lambda t: est[_key(t)]),
    )

    patches = [p for ch in lin["channels"].values() for p in ch if p.get("n", 0) >= 2]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=True)
    norm = None
    for ax, (title, fmap) in zip(axes, mappings):
        xs, ys, cs = [], [], []
        per_time: dict[float, list[float]] = {}
        for p in patches:
            nominal = np.asarray(p["times"], dtype=np.float64)
            times = np.array([fmap(t) for t in nominal])
            rec = _fit_patch(p["box"], times, np.asarray(p["means"], dtype=np.float64), p["saturation"])
            res = 100.0 * np.asarray(rec["fractional_residual"])
            for t, r in zip(nominal, res):
                xs.append(t)
                ys.append(r)
                cs.append(rec["origin_slope"])
                per_time.setdefault(_key(t), []).append(r)
        if norm is None:
            norm = LogNorm(vmin=min(cs), vmax=max(cs))
        jitter = np.exp(np.random.default_rng(0).uniform(-0.06, 0.06, len(xs)))
        sc = ax.scatter(np.array(xs) * jitter, ys, c=cs, cmap="viridis", norm=norm, s=14, alpha=0.85)
        tt = sorted(per_time)
        ax.plot(tt, [np.median(per_time[t]) for t in tt], "k-", lw=1.6, label="median over patches")
        shared = np.sqrt(np.mean([np.median(per_time[t]) ** 2 for t in tt]))
        ax.axhline(0, color="0.4", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("exposure setting (s)")
        ax.set_title(f"{title}\nshared part: {shared:.1f} % rms", fontsize=9.5)
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("distance from the line through the origin (%)")
    axes[0].legend(fontsize=8, loc="lower right")
    cb = fig.colorbar(sc, ax=axes, fraction=0.025, pad=0.01)
    cb.set_label("patch brightness (DN/s)")
    fig.suptitle("Bracket A, 32 patches: same data, three sets of exposure times", y=1.03, fontsize=11)
    out = ROOT / "validation" / "linearity_times.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
