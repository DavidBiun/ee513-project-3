"""Report figure: measured temporal noise vs Project 1's noise model.

For each reference stack, the frame-to-frame variance of every bin of signal level is
divided by the variance Project 1's model predicts, K*mu + sigma_r^2 (the model the
merge weights use; no extra terms). A ratio of 1 means the model is right.

The 1/4 s and 4 s stacks are the ones the noise fit uses; the 30 s stack is drawn faint
as a diagnostic. Green planes are drawn hollow, red and blue filled. Only bins inside the fit range of each stack (``used`` in
``noise_model.json``) are drawn. Reads ``validation/noise_model.json``; writes
``validation/noise_ratio.png``.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
K, SR2, K_SPREAD = 0.4423, 1.01, 0.03
STYLE = {
    "ref_1_4s": ("1/4 s stack (19 frames)", "C0", 0.85, 16),
    "ref_4s": ("4 s stack (16 frames)", "C1", 0.85, 16),
    "ref_30s": ("30 s stack (17 frames), diagnostic", "0.55", 0.45, 10),
}


def main() -> int:
    d = json.loads((ROOT / "validation" / "noise_model.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    band = K_SPREAD / K
    ax.axhspan(1 - band, 1 + band, color="0.88", zorder=0, label=f"Project 1 uncertainty (K ± {K_SPREAD})")
    ax.axhline(1.0, color="k", lw=1.0)
    for s in d["stacks"]:
        if s["role"] not in STYLE or s.get("error"):
            continue
        label, color, alpha, size = STYLE[s["role"]]
        b = s["all_bins"]
        mu = np.asarray(b["mu"], dtype=float)
        var = np.asarray(b["var"], dtype=float)
        used = np.asarray(b["used"], dtype=bool)
        ratio = var / (K * mu + SR2)
        green = np.isin(np.asarray(b["channel"]), ["Gr", "Gb"])
        rb = used & ~green
        gg = used & green
        ax.scatter(mu[rb], ratio[rb], s=size, color=color, alpha=alpha, label=label, edgecolors="none")
        ax.scatter(mu[gg], ratio[gg], s=size, facecolors="none", edgecolors=color, alpha=alpha, linewidths=0.9)
    ax.set_xscale("log")
    ax.set_ylim(0.6, 2.0)
    ax.set_xlabel("signal level, mean over the stack (DN)")
    ax.set_ylabel("measured / predicted noise variance")
    ax.set_title("Noise between frames of a tripod stack vs Project 1's model", fontsize=10)
    ax.scatter([], [], s=16, facecolors="none", edgecolors="0.3", label="hollow: green planes; filled: red and blue")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    out = ROOT / "validation" / "noise_ratio.png"
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
