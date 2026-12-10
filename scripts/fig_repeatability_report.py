"""Report figure: A-B repeatability, measured vs predicted, and where the excess comes from.

Left: SNR of one bracket's merge (M3) and of a single 1 s frame (B1), measured from the
difference of independent merges of brackets A and B, against the noise-model
prediction; the dotted line adds the fitted excess a + (c*Phi)^2 to the prediction.
Right: the same test on single frames of A and B at one exposure (warped), as measured
over predicted variance: the excess grows with exposure time.

Reads ``validation/repeatability.json``; writes ``validation/repeatability_report.png``.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _arr(bins, key):
    return np.array([b[key] for b in bins], dtype=np.float64)


def main() -> int:
    d = json.loads((ROOT / "validation" / "repeatability.json").read_text(encoding="utf-8"))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.0, 4.0))

    m3 = d["methods"]["M3"]
    phi = _arr(m3["bins"], "phi")
    ax.plot(phi, _arr(m3["bins"], "snr_pred"), "-", color="C3", lw=1.5, label="M3 predicted")
    ex = m3["excess"]
    var_ex = _arr(m3["bins"], "var_pred") / 2.0 + ex["a_dn2_per_s2"] + (ex["c_frac"] * phi) ** 2
    ax.plot(phi, phi / np.sqrt(var_ex), ":", color="C3", lw=1.5,
            label=f"M3 predicted + {100 * ex['c_frac']:.2f} % of signal")
    ax.plot(phi, _arr(m3["bins"], "snr_meas"), "o", color="C3", ms=6, label="M3 measured")
    b1 = d["methods"]["B1"]
    ax.plot(_arr(b1["bins"], "phi"), _arr(b1["bins"], "snr_pred"), "-", color="0.45", lw=1.5,
            label="1 s frame predicted")
    ax.plot(_arr(b1["bins"], "phi"), _arr(b1["bins"], "snr_meas"), "s", color="0.45", ms=5,
            label="1 s frame measured")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("radiance (DN/s)")
    ax.set_ylabel("SNR of one bracket")
    ax.set_title("Merge vs single frame, from the difference of brackets A and B", fontsize=9.5)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper left")

    colors = {1.0: "0.45", 4.0: "C0", 15.0: "C1", 30.0: "C3"}
    for pr in d["frame_pairs"]:
        if not pr["warped"]:
            continue
        t = float(pr["nominal_s"])
        c = pr["excess"].get("c_frac") or 0.0
        bins = pr["bins"]
        bx.plot(_arr(bins, "phi"), _arr(bins, "ratio"), "o-", color=colors[t], ms=4, lw=1.2,
                label=f"{t:g} s pair: excess {100 * c:.1f} % of signal")
    bx.axhline(1.0, color="k", lw=1.0)
    bx.set_xscale("log")
    bx.set_yscale("log")
    bx.set_yticks([0.8, 1, 2, 5, 10])
    bx.set_yticklabels(["0.8", "1", "2", "5", "10"])
    bx.set_xlabel("radiance (DN/s)")
    bx.set_ylabel("measured / predicted variance")
    bx.set_title("Single frames of A and B at the same exposure", fontsize=9.5)
    bx.grid(True, which="both", alpha=0.3)
    bx.legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    out = ROOT / "validation" / "repeatability_report.png"
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
