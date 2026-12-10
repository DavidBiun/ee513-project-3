"""Report figure: shipped tone map (Durand) vs exposure fusion (Mertens) on both demo sets.

Rows: night set, day set. Columns: Durand on the merged radiance (shipped), Mertens on
the bracket frames. Titles give the median luma (Rec. 601, 0-255) and the share of pixels
with a channel at 254 or more.

Reads ``outputs/<set>/bracket_full/{tonemap_local,mertens}.png``; writes
``validation/demo_pair.png``.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SETS = (("bracket_02_night", "night set"), ("bracket_01_cloudy_day", "day set"))
COLS = (("tonemap_local.png", "Durand on the merged radiance (shipped)"), ("mertens.png", "Mertens exposure fusion"))


def _load(path: Path) -> np.ndarray:
    img = plt.imread(str(path))
    if img.dtype != np.uint8:
        img = np.clip(img[..., :3] * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return img[..., :3]


def main() -> int:
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6))
    stats = {}
    for r, (name, label) in enumerate(SETS):
        for c, (fname, title) in enumerate(COLS):
            img = _load(ROOT / "outputs" / name / "bracket_full" / fname)
            f = img.astype(np.float64)
            luma = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
            med = float(np.median(luma))
            clip = float((img.max(axis=-1) >= 254).mean())
            stats[f"{name}/{fname}"] = {"median_luma": med, "clip_frac_254": clip}
            ax = axes[r, c]
            ax.imshow(img[::4, ::4])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{label}: {title}\nmedian luma {med:.0f}, clipped {100 * clip:.1f} %", fontsize=9.5)
    fig.tight_layout()
    out = ROOT / "validation" / "demo_pair.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(stats, indent=1))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
