"""Report figure: colour outlines at an extreme-contrast edge on the night demo set.

Crops ``plant_edge`` (dark leaves against the lamp-lit wall) from the three display
renders of ``bracket_02_night`` / ``bracket_full``: global Reinhard, local Durand (shipped)
and Mertens. The outlines are already in the linear radiance (demosaicing across an edge
about 100x in contrast), so they appear in all three, at different strength.

Reads ``outputs/bracket_02_night/bracket_full/{tonemap_global,tonemap_local,mertens}.png``
and the crop box from the set's ``set.yaml``. Writes ``validation/failure_edge_fringe.png``.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from hdr.config import load_set  # noqa: E402

SET, ROLE, CROP = "bracket_02_night", "bracket_full", "plant_edge"
PANELS = (
    ("tonemap_global.png", "global Reinhard"),
    ("tonemap_local.png", "local Durand (shipped)"),
    ("mertens.png", "Mertens exposure fusion"),
)


def main() -> int:
    config = load_set(SET, root=ROOT)
    y0, x0, y1, x1 = (int(v) for v in config.crops[CROP])
    base = ROOT / "outputs" / SET / ROLE
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9))
    for ax, (fname, title) in zip(axes, PANELS):
        img = plt.imread(str(base / fname))[..., :3]
        ax.imshow(img[y0:y1, x0:x1], interpolation="nearest")
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    out = ROOT / "validation" / "failure_edge_fringe.png"
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
