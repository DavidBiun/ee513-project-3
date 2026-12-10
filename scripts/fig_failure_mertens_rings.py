"""Report figure: contour rings in exposure fusion from per-frame clip handling.

Fuses bracket B of the evaluation set with OpenCV Mertens on the ``led`` crop three ways,
differing only in how clipped sites are shown in each rendered frame:

1. each frame's own clipped sites whitened (dilated), no clamp: the first version, which
   draws a ring at every frame's clipping edge;
2. nothing whitened, no clamp: the white core of the LED is lost;
3. only the merge's clipped sites whitened (the same for every frame) and each channel
   clamped at 1: the shipped version.

Frames are warped by the recorded shifts and rendered with ``render_display_frame`` on a
crop with a margin (so the demosaic edges are clean), then fused and cropped.

Needs the NEFs. Reads ``validation/{alignment,saturation}.json``, ``defect_mask.npz``,
``outputs/bracket_03_night_eval/wb_gains.json`` and
``outputs/bracket_03_night_eval/bracket_B/mosaic_maps.npz``.
Writes ``validation/failure_mertens_rings.png``.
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

from hdr.align import SKIP_PX, load_alignment, shifts_for, warp_mosaic  # noqa: E402
from hdr.config import load_set  # noqa: E402
from hdr.io import bracket_rows, iter_mosaics  # noqa: E402
from hdr.mertens import clipped_mask_raw, merge_mertens, render_display_frame  # noqa: E402
from hdr.tonemap import to_uint8  # noqa: E402

SET, ROLE, CROP = "bracket_03_night_eval", "bracket_B", "led"
MARGIN = 32  # even, keeps the Bayer phase
VAL = ROOT / "validation"


def main() -> int:
    config = load_set(SET, root=ROOT)
    levels = json.loads((VAL / "saturation.json").read_text(encoding="utf-8"))["levels"]
    defect = np.load(VAL / "defect_mask.npz")["defect_mask"].astype(bool)
    gains = tuple(float(g) for g in json.loads(
        (ROOT / "outputs" / SET / "wb_gains.json").read_text(encoding="utf-8"))["gains"])
    merge_clipped = np.load(ROOT / "outputs" / SET / ROLE / "mosaic_maps.npz")["clipped"].astype(bool)
    alignment = load_alignment(VAL / "alignment.json")

    y0, x0, y1, x1 = (int(v) for v in config.crops[CROP])
    Y0, X0 = max(y0 - MARGIN, 0), max(x0 - MARGIN, 0)
    Y1, X1 = min(y1 + MARGIN, defect.shape[0]), min(x1 + MARGIN, defect.shape[1])
    win = (slice(Y0, Y1), slice(X0, X1))
    inner = (slice(y0 - Y0, y1 - Y0), slice(x0 - X0, x1 - X0))
    d = defect[win]
    mc = merge_clipped[win]

    paths, rows = bracket_rows(config, ROLE, skip=set(config.frames.get("blurred", [])))
    shifts = shifts_for([r["file"] for r in rows], alignment)
    variants = {"per_frame": [], "none": [], "shipped": []}
    for (dx, dy), mosaic in zip(shifts, iter_mosaics(paths), strict=True):
        if np.hypot(dx, dy) >= SKIP_PX:
            mosaic = warp_mosaic(mosaic, dx, dy)
        m = np.asarray(mosaic[win], dtype=np.float32)
        common = {"defect": d, "levels": levels, "wb_gains": gains}
        variants["per_frame"].append(to_uint8(render_display_frame(
            m, neutral_mask=clipped_mask_raw(m, levels), display_clip=False, **common)))
        variants["none"].append(to_uint8(render_display_frame(
            m, neutral_mask=None, display_clip=False, **common)))
        variants["shipped"].append(to_uint8(render_display_frame(
            m, neutral_mask=mc, display_clip=True, **common)))
        del mosaic

    titles = {
        "per_frame": "each frame's clipped sites whitened",
        "none": "nothing whitened",
        "shipped": "merge's clipped sites whitened,\nchannels clamped at 1 (shipped)",
    }
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9))
    for ax, (key, frames) in zip(axes, variants.items()):
        fused = to_uint8(merge_mertens(frames))[inner]
        ax.imshow(fused, interpolation="nearest")
        ax.set_title(titles[key], fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    out = VAL / "failure_mertens_rings.png"
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
