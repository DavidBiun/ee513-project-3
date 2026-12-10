"""Report figure: false colour from per-channel clipping on the moving-object crop.

Merges the 7 x 2 s ``moving`` frames on the Step 11 crop with M1 (hat, per-channel cuts),
M3 (shipped: noise-optimal, per-site cuts on the prediction) and M3j (M3 with joint 2x2
block cuts), and shows them side by side with each method's false-colour pixel count
(chroma > 20 % of luminance, as in ``run_merge_v3.py``). Display: grey-world balance on
the crop, gamma 1/2.2, the same scale for all three.

Writes ``validation/joint_moving.png``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import run_merge_v2 as v2  # noqa: E402
from hdr.align import load_alignment, shifts_for  # noqa: E402
from hdr.config import load_set  # noqa: E402
from hdr.io import bracket_rows  # noqa: E402
from hdr.merge import (  # noqa: E402
    CLIP_FRACTION,
    DEFAULT_HI_FRACTION,
    DEFAULT_LO_DN,
    WeightedMerge,
    hat_weight,
    hat_weight_joint,
    make_hi_map,
    optimal_weights,
    smooth_phi,
)
from run_merge_v3 import K, SR2, _warped  # noqa: E402

VAL = ROOT / "validation"


def main() -> int:
    config = load_set("bracket_03_night_eval", root=ROOT)
    levels = json.loads((VAL / "saturation.json").read_text(encoding="utf-8"))["levels"]
    defect = np.load(VAL / "defect_mask.npz")["defect_mask"].astype(bool)
    op = json.loads((VAL / "operating_point.json").read_text(encoding="utf-8"))
    lo = float(op.get("lo_dn", DEFAULT_LO_DN))
    hi_fraction = float(op.get("hi_fraction", DEFAULT_HI_FRACTION))
    alignment = load_alignment(VAL / "alignment.json") if (VAL / "alignment.json").is_file() else None

    box = json.loads((VAL / "merge_v2.json").read_text(encoding="utf-8"))["moving"]["box"]
    r0, c0, r1, c1 = box
    m = 48
    R0, C0 = max(r0 - m, 0), max(c0 - m, 0)
    R1, C1 = min(r1 + m, defect.shape[0]), min(c1 + m, defect.shape[1])
    paths, rows = bracket_rows(config, "moving", skip=set(config.frames.get("dim", [])))
    files = [r["file"] for r in rows]
    shifts = shifts_for(files, alignment) if alignment else [(0.0, 0.0)] * len(files)
    frames = [f[R0:R1, C0:C1].copy() for f in _warped(paths, shifts)]
    t = np.array([float(r["nominal_t"]) for r in rows], dtype=np.float64)
    d = defect[R0:R1, C0:C1]
    hi = make_hi_map(d.shape, levels, hi_fraction)
    clip = make_hi_map(d.shape, levels, CLIP_FRACTION)

    def run(fn):
        acc = WeightedMerge(t, fn, lo=lo, defect=d, clip_level=clip)
        for i, f in enumerate(frames):
            acc.add(f, i)
        return acc.finish().radiance

    m2 = run(lambda x, i: hat_weight_joint(x, lo, hi, d))
    phi = smooth_phi(m2, defect=d)
    variants = (
        ("M1: hat, per-channel cuts", lambda x, i: hat_weight(x, lo, hi)),
        ("M3 (shipped): cuts on the prediction",
         lambda x, i: optimal_weights(x, t[i], phi, K, SR2, lo, hi, clip_level=clip, defect=d)),
        ("M3j: whole 2x2 blocks cut",
         lambda x, i: optimal_weights(x, t[i], phi, K, SR2, lo, hi, clip_level=clip, defect=d, joint="block")),
    )
    inner = [r0 - R0, c0 - C0, r1 - R0, c1 - C0]
    rgbs, counts = [], []
    for _, fn in variants:
        rgb = v2._rgb(run(fn), d, inner).astype(np.float64)
        rgbs.append(rgb)
        counts.append(v2._false_color_stats(rgb.astype(np.float32))["n_rel_gt_20pct"])

    gains = 1.0 / np.maximum(np.median(rgbs[1].reshape(-1, 3), axis=0), 1e-6)
    scale = np.percentile((rgbs[1] * gains).mean(axis=-1), 99.0)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9))
    for ax, (title, _), rgb, n in zip(axes, variants, rgbs, counts):
        img = np.clip(rgb * gains / scale, 0.0, 1.0) ** (1 / 2.2)
        ax.imshow(img, interpolation="nearest")
        ax.set_title(f"{title}\nfalse-colour pixels: {n}", fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    out = VAL / "joint_moving.png"
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}; false-colour px: {dict(zip([v[0] for v in variants], counts))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
