"""Figure: global vs local tone-map crops (Step 15; Mertens is Step 16).

Requires ``scripts/run_tonemap.py`` outputs and ``crops:`` in the set's
``set.yaml``. Writes ``validation/tonemap_<set>_<role>_crops.png``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from hdr.config import load_set  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", default="bracket_03_night_eval")
    parser.add_argument("--role", default="bracket_B")
    parser.add_argument("--out-root", default=str(ROOT / "outputs"))
    parser.add_argument(
        "--out",
        default=None,
        help="output PNG (default: validation/tonemap_<set>_<role>_crops.png)",
    )
    args = parser.parse_args()

    config = load_set(args.set, root=ROOT)
    if not config.crops:
        raise SystemExit(f"{args.set}: set.yaml crops is null; fill named [y0,x0,y1,x1] boxes")

    role_dir = Path(args.out_root) / args.set / args.role
    g_path = role_dir / "tonemap_global.png"
    l_path = role_dir / "tonemap_local.png"
    if not g_path.is_file() or not l_path.is_file():
        raise SystemExit(f"missing tonemap PNGs under {role_dir}; run scripts/run_tonemap.py")

    global_img = cv2.cvtColor(cv2.imread(str(g_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    local_img = cv2.cvtColor(cv2.imread(str(l_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    names = list(config.crops.keys())
    n = len(names)
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 6.4), squeeze=False)
    for col, name in enumerate(names):
        y0, x0, y1, x1 = (int(v) for v in config.crops[name])
        for row, (img, label) in enumerate(
            ((global_img, "global (Reinhard)"), (local_img, "local (Durand)"))
        ):
            ax = axes[row, col]
            crop = img[y0:y1, x0:x1]
            ax.imshow(crop)
            ax.set_title(f"{name}\n{label}" if row == 0 else label, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(label.split()[0], fontsize=10)
    fig.suptitle(
        f"{args.set} / {args.role}: tone-map crops (params fixed)",
        fontsize=11,
    )
    fig.tight_layout()
    out = Path(args.out) if args.out else (
        ROOT / "validation" / f"tonemap_{args.set}_{args.role}_crops.png"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
