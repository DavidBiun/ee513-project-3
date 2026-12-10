"""Figure: Reinhard / Durand / Mertens crops + downsampled full frames (Step 16)."""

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
        help="default: validation/mertens_<set>_<role>_crops.png",
    )
    parser.add_argument(
        "--full-out",
        default=None,
        help="default: validation/mertens_<set>_<role>_full.png",
    )
    args = parser.parse_args()

    config = load_set(args.set, root=ROOT)
    if not config.crops:
        raise SystemExit(f"{args.set}: set.yaml crops is null")

    role_dir = Path(args.out_root) / args.set / args.role
    paths = {
        "Reinhard": role_dir / "tonemap_global.png",
        "Durand": role_dir / "tonemap_local.png",
        "Mertens": role_dir / "mertens.png",
    }
    for label, p in paths.items():
        if not p.is_file():
            raise SystemExit(f"missing {p}")

    images = {
        label: cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        for label, p in paths.items()
    }

    # Prefer the four static crops; keep ghost last with a note in the title.
    preferred = ["led", "sign", "fern", "leaves", "ghost"]
    names = [n for n in preferred if n in config.crops] + [
        n for n in config.crops if n not in preferred
    ]
    n = len(names)
    labels = list(images.keys())
    fig, axes = plt.subplots(3, n, figsize=(3.0 * n, 8.8), squeeze=False)
    for col, name in enumerate(names):
        y0, x0, y1, x1 = (int(v) for v in config.crops[name])
        for row, label in enumerate(labels):
            ax = axes[row, col]
            ax.imshow(images[label][y0:y1, x0:x1])
            title = name if row == 0 else ""
            if name == "ghost" and row == 0:
                title = "ghost (n/a on B)"
            ax.set_title(title, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(label, fontsize=10)
    fig.suptitle(
        f"{args.set} / {args.role}: Reinhard · Durand · Mertens (display comparison, not scored)",
        fontsize=11,
    )
    fig.tight_layout()
    out = Path(args.out) if args.out else (
        ROOT / "validation" / f"mertens_{args.set}_{args.role}_crops.png"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"wrote {out}")

    # Downsampled full frames side by side.
    full_out = Path(args.full_out) if args.full_out else (
        ROOT / "validation" / f"mertens_{args.set}_{args.role}_full.png"
    )
    fig2, axes2 = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, label in zip(axes2, labels, strict=True):
        small = cv2.resize(
            images[label],
            (images[label].shape[1] // 6, images[label].shape[0] // 6),
            interpolation=cv2.INTER_AREA,
        )
        ax.imshow(small)
        ax.set_title(label, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig2.suptitle(f"{args.set} / {args.role}: full frame (1/6)", fontsize=11)
    fig2.tight_layout()
    fig2.savefig(full_out, dpi=120)
    plt.close(fig2)
    print(f"wrote {full_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
