"""Demo-set figure: shipped tone map, Mertens, predicted SNR map (Step 18)."""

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
    parser.add_argument("--set", required=True)
    parser.add_argument("--role", default="bracket_full")
    parser.add_argument("--out-root", default=str(ROOT / "outputs"))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    load_set(args.set, root=ROOT)
    role_dir = Path(args.out_root) / args.set / args.role
    tm = role_dir / "tonemap_local.png"
    me = role_dir / "mertens.png"
    maps = role_dir / "mosaic_maps.npz"
    for p in (tm, maps):
        if not p.is_file():
            raise SystemExit(f"missing {p}")

    tonemap = cv2.cvtColor(cv2.imread(str(tm)), cv2.COLOR_BGR2RGB)
    # Mertens is optional (run_mertens.py); without it the figure has two panels.
    mertens = cv2.cvtColor(cv2.imread(str(me)), cv2.COLOR_BGR2RGB) if me.is_file() else None
    z = np.load(maps)
    mosaic = z["radiance_mosaic"].astype(np.float64)
    var = z["variance"].astype(np.float64)
    # G plane (Gr) predicted SNR
    gr = mosaic[0::2, 1::2]
    gv = var[0::2, 1::2]
    snr = np.full(gr.shape, np.nan, dtype=np.float64)
    good = np.isfinite(gv) & (gv > 0) & np.isfinite(gr) & (gr > 0)
    snr[good] = gr[good] / np.sqrt(gv[good])
    snr_log = np.log10(np.clip(snr, 1e-3, None))

    panels = [(tonemap, "shipped tone map (Durand)")]
    if mertens is not None:
        panels.append((mertens, "Mertens (display)"))
    panels.append((None, "predicted SNR (Gr, log10)"))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.0))
    for ax, (img, title) in zip(axes, panels):
        if img is not None:
            small = cv2.resize(img, (img.shape[1] // 6, img.shape[0] // 6), interpolation=cv2.INTER_AREA)
            ax.imshow(small)
        else:
            im = ax.imshow(snr_log, cmap="magma", vmin=0, vmax=3)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        f"{args.set} / {args.role}: no reference — lean on predicted SNR",
        fontsize=11,
    )
    fig.tight_layout()
    out = Path(args.out) if args.out else ROOT / "validation" / f"demo_{args.set}.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"wrote {out}")
    # Crop SNR medians
    config = load_set(args.set, root=ROOT)
    if config.crops:
        print("crop median predicted SNR (Gr):")
        for name, box in config.crops.items():
            y0, x0, y1, x1 = (int(v) for v in box)
            # map full-res box to Gr quarter
            patch = snr[y0 // 2 : y1 // 2, x0 // 2 : x1 // 2]
            vals = patch[np.isfinite(patch)]
            if vals.size:
                print(f"  {name}: {float(np.median(vals)):.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
