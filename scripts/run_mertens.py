"""Step 16: Mertens exposure fusion on a bracket (display space).

Renders each frame with the Step 14 colour path (no /t), fuses with OpenCV
Mertens defaults, and writes descriptive stats against the Step 15 PNGs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from hdr.align import SKIP_PX, load_alignment, shifts_for, warp_mosaic  # noqa: E402
from hdr.config import load_set  # noqa: E402
from hdr.io import bracket_rows, iter_mosaics  # noqa: E402
from hdr.mertens import display_stats, merge_mertens, render_display_frame  # noqa: E402
from hdr.tonemap import to_uint8  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", default="bracket_03_night_eval")
    parser.add_argument("--role", default="bracket_B")
    parser.add_argument("--alignment", default=str(ROOT / "validation" / "alignment.json"))
    parser.add_argument("--saturation", default=str(ROOT / "validation" / "saturation.json"))
    parser.add_argument("--defects", default=str(ROOT / "validation" / "defect_mask.npz"))
    parser.add_argument("--out-root", default=str(ROOT / "outputs"))
    args = parser.parse_args()

    config = load_set(args.set, root=ROOT)
    levels = json.loads(Path(args.saturation).read_text(encoding="utf-8"))["levels"]
    defect = np.load(args.defects)["defect_mask"].astype(bool)
    wb_path = Path(args.out_root) / args.set / "wb_gains.json"
    if config.wb_patch == "daylight":
        # Same rule as run_color.py: the daylight preset needs no cached measurement.
        from hdr.color import daylight_wb_gains  # noqa: PLC0415

        gains = tuple(float(g) for g in daylight_wb_gains())
        wb_source = "daylight preset"
    else:
        if not wb_path.is_file():
            raise SystemExit(f"missing {wb_path}; run scripts/run_color.py first")
        wb = json.loads(wb_path.read_text(encoding="utf-8"))
        gains = tuple(float(g) for g in wb["gains"])
        wb_source = str(wb_path.relative_to(ROOT)).replace("\\", "/")

    maps_path = Path(args.out_root) / args.set / args.role / "mosaic_maps.npz"
    if not maps_path.is_file():
        raise SystemExit(f"missing {maps_path}; run scripts/run_color.py --role {args.role} first")
    neutral = np.load(maps_path)["clipped"].astype(bool)

    skip = set(config.frames.get("blurred", []))
    paths, rows = bracket_rows(config, args.role, skip=skip)
    files = [r["file"] for r in rows]
    alignment = load_alignment(args.alignment) if Path(args.alignment).is_file() else None
    shifts = shifts_for(files, alignment) if alignment else [(0.0, 0.0)] * len(files)

    print(
        f"Mertens {args.set}/{args.role}: {len(paths)} frames, WB R={gains[0]:.3f} B={gains[2]:.3f}",
        flush=True,
    )
    frames_u8: list[np.ndarray] = []
    t_render0 = time.perf_counter()
    for i, (path, mosaic) in enumerate(zip(paths, iter_mosaics(paths), strict=True)):
        dx, dy = shifts[i]  # shifts_for returns (dx, dy)
        if np.hypot(dx, dy) >= SKIP_PX:
            mosaic = warp_mosaic(mosaic, dx, dy)
        disp = render_display_frame(
            mosaic, defect=defect, levels=levels, wb_gains=gains, neutral_mask=neutral,
        )
        frames_u8.append(to_uint8(disp))
        print(f"  render {i + 1}/{len(paths)} {path.name} shift=(dx {dx:.2f}, dy {dy:.2f})", flush=True)
        del mosaic, disp
    t_render_ms = (time.perf_counter() - t_render0) * 1000.0

    print("fuse...", flush=True)
    t_fuse0 = time.perf_counter()
    fused = merge_mertens(frames_u8)
    t_fuse_ms = (time.perf_counter() - t_fuse0) * 1000.0
    u8 = to_uint8(fused)

    out = Path(args.out_root) / args.set / args.role
    out.mkdir(parents=True, exist_ok=True)
    png_path = out / "mertens.png"
    cv2.imwrite(str(png_path), u8[:, :, ::-1])
    print(f"wrote {png_path}  render={t_render_ms:.0f} ms  fuse={t_fuse_ms:.0f} ms", flush=True)

    # Descriptive stats vs Step 15 outputs (same role).
    stats = {"mertens": display_stats(u8)}
    for name, fname in (("global", "tonemap_global.png"), ("local", "tonemap_local.png")):
        p = out / fname
        if p.is_file():
            img = cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            stats[name] = display_stats(img)

    report = {
        "set": args.set,
        "role": args.role,
        "n_frames": len(files),
        "files": files,
        "wb_gains": {"R": gains[0], "G": gains[1], "B": gains[2]},
        "wb_gains_path": wb_source,
        "alignment": str(Path(args.alignment).resolve().relative_to(ROOT)).replace("\\", "/")
        if Path(args.alignment).is_file()
        else None,
        "neutralized": {
            "mask": str(maps_path.relative_to(ROOT)).replace("\\", "/") + ":clipped",
            "n_sites": int(neutral.sum()),
            "note": "merge's clipped mask for every frame; per-frame neutralizing drew contour rings",
        },
        "mertens_weights": "OpenCV createMergeMertens defaults (contrast=sat=well=1)",
        "not_scored": (
            "Mertens produces a display image, not radiance; e(p) cannot compare it to R."
        ),
        "timing_ms": {
            "render_all_frames": t_render_ms,
            "fuse": t_fuse_ms,
        },
        "stats": stats,
        "ghost_note": (
            "ghost crop is not applicable on bracket_B (static). "
            "Mertens has no ghost handling."
        ),
        "output_png": str(png_path.relative_to(ROOT)).replace("\\", "/"),
    }
    report_path = out / "mertens.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {report_path}", flush=True)
    for key, s in stats.items():
        print(
            f"  {key}: clip>={254} {100 * s['frac_channel_ge_254']:.3f}%  "
            f"luma med={s['luma_median']:.1f} p1–p99={s['luma_p1_p99_spread']:.1f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
