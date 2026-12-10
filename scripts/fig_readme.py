"""README before/after figure: one camera frame vs the shipped HDR render.

Top row: the 1 s frame of ``bracket_02_night`` (the middle of the bracket) rendered
for display with the same colour path as the pipeline (set white balance, CCM,
each channel clamped at the frame's white, sRGB), next to the shipped Durand tone
map of the merged radiance. Bottom row: full-resolution crops of the same two
images (the lamp-lit wall and the aquarium), where a single exposure clips.

Writes ``validation/readme_before_after.jpg``. Needs ``outputs/bracket_02_night``
from ``run_color.py`` and ``run_tonemap.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from hdr.config import load_set  # noqa: E402
from hdr.io import load_mosaic  # noqa: E402
from hdr.mertens import render_display_frame  # noqa: E402

SET = "bracket_02_night"
ROLE = "bracket_full"
FRAME = "bookend3_t01000ms_1s_DSC_0021.NEF"  # 1 s step of bracket_full (the alignment target)
CROPS = ("lamp_edge", "aquarium")
FULL_WIDTH = 1200  # px per panel in the top row


def _label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    h = max(22, img.shape[0] // 22)
    cv2.rectangle(out, (0, 0), (out.shape[1], h + 8), (0, 0, 0), -1)
    cv2.putText(out, text, (8, h), cv2.FONT_HERSHEY_SIMPLEX, h / 30.0, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(ROOT / "validation" / "readme_before_after.jpg"))
    args = parser.parse_args()

    config = load_set(SET, root=ROOT)
    levels = json.loads((ROOT / "validation" / "saturation.json").read_text(encoding="utf-8"))["levels"]
    defect = np.load(ROOT / "validation" / "defect_mask.npz")["defect_mask"].astype(bool)
    gains = tuple(json.loads((ROOT / "outputs" / SET / "wb_gains.json").read_text(encoding="utf-8"))["gains"])
    neutral = np.load(ROOT / "outputs" / SET / ROLE / "mosaic_maps.npz")["clipped"].astype(bool)
    hdr = cv2.imread(str(ROOT / "outputs" / SET / ROLE / "tonemap_local.png"), cv2.IMREAD_COLOR)
    if hdr is None:
        raise SystemExit("missing tonemap_local.png; run scripts/run_tonemap.py first")

    mosaic = load_mosaic(Path(config.folder) / FRAME if Path(config.folder).is_absolute()
                         else ROOT / config.folder / FRAME)

    # Full frame of the single exposure, rendered in horizontal strips to keep memory low.
    h, w = mosaic.shape
    strip = 512
    single = np.zeros((h, w, 3), dtype=np.uint8)
    for y0 in range(0, h, strip):
        a = max(0, y0 - 8)
        b = min(h, y0 + strip + 8)
        a -= a % 2
        rgb = render_display_frame(
            mosaic[a:b], defect=defect[a:b], levels=levels, wb_gains=gains, neutral_mask=neutral[a:b]
        )
        single[y0:min(h, y0 + strip)] = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)[
            y0 - a : y0 - a + min(strip, h - y0)
        ][:, :, ::-1]

    scale = FULL_WIDTH / w
    size = (FULL_WIDTH, int(round(h * scale)))
    top = np.concatenate(
        [
            _label(cv2.resize(single, size, interpolation=cv2.INTER_AREA), "single 1 s frame"),
            _label(cv2.resize(hdr, size, interpolation=cv2.INTER_AREA), "HDR merge + Durand (shipped)"),
        ],
        axis=1,
    )

    rows = []
    for name in CROPS:
        y0, x0, y1, x1 = (int(v) for v in config.crops[name])
        rows.append(np.concatenate([single[y0:y1, x0:x1], hdr[y0:y1, x0:x1]], axis=1))
    crops = np.concatenate(rows, axis=1)
    crops = cv2.resize(crops, (top.shape[1], int(round(crops.shape[0] * top.shape[1] / crops.shape[1]))),
                       interpolation=cv2.INTER_AREA)
    crops = _label(crops, "100 % crops: lamp-lit wall, aquarium (single | HDR)")

    out = np.concatenate([top, crops], axis=0)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), out, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"wrote {path} ({out.shape[1]}×{out.shape[0]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
