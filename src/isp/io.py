# Vendored from project_2/src/isp/io.py (course repo 6355499).
"""Raw loading and CFA alignment for the Project 2 ISP."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rawpy


def as_shot_wb_gains(camera_whitebalance) -> tuple[float, float, float]:
    """Normalize rawpy RGBG (or RGB) as-shot multipliers to green = 1."""
    wb = np.asarray(camera_whitebalance, dtype=float).ravel()
    if wb.size < 3:
        return (1.0, 1.0, 1.0)
    r, g1, b = float(wb[0]), float(wb[1]), float(wb[2])
    g2 = float(wb[3]) if wb.size > 3 else g1
    g = 0.5 * (g1 + g2) if g2 > 0 else g1
    if g <= 1e-12:
        return (1.0, 1.0, 1.0)
    return (r / g, 1.0, b / g)


def load_raw(path: str | Path):
    """Visible Bayer mosaic, CFA layout, mean black, white level, as-shot WB gains."""
    with rawpy.imread(str(path)) as raw:
        bayer = raw.raw_image_visible.copy()
        desc = raw.color_desc.decode()
        layout = "".join(desc[i] for i in raw.raw_pattern.flatten())
        black = float(np.mean(raw.black_level_per_channel))
        white = float(raw.white_level)
        as_shot = as_shot_wb_gains(raw.camera_whitebalance)
    return bayer, layout, black, white, as_shot


def align_to_rggb(mosaic: np.ndarray, layout: str) -> tuple[np.ndarray, tuple[int, int]]:
    """Offset the mosaic so the top-left site is red. Returns (aligned, (row, col) offset)."""
    layout = layout.upper()
    if "R" not in layout:
        raise ValueError(f"no red site in CFA layout {layout!r}")
    red = layout.index("R")
    row_off, col_off = red // 2, red % 2
    aligned = mosaic[row_off:, col_off:]
    h, w = aligned.shape
    aligned = aligned[: h - h % 2, : w - w % 2]

    tile = [
        [layout[2 * ((r + row_off) % 2) + (c + col_off) % 2] for c in (0, 1)]
        for r in (0, 1)
    ]
    aligned_layout = "".join(tile[0] + tile[1])
    if aligned_layout != "RGGB":
        raise ValueError(
            f"{layout} shifted by ({row_off}, {col_off}) produced {aligned_layout}, not RGGB"
        )
    return aligned, (row_off, col_off)


def load_rggb(path: str | Path) -> tuple[np.ndarray, dict]:
    """Load a raw file and return an RGGB-aligned mosaic plus metadata.

    ``info["as_shot_wb"]`` is ``(R, G, B)`` with green normalized to 1, from the
    file's as-shot white balance (preferred for everyday scenes). Project 1
    fluorescent chart gains remain the Calibration default for chart/burst work.
    """
    mosaic, layout, black, white, as_shot = load_raw(path)
    aligned, offset = align_to_rggb(mosaic, layout)
    info = {
        "path": str(path),
        "layout": layout,
        "offset": offset,
        "file_black": black,
        "file_white": white,
        "as_shot_wb": as_shot,
        "shape": aligned.shape,
    }
    return aligned, info
