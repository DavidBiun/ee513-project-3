"""Empirical saturation and the defect / hot-pixel mask (Step 6).

The D5200 metadata says white level 16383 for every channel, but the green sites
saturate lower (16199 on this body). Clip tests therefore use a per-channel level
found from the histogram pile-up, never the metadata value or the frame maximum.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

# Offsets of each channel inside the 2x2 RGGB cell (io.load_* returns RGGB-aligned mosaics).
CHANNELS: dict[str, tuple[int, int]] = {"R": (0, 0), "Gr": (0, 1), "Gb": (1, 0), "B": (1, 1)}


def channel_plane(mosaic: np.ndarray, channel: str) -> np.ndarray:
    """View of one Bayer channel (quarter resolution)."""
    y, x = CHANNELS[channel]
    return mosaic[y::2, x::2]


def detect_pileup(
    plane: np.ndarray,
    search_from: float = 15000.0,
    min_fraction: float = 1e-4,
    min_contrast: float = 50.0,
) -> tuple[float, int] | None:
    """Find the saturation pile-up in one channel plane.

    Returns ``(level, count)`` for the most populated code at or above ``search_from``,
    or None when the plane has no clear pile-up (the frame is not clipped there).
    A pile-up must hold at least ``min_fraction`` of the plane's sites and at least
    ``min_contrast`` times the median population of the other codes in the window.
    The lossy NEF codes near the top are about 5 DN apart, so empty codes are ignored.
    """
    top = plane[plane >= search_from]
    if top.size == 0:
        return None
    codes = np.rint(top).astype(np.int64)
    values, counts = np.unique(codes, return_counts=True)
    i = int(np.argmax(counts))
    peak = int(counts[i])
    others = np.delete(counts, i)
    background = float(np.median(others)) if others.size else 0.0
    if peak < min_fraction * plane.size:
        return None
    if background > 0 and peak < min_contrast * background:
        return None
    return float(values[i]), peak


def empirical_saturation(mosaic: np.ndarray, **kwargs: Any) -> dict[str, float]:
    """Per-channel pile-up near the top of the histogram. Writes nothing.

    Raises ValueError for a channel with no pile-up: pass a frame that clips.
    """
    levels: dict[str, float] = {}
    for name in CHANNELS:
        found = detect_pileup(channel_plane(mosaic, name), **kwargs)
        if found is None:
            raise ValueError(f"no saturation pile-up in channel {name}; use a more clipped frame")
        levels[name] = found[0]
    return levels


def saturation_from_frames(
    frames: list[tuple[str, np.ndarray]], **kwargs: Any
) -> tuple[dict[str, float], dict[str, Any]]:
    """Run the pile-up detector over several frames and keep, per channel, the
    detection with the largest pile-up (the most clipped frame for that channel).

    Returns ``(levels, report)``; the report lists every per-frame detection so a
    disagreement between frames is visible.
    """
    best: dict[str, tuple[float, int, str]] = {}
    per_frame: list[dict[str, Any]] = []
    for label, mosaic in frames:
        row: dict[str, Any] = {"frame": label}
        for name in CHANNELS:
            found = detect_pileup(channel_plane(mosaic, name), **kwargs)
            row[name] = None if found is None else {"level": found[0], "count": found[1]}
            if found is not None and (name not in best or found[1] > best[name][1]):
                best[name] = (found[0], found[1], label)
        per_frame.append(row)
    missing = [n for n in CHANNELS if n not in best]
    if missing:
        raise ValueError(f"no saturation pile-up found for {missing} in any frame")
    levels = {n: best[n][0] for n in CHANNELS}
    detected = {n: sorted({r[n]["level"] for r in per_frame if r[n]}) for n in CHANNELS}
    report = {
        "levels": levels,
        "source_frame": {n: best[n][2] for n in CHANNELS},
        "pileup_count": {n: best[n][1] for n in CHANNELS},
        "levels_seen_across_frames": detected,
        "per_frame": per_frame,
    }
    return levels, report


def saturation_map(levels: dict[str, float], shape: tuple[int, int]) -> np.ndarray:
    """Per-site saturation level for an RGGB mosaic of ``shape``."""
    out = np.empty(shape, dtype=np.float32)
    for name, (y, x) in CHANNELS.items():
        out[y::2, x::2] = levels[name]
    return out


def clip_mask(mosaic: np.ndarray, levels: dict[str, float], fraction: float = 1.0) -> np.ndarray:
    """Sites at or above ``fraction`` of their own channel's saturation level."""
    return mosaic >= fraction * saturation_map(levels, mosaic.shape[-2:])


def load_project1_defects(path: Path | str) -> np.ndarray:
    """Project 1 defect map (``defective_mask`` in ``calibration/d5200_maps.npz``) as bool."""
    with np.load(path) as data:
        return data["defective_mask"].astype(bool)


def hot_pixels(darks: list[np.ndarray], threshold_dn: float = 32.0) -> np.ndarray:
    """Sites above ``threshold_dn`` in every dark (one bright dark alone is not enough)."""
    if not darks:
        raise ValueError("at least one dark frame is required")
    return np.logical_and.reduce([d > threshold_dn for d in darks])


def defect_mask(
    darks: list[np.ndarray] | None,
    threshold_dn: float = 32.0,
    project1: np.ndarray | None = None,
) -> np.ndarray:
    """Project 1 defect map, OR hot pixels in lens-cap darks above ``threshold_dn``.

    A dark site counts as hot only if it exceeds the threshold in every dark.
    """
    masks: list[np.ndarray] = []
    if project1 is not None:
        masks.append(project1.astype(bool))
    if darks:
        hot = hot_pixels(darks, threshold_dn)
        if masks and hot.shape != masks[0].shape:
            raise ValueError(f"dark shape {hot.shape} != Project 1 map shape {masks[0].shape}")
        masks.append(hot)
    if not masks:
        raise ValueError("need darks, a Project 1 map, or both")
    return np.logical_or.reduce(masks)


def defect_summary(
    darks: list[np.ndarray], project1: np.ndarray | None, threshold_dn: float = 32.0
) -> dict[str, Any]:
    """Counts for the report: Project 1, hot in all darks, hot in any one dark, union, overlap."""
    hot_all = hot_pixels(darks, threshold_dn)
    hot_any = np.logical_or.reduce([d > threshold_dn for d in darks])
    p1 = np.zeros_like(hot_all) if project1 is None else project1.astype(bool)
    union = hot_all | p1
    per_channel = {n: int(channel_plane(union, n).sum()) for n in CHANNELS}
    return {
        "threshold_dn": threshold_dn,
        "n_darks": len(darks),
        "dark_median_dn": [float(np.median(d)) for d in darks],
        "dark_p99_99_dn": [float(np.percentile(d, 99.99)) for d in darks],
        "project1_defects": int(p1.sum()),
        "hot_in_all_darks": int(hot_all.sum()),
        "hot_in_one_dark_only": int((hot_any & ~hot_all).sum()),
        "overlap_with_project1": int((hot_all & p1).sum()),
        "union": int(union.sum()),
        "union_per_channel": per_channel,
        "union_fraction": float(union.mean()),
    }


def save_saturation(path: Path, levels: dict[str, float], extra: dict[str, Any] | None = None) -> None:
    """Write ``validation/saturation.json``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"levels": levels}
    if extra:
        payload.update({k: v for k, v in extra.items() if k != "levels"})
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def save_defect_mask(path: Path, mask: np.ndarray, summary: dict[str, Any]) -> None:
    """Write the mask (compressed .npz) and its summary next to it (.json)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, defect_mask=mask.astype(np.uint8))
    path.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def fill_defects(mosaic: np.ndarray, defect: np.ndarray) -> np.ndarray:
    """Replace defect sites by the median of their same-channel 4-neighbours.

    For display and demosaic only (the merge gives defects zero weight and leaves them
    at 0, which a demosaic would read as data). Neighbours that are defects themselves
    are ignored; a site with none left keeps its value.
    """
    out = np.array(mosaic, dtype=np.float32, copy=True)
    defect = np.asarray(defect, dtype=bool)
    if out.shape != defect.shape:
        raise ValueError("mosaic and defect mask must have the same shape")
    for row, col in CHANNELS.values():
        plane = out[row::2, col::2]
        bad = defect[row::2, col::2]
        if not bad.any():
            continue
        padded = np.pad(np.where(bad, np.nan, plane), 1, constant_values=np.nan)
        neighbours = np.stack(
            [padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]], axis=0
        )
        ys, xs = np.nonzero(bad)
        values = neighbours[:, ys, xs]
        have = np.isfinite(values).any(axis=0)
        if have.any():
            plane[ys[have], xs[have]] = np.nanmedian(values[:, have], axis=0)
    return out
