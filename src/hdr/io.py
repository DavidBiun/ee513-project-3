"""Bracket loading, EXIF table, and camera assertions (Step 6)."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import rawpy

from hdr.config import SetConfig, assert_aperture
from imaging.exif import read_tags
from isp.io import align_to_rggb

EXPECTED_ISO = 100
EXPECTED_BLACK = (0.0, 0.0, 0.0, 0.0)

_EXIF_TAGS = [
    "EXIF:ExposureTime",
    "EXIF:FNumber",
    "EXIF:ISO",
    "EXIF:FocalLength",
    "EXIF:Compression",
    "MakerNotes:NEFCompression",
]

_FOCAL_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*mm", re.IGNORECASE)


def load_bracket(config: SetConfig, role: str) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Load one frame role as a float32 RGGB stack and an EXIF row per file.

    Asserts ISO 100, black level 0, and a constant f-number and focal length.
    The f-number must match ``config.aperture``.
    """
    paths = frame_paths(config, role)
    tag_rows = _exif_tag_rows(paths)

    mosaics: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []
    for path, tags in zip(paths, tag_rows, strict=True):
        mosaic, blacks, white = _load_rggb_float32(path)
        row = _merge_row(path, tags, blacks, white)
        mosaics.append(mosaic)
        rows.append(row)

    _assert_bracket_rows(config, rows)
    return np.stack(mosaics, axis=0), rows


def bracket_rows(
    config: SetConfig, role: str, *, skip: set[str] | frozenset[str] = frozenset()
) -> tuple[list[Path], list[dict[str, Any]]]:
    """Paths and EXIF rows of one role, checked like :func:`load_bracket`, without pixels.

    The checks run on every file of the role; files named in ``skip`` (blurred frames)
    are then left out of the returned lists. Stream the pixels with :func:`iter_mosaics`.
    """
    paths = frame_paths(config, role)
    rows = exif_table(paths)
    _assert_bracket_rows(config, rows)
    keep = [i for i, path in enumerate(paths) if path.name not in skip]
    return [paths[i] for i in keep], [rows[i] for i in keep]


def iter_mosaics(paths: list[Path]):
    """Yield one float32 RGGB mosaic at a time (black level asserted per file)."""
    for path in paths:
        yield load_mosaic(path)


def exif_table(paths: list[Path]) -> list[dict[str, Any]]:
    """File, nominal shutter time, ISO, f-number, focal length, black, white, NEF compression."""
    paths = [Path(p) for p in paths]
    tag_rows = _exif_tag_rows(paths)
    rows: list[dict[str, Any]] = []
    for path, tags in zip(paths, tag_rows, strict=True):
        blacks, white = _raw_levels(path)
        rows.append(_merge_row(path, tags, blacks, white))
    return rows


def frame_paths(config: SetConfig, role: str) -> list[Path]:
    """Resolve ``config.frames[role]`` filenames under the set folder."""
    if role not in config.frames:
        known = ", ".join(sorted(config.frames))
        raise KeyError(f"{config.name}: unknown frame role {role!r} (have: {known})")
    names = config.frames[role]
    folder = config.folder_path
    return [folder / name for name in names]


def _exif_tag_rows(paths: list[Path]) -> list[dict[str, Any]]:
    if not paths:
        raise ValueError("at least one NEF path is required")
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError("NEF file(s) not found:\n  " + "\n  ".join(missing))
    tags = read_tags(paths, _EXIF_TAGS)
    if len(tags) != len(paths):
        raise RuntimeError(
            f"ExifTool returned {len(tags)} records for {len(paths)} files"
        )
    return tags


def _merge_row(
    path: Path,
    tags: dict[str, Any],
    blacks: list[float],
    white: float,
) -> dict[str, Any]:
    return {
        "file": path.name,
        "path": str(path),
        "nominal_t": _as_float(tags.get("EXIF:ExposureTime"), "ExposureTime", path),
        "iso": _as_iso(tags.get("EXIF:ISO"), path),
        "f_number": _as_float(tags.get("EXIF:FNumber"), "FNumber", path),
        "focal_length_mm": _as_focal_mm(tags.get("EXIF:FocalLength"), path),
        "black_level_per_channel": blacks,
        "white_level": float(white),
        "compression": tags.get("EXIF:Compression"),
        "nef_compression": tags.get("MakerNotes:NEFCompression"),
    }


def _load_rggb_float32(path: Path) -> tuple[np.ndarray, list[float], float]:
    with rawpy.imread(str(path)) as raw:
        bayer = raw.raw_image_visible.copy()
        desc = raw.color_desc.decode()
        layout = "".join(desc[i] for i in raw.raw_pattern.flatten())
        blacks = [float(v) for v in raw.black_level_per_channel]
        white = float(raw.white_level)
    aligned, _ = align_to_rggb(bayer, layout)
    return aligned.astype(np.float32, copy=False), blacks, white


def _raw_levels(path: Path) -> tuple[list[float], float]:
    with rawpy.imread(str(path)) as raw:
        blacks = [float(v) for v in raw.black_level_per_channel]
        white = float(raw.white_level)
    return blacks, white


def _assert_bracket_rows(config: SetConfig, rows: list[dict[str, Any]]) -> None:
    for row in rows:
        path = Path(row["path"])
        if int(row["iso"]) != EXPECTED_ISO:
            raise ValueError(f"{path.name}: ISO {row['iso']} != {EXPECTED_ISO}")
        _assert_black(row["black_level_per_channel"], path)

    f_numbers = [float(r["f_number"]) for r in rows]
    focals = [float(r["focal_length_mm"]) for r in rows]
    if not _all_close(f_numbers):
        raise ValueError(
            f"{config.name}: f-number not constant within role: {f_numbers}"
        )
    if not _all_close(focals, abs_tol=1e-2):
        raise ValueError(
            f"{config.name}: focal length not constant within role: {focals}"
        )
    assert_aperture(config, f_numbers[0])


def _assert_black(blacks: list[float], path: Path) -> None:
    if len(blacks) != 4 or not all(
        math.isclose(b, 0.0, abs_tol=1e-6) for b in blacks
    ):
        raise ValueError(
            f"{path.name}: black_level_per_channel={blacks}, "
            f"expected {list(EXPECTED_BLACK)}"
        )


def _all_close(
    values: list[float], *, rel_tol: float = 1e-3, abs_tol: float = 1e-3
) -> bool:
    head = values[0]
    return all(
        math.isclose(head, v, rel_tol=rel_tol, abs_tol=abs_tol) for v in values[1:]
    )


def _as_float(value: Any, name: str, path: Path) -> float:
    if value is None or value == "":
        raise ValueError(f"{path.name}: missing {name}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        out = float(value)
    elif isinstance(value, str):
        out = _parse_numeric_string(value.strip().split()[0], name, path)
    else:
        raise ValueError(f"{path.name}: cannot parse {name}={value!r}")
    if not math.isfinite(out) or out <= 0:
        raise ValueError(f"{path.name}: {name}={out} is not a positive finite value")
    return out


def _parse_numeric_string(text: str, name: str, path: Path) -> float:
    """Parse ``1.25`` or ExifTool rationals like ``1/60``."""
    if "/" in text:
        num_s, den_s = text.split("/", 1)
        try:
            num, den = float(num_s), float(den_s)
        except ValueError as exc:
            raise ValueError(f"{path.name}: cannot parse {name}={text!r}") from exc
        if den == 0:
            raise ValueError(f"{path.name}: {name}={text!r} has zero denominator")
        return num / den
    try:
        return float(text)
    except ValueError as exc:
        raise ValueError(f"{path.name}: cannot parse {name}={text!r}") from exc


def _as_iso(value: Any, path: Path) -> int:
    if value is None or value == "":
        raise ValueError(f"{path.name}: missing ISO")
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError(f"{path.name}: empty ISO list")
        value = value[0]
    iso = int(value)
    if iso <= 0:
        raise ValueError(f"{path.name}: ISO={iso} is not positive")
    return iso


def _as_focal_mm(value: Any, path: Path) -> float:
    if value is None or value == "":
        raise ValueError(f"{path.name}: missing FocalLength")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        out = float(value)
    elif isinstance(value, str):
        match = _FOCAL_RE.search(value)
        out = float(match.group(1)) if match else float(value.strip().split()[0])
    else:
        raise ValueError(f"{path.name}: cannot parse FocalLength={value!r}")
    if not math.isfinite(out) or out <= 0:
        raise ValueError(
            f"{path.name}: FocalLength={out} is not a positive finite value"
        )
    return out


def load_mosaic(path: Path | str) -> np.ndarray:
    """One NEF as a float32 RGGB mosaic, with the black-level assertion but no ExifTool pass.

    For pixel-only steps (saturation, defect mask) that do not need shutter times.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"NEF file not found: {path}")
    mosaic, blacks, _white = _load_rggb_float32(path)
    _assert_black(blacks, path)
    return mosaic
