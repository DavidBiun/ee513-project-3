"""Bracket loading, EXIF table, and camera assertions (Step 6)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from hdr.config import SetConfig


def load_bracket(config: SetConfig, role: str) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Load one frame role as a float32 RGGB stack and an EXIF row per file.

    Asserts ISO 100, black level 0, and a constant f-number and focal length.
    The f-number must match ``config.aperture``.
    """
    raise NotImplementedError("hdr.io.load_bracket")


def exif_table(paths: list[Path]) -> list[dict[str, Any]]:
    """File, nominal shutter time, ISO, f-number, focal length, black, white, NEF compression."""
    raise NotImplementedError("hdr.io.exif_table")
