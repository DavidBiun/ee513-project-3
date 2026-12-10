"""Load and validate ``images/<set>/set.yaml`` (construction guide, Step 0).

Every script takes a set name. Nothing scene-specific is hard-coded.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROLES = ("eval", "demo", "budget")
FILTERS = ("none", "ND8")
REQUIRED_KEYS = (
    "name",
    "role",
    "folder",
    "aperture",
    "filter",
    "frames",
    "wb_patch",
    "crops",
    "patches",
    "operating_point",
)
# Optional keys. ``merge`` maps a frame role to the merge rendered for it in Step 14:
# M3 (per-site cuts) for static scenes, M3j (joint blocks) where something moves.
OPTIONAL_KEYS = ("merge",)
MERGE_METHODS = ("M1", "M2", "M3", "M3j")

# src/hdr/config.py -> parents[2] == repository root
REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class SetConfig:
    """One capture set: folder, roles, and the boxes later figures reuse."""

    name: str
    role: str
    folder: str
    aperture: float
    filter: str
    frames: dict[str, list[str]]
    wb_patch: str | list[int]
    crops: dict[str, list[int]] | None
    patches: list[Any] | None
    operating_point: str
    path: Path = field(repr=False)
    merge: dict[str, str] | None = None

    @property
    def folder_path(self) -> Path:
        folder = Path(self.folder)
        if folder.is_absolute():
            return folder
        return REPO_ROOT / folder


def repo_root() -> Path:
    return REPO_ROOT


def load_set(name: str, root: Path | None = None) -> SetConfig:
    """Load ``images/<name>/set.yaml`` under ``root`` (default: repo root)."""
    base = Path(root) if root is not None else REPO_ROOT
    path = base / "images" / name / "set.yaml"
    return load_set_file(path)


def load_set_file(path: Path | str) -> SetConfig:
    """Load one set file. Missing or illegal keys raise ``ValueError``."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"set file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must be a mapping")
    missing = [key for key in REQUIRED_KEYS if key not in raw]
    if missing:
        raise ValueError(f"{path} missing keys: {', '.join(missing)}")
    unknown = sorted(set(raw) - set(REQUIRED_KEYS) - set(OPTIONAL_KEYS))
    if unknown:
        raise ValueError(f"{path} unknown keys: {', '.join(unknown)}")
    frames = _require_frames(raw["frames"])
    return SetConfig(
        name=_require_str(raw["name"], "name"),
        role=_require_choice(raw["role"], "role", ROLES),
        folder=_require_str(raw["folder"], "folder"),
        aperture=_require_number(raw["aperture"], "aperture"),
        filter=_require_choice(raw["filter"], "filter", FILTERS),
        frames=frames,
        wb_patch=_require_wb_patch(raw["wb_patch"]),
        crops=_require_boxes(raw["crops"], "crops"),
        patches=_require_patches(raw["patches"]),
        operating_point=_require_str(raw["operating_point"], "operating_point"),
        path=path,
        merge=_require_merge(raw.get("merge"), frames),
    )


def assert_aperture(config: SetConfig, exif_aperture: float) -> None:
    """Raise if EXIF f-number does not match ``set.yaml`` aperture.

    Step 6: this catches a mislabeled folder (f/22 stand-in vs ND8 at f/11).
    """
    measured = float(exif_aperture)
    if not math.isfinite(measured) or not math.isclose(
        config.aperture, measured, rel_tol=1e-3, abs_tol=1e-3
    ):
        raise ValueError(
            f"{config.name}: set.yaml aperture f/{config.aperture:g} "
            f"disagrees with EXIF f/{measured:g}"
        )


def _require_str(value: Any, key: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return value


def _require_number(value: Any, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{key} must be a positive number")
    return number


def _require_choice(value: Any, key: str, choices: tuple[str, ...]) -> str:
    text = _require_str(value, key)
    if text not in choices:
        raise ValueError(f"{key} must be one of {', '.join(choices)}")
    return text


def _require_box(value: Any, key: str) -> list[int]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"{key} must be [y0, x0, y1, x1]")
    box = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"{key} coordinates must be integers")
        box.append(item)
    y0, x0, y1, x1 = box
    if y1 <= y0 or x1 <= x0:
        raise ValueError(f"{key} must have y1 > y0 and x1 > x0")
    return box


def _require_frames(value: Any) -> dict[str, list[str]]:
    if not isinstance(value, dict) or not value:
        raise ValueError("frames must be a non-empty mapping of role to filenames")
    frames: dict[str, list[str]] = {}
    for role, names in value.items():
        if not isinstance(role, str) or not role:
            raise ValueError("frame roles must be strings")
        if not isinstance(names, list) or not names:
            raise ValueError(f"frames.{role} must be a non-empty list of filenames")
        clean = []
        for name in names:
            if not isinstance(name, str) or not name:
                raise ValueError(f"frames.{role} entries must be filenames")
            clean.append(name)
        frames[role] = clean
    return frames


def _require_wb_patch(value: Any) -> str | list[int]:
    if value == "daylight":
        return value
    return _require_box(value, "wb_patch")


def _require_merge(value: Any, frames: dict[str, list[str]]) -> dict[str, str] | None:
    """``{role: method}``; every role must be a frame role, every method in MERGE_METHODS."""
    if value is None:
        return None
    if not isinstance(value, dict) or not value:
        raise ValueError("merge must be a non-empty mapping {role: method}")
    out = {}
    for role, method in value.items():
        if role not in frames:
            raise ValueError(f"merge role {role!r} is not a frame role")
        if method not in MERGE_METHODS:
            raise ValueError(f"merge method for {role!r} must be one of {', '.join(MERGE_METHODS)}")
        out[str(role)] = str(method)
    return out


def _require_boxes(value: Any, key: str) -> dict[str, list[int]] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a mapping of name to [y0, x0, y1, x1] or null")
    return {name: _require_box(box, f"{key}.{name}") for name, box in value.items()}


def _require_patches(value: Any) -> list[dict[str, Any]] | None:
    """Eval patches: ``{box: [y0, x0, y1, x1], ref: ref-short|ref-mid|ref-long}``."""
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError("patches must be a list or null")
    patches = []
    for index, item in enumerate(value):
        if not isinstance(item, dict) or "box" not in item or "ref" not in item:
            raise ValueError(f"patches[{index}] needs box and ref")
        ref = _require_str(item["ref"], f"patches[{index}].ref")
        patches.append({"box": _require_box(item["box"], f"patches[{index}].box"), "ref": ref})
    return patches
