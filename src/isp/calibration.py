# Vendored from project_2/src/isp/calibration.py (course repo 6355499).
"""Project 1 constants and derived correction maps for the D5200 ISP.

Numbers come from project_1/results.json and the datasheet (WB gains, XYZ CCM).
Shading and defective-pixel maps are built once from the Project 1 flats / darks
and cached under this repo's calibration/.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from isp.io import align_to_rggb, load_raw

# Repo layout: src/isp/calibration.py -> parents[2] == this repository root
PROJECT2_ROOT = Path(__file__).resolve().parents[2]
CALIB_DIR = PROJECT2_ROOT / "calibration"
DEFAULTS_PATH = CALIB_DIR / "d5200_defaults.json"
MAPS_PATH = CALIB_DIR / "d5200_maps.npz"

# Optional rebuild inputs: Project 1 flats/darks when this repo sits beside
# project_1 in the course tree. Normal reproduction uses shipped d5200_maps.npz.
_COURSE_ROOT = PROJECT2_ROOT.parent
P1_IMAGES = _COURSE_ROOT / "project_1" / "images" / "nikon_d5200"
FLAT_PATHS = [
    P1_IMAGES / "assignment_04_color_references" / "incandescent_ref.NEF",
]
DARK_DIR = P1_IMAGES / "assignment_03_darks"

# Camera RGB -> XYZ, fluorescent chart 01 (project_1/readme.md).
CCM_XYZ = np.array(
    [
        [1.3650, 0.7457, 0.2409],
        [0.4919, 1.9515, 0.0065],
        [0.0272, -0.3842, 2.3530],
    ],
    dtype=float,
)

# sRGB primaries, D65 (same as imaging.psu.SRGB_TO_XYZ).
SRGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=float,
)


@dataclass
class Calibration:
    """Everything the classical pipeline needs for one camera."""

    camera: str = "AF-S DX VR Zoom-Nikkor 18-55mm f/3.5-5.6G"
    cfa_pattern: str = "RGGB"
    black_level_dn: float = 0.0
    white_level_dn: float = 16383.0
    wb_gains: tuple[float, float, float] = (1.578, 1.0, 2.961)
    ccm_xyz: np.ndarray = field(default_factory=lambda: CCM_XYZ.copy())
    conversion_gain_dn_per_e: float = 0.4423
    read_noise_e: float = 2.274
    # Full-res RGGB mosaics; None until ensure_maps() has been called.
    shading_mosaic: np.ndarray | None = None
    defective_mask: np.ndarray | None = None
    defective_threshold_dn: float = 0.0
    n_defective: int = 0

    @property
    def ccm_linear_srgb(self) -> np.ndarray:
        """Camera RGB -> linear sRGB: inv(SRGB_TO_XYZ) @ CCM_XYZ."""
        return np.linalg.inv(SRGB_TO_XYZ) @ np.asarray(self.ccm_xyz, dtype=float)

    def to_jsonable(self) -> dict:
        d = asdict(self)
        d["wb_gains"] = list(self.wb_gains)
        d["ccm_xyz"] = np.asarray(self.ccm_xyz).tolist()
        d.pop("shading_mosaic", None)
        d.pop("defective_mask", None)
        return d


def default_calibration() -> Calibration:
    """Scalars from Project 1; maps loaded from cache if present."""
    cal = Calibration()
    if DEFAULTS_PATH.is_file():
        data = json.loads(DEFAULTS_PATH.read_text(encoding="utf-8"))
        cal.camera = data.get("camera", cal.camera)
        cal.cfa_pattern = data.get("cfa_pattern", cal.cfa_pattern)
        cal.black_level_dn = float(data["black_level_dn"])
        cal.white_level_dn = float(data["white_level_dn"])
        cal.wb_gains = tuple(float(g) for g in data["wb_gains"])
        cal.ccm_xyz = np.asarray(data["ccm_xyz"], dtype=float)
        cal.conversion_gain_dn_per_e = float(data["conversion_gain_dn_per_e"])
        cal.read_noise_e = float(data["read_noise_e"])
    _try_load_maps(cal)
    return cal


def save_defaults(cal: Calibration, path: Path = DEFAULTS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cal.to_jsonable(), indent=2) + "\n", encoding="utf-8")


def _try_load_maps(cal: Calibration) -> bool:
    if not MAPS_PATH.is_file():
        return False
    data = np.load(MAPS_PATH)
    cal.shading_mosaic = data["shading_mosaic"]
    cal.defective_mask = data["defective_mask"].astype(bool)
    cal.defective_threshold_dn = float(data["defective_threshold_dn"])
    cal.n_defective = int(data["n_defective"])
    return True


def ensure_maps(
    cal: Calibration | None = None,
    *,
    force: bool = False,
    hot_sigma: float = 8.0,
) -> Calibration:
    """Load or rebuild shading + defective-pixel maps and attach them to `cal`."""
    cal = cal or default_calibration()
    if not force and _try_load_maps(cal):
        return cal

    missing = [p for p in [*FLAT_PATHS, DARK_DIR] if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(
            "Cannot rebuild shading/defective maps; missing Project 1 sources:\n  "
            + "\n  ".join(str(p) for p in missing)
            + f"\nShip or restore {MAPS_PATH.name} under calibration/, "
            "or run beside project_1 with force=True."
        )

    shading = _build_shading_mosaic(FLAT_PATHS, cal.black_level_dn, cal.white_level_dn)
    mask, threshold = _build_defective_mask(DARK_DIR, hot_sigma=hot_sigma)

    # Align shapes: trim to the shared even size.
    h = min(shading.shape[0], mask.shape[0]) // 2 * 2
    w = min(shading.shape[1], mask.shape[1]) // 2 * 2
    shading = shading[:h, :w]
    mask = mask[:h, :w]

    cal.shading_mosaic = shading
    cal.defective_mask = mask
    cal.defective_threshold_dn = float(threshold)
    cal.n_defective = int(mask.sum())

    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        MAPS_PATH,
        shading_mosaic=shading,
        defective_mask=mask.astype(np.uint8),
        defective_threshold_dn=np.asarray(threshold),
        n_defective=np.asarray(cal.n_defective),
    )
    save_defaults(cal)
    return cal


def _build_shading_mosaic(
    paths: list[Path],
    black: float,
    white: float,
) -> np.ndarray:
    """Per-Bayer-channel flat field, normalized so the center of each channel is 1."""
    stacks = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"flat field missing: {path}")
        mosaic, layout, file_black, _, _as_shot = load_raw(path)
        mosaic, _ = align_to_rggb(mosaic, layout)
        # Prefer Project 1 black (0 for this body); file black is usually the same.
        level = black if black is not None else file_black
        stacks.append(np.clip((mosaic.astype(float) - level) / (white - level), 0, None))

    mean = np.mean(stacks, axis=0)
    h, w = mean.shape
    cy0, cy1 = int(0.45 * h), int(0.55 * h)
    cx0, cx1 = int(0.45 * w), int(0.55 * w)

    gain = np.empty_like(mean)
    for r in (0, 1):
        for c in (0, 1):
            plane = mean[r::2, c::2]
            center = plane[cy0 // 2 : cy1 // 2, cx0 // 2 : cx1 // 2].mean()
            gain[r::2, c::2] = plane / max(float(center), 1e-8)

    # Clip pathological edges; keep the map near 1 at center.
    return np.clip(gain, 0.05, None)


def _build_defective_mask(dark_dir: Path, hot_sigma: float = 8.0) -> tuple[np.ndarray, float]:
    """Hot / stuck pixels from the median of Project 1 dark frames."""
    paths = sorted(dark_dir.glob("*.NEF"))
    if not paths:
        raise FileNotFoundError(f"no dark frames in {dark_dir}")

    aligned = []
    for path in paths:
        mosaic, layout, _, _, _as_shot = load_raw(path)
        mosaic, _ = align_to_rggb(mosaic, layout)
        aligned.append(mosaic.astype(np.float64))

    # Trim to common even shape.
    h = min(a.shape[0] for a in aligned) // 2 * 2
    w = min(a.shape[1] for a in aligned) // 2 * 2
    stack = np.stack([a[:h, :w] for a in aligned], axis=0)
    median = np.median(stack, axis=0)

    # Robust threshold on the dark median; D5200 blacks are already subtracted to ~0.
    mad = np.median(np.abs(median - np.median(median)))
    sigma = 1.4826 * mad if mad > 0 else float(median.std())
    threshold = float(np.median(median) + hot_sigma * sigma)
    # Also catch stuck-bright pixels that sit far above a hard DN floor.
    threshold = max(threshold, 32.0)
    mask = median > threshold
    return mask, threshold
