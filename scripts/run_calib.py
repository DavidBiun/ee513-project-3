"""Step 6, item 2: empirical per-channel saturation and the defect / hot-pixel mask.

Outputs (in validation/):
  saturation.json    per-channel levels from the eval set, plus a cross-check on other sets
  defect_mask.npz    union of the Project 1 defect map and hot pixels in the lens-cap darks
  defect_mask.json   counts for the report
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hdr.calib import (  # noqa: E402
    defect_mask,
    defect_summary,
    load_project1_defects,
    save_defect_mask,
    save_saturation,
    saturation_from_frames,
)
from hdr.config import load_set  # noqa: E402
from hdr.io import frame_paths, load_mosaic  # noqa: E402

_MS = re.compile(r"_t(\d{5})ms_")


def _clipping_frames(set_name: str, role: str, min_ms: int):
    """Frames of ``role`` with nominal time >= min_ms (from the file name), loaded lazily."""
    config = load_set(set_name, root=ROOT)
    for path in frame_paths(config, role):
        m = _MS.search(path.name)
        if m and int(m.group(1)) >= min_ms:
            yield f"{set_name}/{path.name}", load_mosaic(path)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--set", default="bracket_03_night_eval", help="Set that defines the levels and holds the darks")
    p.add_argument("--saturation-role", default="bracket_A")
    p.add_argument("--min-ms", type=int, default=8000, help="Only frames this long or longer are scanned for pile-ups")
    p.add_argument("--check-sets", nargs="*", default=["bracket_01_cloudy_day", "bracket_02_night"])
    p.add_argument("--check-role", default="bracket")
    p.add_argument("--dark-role", default="dark")
    p.add_argument("--threshold-dn", type=float, default=32.0)
    p.add_argument("--project1-maps", default=str(ROOT / "calibration" / "d5200_maps.npz"))
    p.add_argument("--out", default=str(ROOT / "validation"))
    a = p.parse_args()
    out = Path(a.out)

    # Saturation: levels from the eval set; other sets only as a cross-check.
    levels, report = saturation_from_frames(list(_clipping_frames(a.set, a.saturation_role, a.min_ms)))
    checks = {}
    for name in a.check_sets:
        try:
            lv, rep = saturation_from_frames(list(_clipping_frames(name, a.check_role, a.min_ms)))
            checks[name] = {"levels": lv, "source_frame": rep["source_frame"]}
        except Exception as exc:  # a set that never clips in a channel is reported, not fatal
            checks[name] = {"error": str(exc)}
    report["cross_check"] = checks
    report["metadata_white_level"] = 16383
    save_saturation(out / "saturation.json", levels, report)
    print("saturation:", levels)
    for name, c in checks.items():
        print(f"  check {name}:", c.get("levels", c.get("error")))

    # Defects: Project 1 map OR hot in every lens-cap dark.
    config = load_set(a.set, root=ROOT)
    darks = [load_mosaic(pth) for pth in frame_paths(config, a.dark_role)]
    p1 = load_project1_defects(a.project1_maps)
    mask = defect_mask(darks, a.threshold_dn, project1=p1)
    summary = defect_summary(darks, p1, a.threshold_dn)
    summary["darks"] = [pth.name for pth in frame_paths(config, a.dark_role)]
    save_defect_mask(out / "defect_mask.npz", mask, summary)
    print("defects:", {k: summary[k] for k in ("project1_defects", "hot_in_all_darks", "hot_in_one_dark_only", "overlap_with_project1", "union")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
