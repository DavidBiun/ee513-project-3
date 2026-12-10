"""Build the committed sample crop from the eval bracket (Step 21)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from hdr.config import load_set
from hdr.io import bracket_rows, iter_mosaics

# 512×512 even crop near mid-frame texture (wall / midtones).
Y0, X0, SIZE = 1600, 2400, 512


def main() -> int:
    config = load_set("bracket_03_night_eval", root=ROOT)
    paths, rows = bracket_rows(config, "bracket_B", skip=set(config.frames.get("blurred", [])))
    times_doc = json.loads((ROOT / "validation" / "shutter_times.json").read_text(encoding="utf-8"))
    times = np.asarray(times_doc["merge_times_s"]["bracket_B"], dtype=np.float64)
    if len(times) != len(paths):
        times = np.array([float(r["nominal_t"]) for r in rows], dtype=np.float64)

    levels = json.loads((ROOT / "validation" / "saturation.json").read_text(encoding="utf-8"))["levels"]
    defect_full = np.load(ROOT / "validation" / "defect_mask.npz")["defect_mask"]
    defect = defect_full[Y0 : Y0 + SIZE, X0 : X0 + SIZE]
    wb = json.loads((ROOT / "outputs" / "bracket_03_night_eval" / "wb_gains.json").read_text(encoding="utf-8"))

    mosaics = []
    exif = []
    for path, row, t in zip(paths, rows, times, strict=True):
        frame = next(iter_mosaics([path]))
        mosaics.append(frame[Y0 : Y0 + SIZE, X0 : X0 + SIZE].astype(np.float32))
        exif.append(
            {
                "file": row["file"],
                "nominal_t": float(row["nominal_t"]),
                "estimated_t": float(t),
                "iso": int(row["iso"]),
                "f_number": float(row["f_number"]),
            }
        )
        print(f"  crop {row['file']}", flush=True)
        del frame

    out = ROOT / "sample"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "bracket.npz",
        mosaics=np.stack(mosaics, axis=0),
        times_s=times,
        levels=np.array([levels["R"], levels["Gr"], levels["Gb"], levels["B"]], dtype=np.float64),
        defect=defect.astype(bool),
        wb_gains=np.array(wb["gains"], dtype=np.float64),
        crop_box=np.array([Y0, X0, Y0 + SIZE, X0 + SIZE], dtype=np.int32),
        source_set="bracket_03_night_eval",
        source_role="bracket_B",
    )
    (out / "exif.json").write_text(json.dumps(exif, indent=2) + "\n", encoding="utf-8")
    (out / "README.md").write_text(
        "# Sample bracket\n\n"
        f"512×512 crop `[{Y0}, {X0}, {Y0 + SIZE}, {X0 + SIZE}]` of "
        "`bracket_03_night_eval` / `bracket_B` (all exposures), as `bracket.npz` "
        "plus `exif.json`. Used by `python -m hdr sample --out ...` and "
        "`scripts/reproduce.py --sample`.\n",
        encoding="utf-8",
    )
    print(f"wrote {out / 'bracket.npz'} ({len(mosaics)} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
