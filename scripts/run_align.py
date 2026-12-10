"""Step 7: measure every frame against one session target, and flag blurred frames.

Outputs ``validation/alignment.json``: per frame, the shift to apply (mosaic px,
warpAffine convention), its tile spread and trust flag, and the sharpness ratio
against frames of the same exposure. All roles share the target, so brackets and
reference stacks end up in one coordinate frame. Frames are loaded one at a time.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hdr import align  # noqa: E402
from hdr.config import assert_aperture, load_set  # noqa: E402
from hdr.io import EXPECTED_ISO, exif_table, frame_paths, load_mosaic  # noqa: E402

ROLES = ["bookend", "bracket_A", "bracket_B", "ref_1_60s", "ref_1_4s", "ref_4s", "ref_30s", "moving"]
NO_BLUR_CHECK = {"moving"}  # the scene itself changes between these frames


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--set", default="bracket_03_night_eval")
    p.add_argument("--roles", nargs="*", default=ROLES)
    p.add_argument("--target-role", default="ref_4s")
    p.add_argument("--target-n", type=int, default=6, help="first N target-role frames not listed as dim")
    p.add_argument(
        "--target-files",
        nargs="*",
        default=None,
        help="exact target frames (file names in --target-role); overrides --target-n. Use one "
        "sharp frame when the candidates are not co-registered (bracket_02_night: the bookends "
        "sit at two positions ~4.7 px apart, so their mean is a double image)",
    )
    p.add_argument(
        "--max-spread",
        type=float,
        default=align.MAX_SPREAD_PX,
        help=f"trust limit on the tile spread, mosaic px (default {align.MAX_SPREAD_PX}); recorded in the JSON",
    )
    p.add_argument("--out", default=str(ROOT / "validation" / "alignment.json"))
    p.add_argument(
        "--cache",
        default=str(ROOT / "validation" / "align_cache"),
        help="per-frame records and the target are cached here, so a stopped run resumes",
    )
    a = p.parse_args()

    config = load_set(a.set, root=ROOT)
    dim = set(config.frames.get("dim", []))

    # One EXIF pass per role: nominal times plus the same camera checks as load_bracket.
    rows: dict[str, list[dict]] = {}
    for role in a.roles:
        rows[role] = exif_table(frame_paths(config, role))
        for row in rows[role]:
            if int(row["iso"]) != EXPECTED_ISO:
                raise ValueError(f"{row['file']}: ISO {row['iso']}")
            assert_aperture(config, float(row["f_number"]))

    # Target: mean radiance of the first steady frames of the target role.
    t_all = [r for r in exif_table(frame_paths(config, a.target_role)) if r["file"] not in dim]
    if a.target_files:
        want = list(a.target_files)
        t_rows = [r for r in t_all if r["file"] in want]
        missing = sorted(set(want) - {r["file"] for r in t_rows})
        if missing:
            raise SystemExit(f"--target-files not in {a.target_role} (or marked dim): {missing}")
    else:
        t_rows = t_all[: a.target_n]
    cache = Path(a.cache) / config.name
    cache.mkdir(parents=True, exist_ok=True)
    target_key = "_".join(r["file"].split("_")[-1].split(".")[0] for r in t_rows)
    target_file = cache / f"target_{target_key}.npy"
    if target_file.is_file():
        target = np.load(target_file)
    else:
        target = align.make_target(
            [align.gr_plane(load_mosaic(r["path"])) for r in t_rows], [r["nominal_t"] for r in t_rows]
        )
        np.save(target_file, target)
    print(f"target: mean of {len(t_rows)} {a.target_role} frames", flush=True)

    tiles_by_t: dict[float, list] = {}
    records: list[dict] = []
    for role in a.roles:
        for row in rows[role]:
            t = float(row["nominal_t"])
            key = round(t, 6)
            if key not in tiles_by_t:
                tiles_by_t[key] = align.pick_tiles(target, t)
            hit = cache / f"{target_key}__{row['file']}.json"
            if hit.is_file():
                rec = json.loads(hit.read_text(encoding="utf-8"))
            else:
                rec = align.measure_frame(
                    align.gr_plane(load_mosaic(row["path"])), t, target, tiles=tiles_by_t[key]
                )
                hit.write_text(json.dumps(rec), encoding="utf-8")
            rec.update(file=row["file"], role=role, nominal_t=t, magnitude=float(np.hypot(rec["dx"], rec["dy"])))
            records.append(rec)
        print(f"  {role}: {len(rows[role])} frames", flush=True)

    # Trust from the cached measurement, re-judged with this run's spread limit.
    for r in records:
        r["trusted"] = bool(
            r["n_tiles"] >= align.MIN_TILES
            and r["spread"] is not None
            and r["spread"] <= a.max_spread
        )

    align.flag_blur([r for r in records if r["role"] not in NO_BLUR_CHECK])
    for r in records:
        r.setdefault("sharp_ratio", None)
        r.setdefault("blurred", False)

    by_role, roles_out = {}, {}
    for role in a.roles:
        recs = [r for r in records if r["role"] == role]
        good = [r for r in recs if r["trusted"] and not r["blurred"]]
        by_role[role] = {
            "n_frames": len(recs),
            "n_trusted": sum(r["trusted"] for r in recs),
            "n_blurred": sum(r["blurred"] for r in recs),
            "max_shift_px": max((r["magnitude"] for r in good), default=None),
            "median_spread_px": float(np.median([r["spread"] for r in good])) if good else None,
        }
        roles_out[role] = {"frames": recs}
    usable = [r for r in records if r["trusted"] and not r["blurred"] and r["role"] != "moving"]
    payload = {
        "set": config.name,
        "method": (
            "Each frame measured directly against one target (mean Gr radiance of "
            f"{len(t_rows)} {a.target_role} frame(s) not marked dim"
            f"{', chosen by --target-files' if a.target_files else ''}); no chaining. Upsampled phase "
            "correlation (scikit-image) in log DN on up to "
            f"{align.MAX_TILES} textured Gr tiles of {align.TILE_PX} px that are above "
            f"{align.MIN_TILE_DN:.0f} DN and below {align.HI_FRACTION:.0%} of Gr saturation at the "
            "frame's exposure. Shift = median over tiles; spread = largest tile IQR. Trusted when "
            f">= {align.MIN_TILES} tiles and spread <= {a.max_spread} px; untrusted frames are "
            f"not warped. Blurred when tile sharpness < {align.BLUR_RATIO} of its exposure group "
            "(median for 3+ frames, maximum for 2). Per-plane warp only at >= "
            f"{align.SKIP_PX} px."
        ),
        "target": {"role": a.target_role, "files": [r["file"] for r in t_rows]},
        "max_spread_px": a.max_spread,
        "max_shift_px": max((r["magnitude"] for r in usable), default=None),
        "blurred": [r["file"] for r in records if r["blurred"]],
        "untrusted": [r["file"] for r in records if not r["trusted"]],
        "by_role": by_role,
        "roles": roles_out,
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for role, s in by_role.items():
        print(f"{role:10s} n={s['n_frames']:2d} trusted={s['n_trusted']:2d} blurred={s['n_blurred']} "
              f"max={s['max_shift_px']} spread={s['median_spread_px']}")
    print("blurred:", payload["blurred"])
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
