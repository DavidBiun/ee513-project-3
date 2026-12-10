"""End-to-end timing (Step 19).

``python -m hdr <set>`` run ``--runs`` times (first run discarded as warm-up);
mean ± std of end-to-end time and of each stage in ``run.json``. ``--set sample``
(default) times the committed 512×512 crop; a set name times the full-resolution
bracket (NEF decode included). Full-resolution tone-map and Mertens times are read
from the Step 15/16 outputs, not typed in. Hardware: AMD Ryzen 9 5900XT, CPU only.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Time the HDR pipeline.")
    parser.add_argument("--set", default="sample", help="sample (default) or a set name")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--out", default=str(ROOT / "validation" / "latency.json"))
    args = parser.parse_args()

    sample = ROOT / "sample" / "bracket.npz"
    if args.set == "sample" and not sample.is_file():
        subprocess.check_call([sys.executable, str(ROOT / "scripts" / "make_sample.py")], cwd=ROOT)

    times = []
    last_run: dict = {}
    stage_sums: dict[str, list[float]] = {}
    for i in range(args.runs):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            t0 = time.perf_counter()
            env = {**dict(__import__("os").environ), "PYTHONPATH": str(ROOT / "src")}
            subprocess.check_call(
                [sys.executable, "-m", "hdr", args.set, "--out", str(out), "--tonemap", "local"],
                cwd=ROOT,
                env=env,
            )
            elapsed = (time.perf_counter() - t0) * 1000.0
            run = json.loads((out / "run.json").read_text(encoding="utf-8"))
            last_run = run
            if i == 0:
                continue  # discard warm-up
            times.append(elapsed)
            for k, v in (run.get("timings_ms") or {}).items():
                stage_sums.setdefault(k, []).append(float(v))

    def mean_std(xs: list[float]) -> list[float]:
        if len(xs) < 2:
            return [float(xs[0]), 0.0] if xs else [0.0, 0.0]
        return [float(statistics.mean(xs)), float(statistics.stdev(xs))]

    stages = {k: mean_std(v) for k, v in stage_sums.items()}
    slowest = max(stages.items(), key=lambda kv: kv[1][0]) if stages else ("none", [0.0, 0.0])
    payload = {
        "hardware": "AMD Ryzen 9 5900XT, CPU only",
        "target": (
            "sample/bracket.npz (512×512 × N frames, no NEF decode)"
            if args.set == "sample"
            else f"{args.set} / {last_run.get('role')} at full resolution (6036×4020 mosaic)"
        ),
        "n_frames": len(last_run.get("times_s") or []),
        "n_runs_total": args.runs,
        "n_runs_reported": len(times),
        "end_to_end_ms": mean_std(times),
        "stages_ms": stages,
        "slowest_stage": slowest[0],
        "slowest_stage_ms": slowest[1],
        "full_res_notes": _full_res_notes(),
    }
    out = Path(args.out)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"end-to-end {payload['end_to_end_ms'][0]:.0f}±{payload['end_to_end_ms'][1]:.0f} ms; "
        f"slowest {slowest[0]} {slowest[1][0]:.0f}±{slowest[1][1]:.0f} ms"
    )
    print(f"wrote {out}")
    return 0


def _full_res_notes() -> dict:
    """Step 15/16 full-resolution times, read from their outputs (eval set, bracket B)."""
    role_dir = ROOT / "outputs" / "bracket_03_night_eval" / "bracket_B"
    notes: dict = {"image_size_px": [6036, 4020]}
    tm = role_dir / "tonemap.json"
    if tm.is_file():
        timing = json.loads(tm.read_text(encoding="utf-8")).get("timing_ms", {})
        notes["tonemap_reinhard_ms"] = [round(x) for x in timing.get("global_ms", [])]
        notes["tonemap_durand_ms"] = [round(x) for x in timing.get("local_ms", [])]
    me = role_dir / "mertens.json"
    if me.is_file():
        timing = json.loads(me.read_text(encoding="utf-8")).get("timing_ms", {})
        notes["mertens_render_12_frames_ms"] = round(timing.get("render_all_frames", 0.0))
        notes["mertens_fuse_ms"] = round(timing.get("fuse", 0.0))
    return notes


if __name__ == "__main__":
    raise SystemExit(main())
