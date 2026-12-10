"""Step 15: tone-map Step 14 radiance to display PNGs (global + local).

Reads ``outputs/<set>/<role>/radiance.npy``, writes ``tonemap_{global,local}.png``,
``tonemap.json``, and refreshes ``validation/tonemap_params.json``. Times both
operators on the full frame after a warm-up.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from hdr.config import load_set  # noqa: E402
from hdr.tonemap import durand, params_dict, reinhard, to_uint8  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", default="bracket_03_night_eval")
    parser.add_argument("--role", default="bracket_B")
    parser.add_argument("--out-root", default=str(ROOT / "outputs"))
    parser.add_argument("--params-out", default=str(ROOT / "validation" / "tonemap_params.json"))
    parser.add_argument("--timing-runs", type=int, default=3, help="timed runs after one warm-up")
    args = parser.parse_args()

    load_set(args.set, root=ROOT)  # validate set.yaml
    role_dir = Path(args.out_root) / args.set / args.role
    radiance_path = role_dir / "radiance.npy"
    if not radiance_path.is_file():
        raise SystemExit(f"missing {radiance_path}; run scripts/run_color.py first")

    print(f"load {radiance_path}...", flush=True)
    rgb = np.load(radiance_path)
    print(f"  shape {rgb.shape} dtype {rgb.dtype}", flush=True)

    print("Reinhard (global)...", flush=True)
    global_img, global_meta = reinhard(rgb, return_meta=True)
    print(
        f"  stops(0.1–99.9)={global_meta['stops_0.1_to_99.9']:.2f}  "
        f"L_w={global_meta['L_w']:.4f}  L_max={global_meta['L_max']:.3e}",
        flush=True,
    )

    print("Durand (local)...", flush=True)
    local_img, local_meta = durand(rgb, return_meta=True)
    print(
        f"  k={local_meta['k']:.4f}  base_span={local_meta['base_span_decades']:.3f} decades  "
        f"sigma_s={local_meta['sigma_s_px']:.1f}px",
        flush=True,
    )

    g_path = role_dir / "tonemap_global.png"
    l_path = role_dir / "tonemap_local.png"
    cv2.imwrite(str(g_path), to_uint8(global_img)[:, :, ::-1])
    cv2.imwrite(str(l_path), to_uint8(local_img)[:, :, ::-1])
    print(f"wrote {g_path.name}, {l_path.name}", flush=True)

    timing = _time_operators(rgb, n_runs=args.timing_runs)
    print(
        f"timing (n={timing['n_runs']} after warm-up): "
        f"global {timing['global_ms'][0]:.0f}±{timing['global_ms'][1]:.0f} ms, "
        f"local {timing['local_ms'][0]:.0f}±{timing['local_ms'][1]:.0f} ms",
        flush=True,
    )

    params = params_dict()
    Path(args.params_out).write_text(json.dumps(params, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.params_out}", flush=True)

    report = {
        "set": args.set,
        "role": args.role,
        "radiance": str(radiance_path.relative_to(ROOT)).replace("\\", "/"),
        "params": params,
        "global": global_meta,
        "local": local_meta,
        "timing_ms": timing,
        "outputs": {
            "global_png": str(g_path.relative_to(ROOT)).replace("\\", "/"),
            "local_png": str(l_path.relative_to(ROOT)).replace("\\", "/"),
        },
        "ship_decision": (
            "deferred until bracket_02_night and bracket_01_cloudy_day have "
            "alignment, effective times, and Step 14 (see Step 18). "
            "CLI default remains --tonemap local; revisit after demo-set crops."
        ),
    }
    report_path = role_dir / "tonemap.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {report_path}", flush=True)
    return 0


def _time_operators(rgb: np.ndarray, n_runs: int = 3) -> dict:
    """Warm-up once, then mean ± std of ``n_runs`` full-frame passes."""
    reinhard(rgb)
    durand(rgb)
    g_times: list[float] = []
    l_times: list[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        reinhard(rgb)
        g_times.append((time.perf_counter() - t0) * 1000.0)
        t0 = time.perf_counter()
        durand(rgb)
        l_times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "n_runs": n_runs,
        "global_ms": [float(np.mean(g_times)), float(np.std(g_times, ddof=1) if n_runs > 1 else 0.0)],
        "local_ms": [float(np.mean(l_times)), float(np.std(l_times, ddof=1) if n_runs > 1 else 0.0)],
        "shape": list(rgb.shape),
    }


if __name__ == "__main__":
    raise SystemExit(main())
