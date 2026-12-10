"""One-command reproduction (Step 21).

    python scripts/reproduce.py --sample
    python scripts/reproduce.py --set bracket_02_night
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Regenerate Project 3 figures.")
    parser.add_argument("--set", default=None, help="Set name under images/")
    parser.add_argument("--sample", action="store_true", help="Use the committed sample crop")
    args = parser.parse_args()
    if not args.sample and not args.set:
        parser.error("pass --sample or --set NAME")

    py = sys.executable
    if args.sample:
        sample = ROOT / "sample" / "bracket.npz"
        if not sample.is_file():
            print("building sample/bracket.npz...", flush=True)
            subprocess.check_call([py, str(ROOT / "scripts" / "make_sample.py")], cwd=ROOT)
        out = ROOT / "validation" / "sample_run"
        subprocess.check_call(
            [py, "-m", "hdr", "sample", "--out", str(out), "--tonemap", "local"],
            cwd=ROOT,
            env={**dict(**{k: v for k, v in __import__("os").environ.items()}), "PYTHONPATH": str(ROOT / "src")},
        )
        print(f"sample run -> {out}")
        return 0

    # Demo / eval set: regenerate tone-map + mertens crop figures if outputs exist.
    set_name = args.set
    role = "bracket_full" if set_name != "bracket_03_night_eval" else "bracket_B"
    role_dir = ROOT / "outputs" / set_name / role
    if not (role_dir / "radiance.npy").is_file():
        raise SystemExit(f"missing {role_dir / 'radiance.npy'}; run run_color.py first")
    subprocess.check_call(
        [py, str(ROOT / "scripts" / "run_tonemap.py"), "--set", set_name, "--role", role, "--timing-runs", "1"],
        cwd=ROOT,
    )
    if (role_dir / "tonemap_local.png").is_file():
        subprocess.check_call(
            [py, str(ROOT / "scripts" / "fig_tonemap.py"), "--set", set_name, "--role", role],
            cwd=ROOT,
        )
    if (role_dir / "mertens.png").is_file():
        subprocess.check_call(
            [py, str(ROOT / "scripts" / "fig_mertens.py"), "--set", set_name, "--role", role],
            cwd=ROOT,
        )
        subprocess.check_call(
            [py, str(ROOT / "scripts" / "fig_demo_sets.py"), "--set", set_name, "--role", role],
            cwd=ROOT,
        )
    print(f"reproduced figures for {set_name}/{role}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
