"""One-command reproduction (Step 21).

    python scripts/reproduce.py --sample
    python scripts/reproduce.py --set bracket_02_night
    python scripts/reproduce.py --report

``--report`` regenerates every figure in ``report/report.tex`` from the committed JSON
and the ``outputs/`` renders; ``fig_joint_moving.py`` and ``fig_failure_mertens_rings.py``
also re-read the NEFs (pass ``--skip-raw`` to leave them out).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Report figures, in report order: (script, extra args, needs NEFs).
REPORT_FIGURES = (
    ("fig_linearity_times.py", [], False),
    ("fig_noise_ratio.py", [], False),
    ("fig_repeatability_report.py", [], False),
    ("fig_joint_moving.py", [], True),
    ("fig_tonemap.py", ["--set", "bracket_02_night", "--role", "bracket_full"], False),
    ("fig_demo_pair.py", [], False),
    ("fig_failure_mertens_rings.py", [], True),
    ("fig_failure_edge_fringe.py", [], False),
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Regenerate Project 3 figures.")
    parser.add_argument("--set", default=None, help="Set name under images/")
    parser.add_argument("--sample", action="store_true", help="Use the committed sample crop")
    parser.add_argument("--report", action="store_true", help="Regenerate every report figure")
    parser.add_argument("--skip-raw", action="store_true", help="With --report: skip figures that re-read NEFs")
    args = parser.parse_args()
    if not (args.sample or args.set or args.report):
        parser.error("pass --sample, --set NAME or --report")

    py = sys.executable
    if args.report:
        for script, extra, needs_raw in REPORT_FIGURES:
            if needs_raw and args.skip_raw:
                print(f"skip {script} (needs NEFs)")
                continue
            print(f"run {script}", flush=True)
            subprocess.check_call([py, str(ROOT / "scripts" / script), *extra], cwd=ROOT)
        print("report figures regenerated in validation/")
        return 0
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
