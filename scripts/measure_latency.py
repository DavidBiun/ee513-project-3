"""End-to-end timing (Step 19).

Ten runs, first discarded. Report mean and sample std of the total and of
each stage: NEF decode, align, time estimation, merge, demosaic + color,
tone map, write. Full-resolution bracket (state N and 6036x4020) and a
1024^2 crop. Hardware: AMD Ryzen 9 5900XT, CPU only. Name the slowest stage.
"""

from __future__ import annotations

import argparse


def main() -> int:
    parser = argparse.ArgumentParser(description="Time the HDR pipeline.")
    parser.add_argument("--set", required=True, help="Set name under images/")
    parser.parse_args()
    raise NotImplementedError("scripts/measure_latency.py is a stub")


if __name__ == "__main__":
    main()
