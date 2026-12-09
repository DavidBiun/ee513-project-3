"""Table: headline ablation on bracket B, operating point, and sensitivity (Step 21, item 7)."""

from __future__ import annotations

import argparse


def main() -> int:
    parser = argparse.ArgumentParser(description="Ablation table for B1-B3 and M1-M3e.")
    parser.add_argument("--set", required=True, help="Set name under images/")
    parser.parse_args()
    raise NotImplementedError("scripts/fig_ablation.py is a stub")


if __name__ == "__main__":
    main()
