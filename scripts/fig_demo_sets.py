"""Figure: day and evening results, plus f/22 vs ND8 (Step 21, item 12; Steps 18 and 22)."""

from __future__ import annotations

import argparse


def main() -> int:
    parser = argparse.ArgumentParser(description="Demonstration-set figures.")
    parser.add_argument("--set", required=True, help="Set name under images/")
    parser.parse_args()
    raise NotImplementedError("scripts/fig_demo_sets.py is a stub")


if __name__ == "__main__":
    main()
