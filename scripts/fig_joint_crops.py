"""Figure: joint vs per-channel clipping crops (Step 21, item 9; Step 11)."""

from __future__ import annotations

import argparse


def main() -> int:
    parser = argparse.ArgumentParser(description="M1 vs M2 crops.")
    parser.add_argument("--set", required=True, help="Set name under images/")
    parser.parse_args()
    raise NotImplementedError("scripts/fig_joint_crops.py is a stub")


if __name__ == "__main__":
    main()
