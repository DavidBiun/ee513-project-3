"""Table: alignment shifts in mosaic pixels (Step 21, item 5; Step 7)."""

from __future__ import annotations

import argparse


def main() -> int:
    parser = argparse.ArgumentParser(description="Alignment shift table.")
    parser.add_argument("--set", required=True, help="Set name under images/")
    parser.parse_args()
    raise NotImplementedError("scripts/fig_alignment.py is a stub")


if __name__ == "__main__":
    main()
