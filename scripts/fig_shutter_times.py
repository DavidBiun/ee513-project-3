"""Table: nominal vs estimated shutter times, plus drift and jitter (Step 21, item 4)."""

from __future__ import annotations

import argparse


def main() -> int:
    parser = argparse.ArgumentParser(description="Shutter-time table.")
    parser.add_argument("--set", required=True, help="Set name under images/")
    parser.parse_args()
    raise NotImplementedError("scripts/fig_shutter_times.py is a stub")


if __name__ == "__main__":
    main()
