"""Figure: time-budget SNR, verdict, and photon-count map (Step 21, item 11; Step 17)."""

from __future__ import annotations

import argparse


def main() -> int:
    parser = argparse.ArgumentParser(description="30-second budget comparison.")
    parser.add_argument("--set", default="budget", help="Set name under images/")
    parser.parse_args()
    raise NotImplementedError("scripts/fig_budget.py is a stub")


if __name__ == "__main__":
    main()
