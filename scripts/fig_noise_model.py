"""Figure: noise-model validation against the reference stacks (Step 21, item 6; Step 9)."""

from __future__ import annotations

import argparse


def main() -> int:
    parser = argparse.ArgumentParser(description="Measured variance vs the Project 1 noise model.")
    parser.add_argument("--set", required=True, help="Set name under images/")
    parser.parse_args()
    raise NotImplementedError("scripts/fig_noise_model.py is a stub")


if __name__ == "__main__":
    main()
