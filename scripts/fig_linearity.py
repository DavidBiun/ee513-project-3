"""Figure: linearity and fractional residuals (Step 21, item 3; Step 8)."""

from __future__ import annotations

import argparse


def main() -> int:
    parser = argparse.ArgumentParser(description="Linearity plot, residual plot, intercepts.")
    parser.add_argument("--set", required=True, help="Set name under images/")
    parser.parse_args()
    raise NotImplementedError("scripts/fig_linearity.py is a stub")


if __name__ == "__main__":
    main()
