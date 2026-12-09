"""Figure: SNR vs radiance and dynamic range in stops (Step 21, item 8).

State the reference residual noise beside the curve.
"""

from __future__ import annotations

import argparse


def main() -> int:
    parser = argparse.ArgumentParser(description="SNR curve and dynamic range.")
    parser.add_argument("--set", required=True, help="Set name under images/")
    parser.parse_args()
    raise NotImplementedError("scripts/fig_snr.py is a stub")


if __name__ == "__main__":
    main()
