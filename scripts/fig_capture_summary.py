"""Figure: capture summary table (Step 21, item 2).

Sets, frame counts, light, and filter, with a pointer to images/<set>/capture_log.md.
"""

from __future__ import annotations

import argparse


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture summary table.")
    parser.add_argument("--set", required=True, help="Set name under images/")
    parser.parse_args()
    raise NotImplementedError("scripts/fig_capture_summary.py is a stub")


if __name__ == "__main__":
    main()
