"""Figure: tone-map comparison, ship decision, and Mertens (Step 21, item 10; Steps 15-16)."""

from __future__ import annotations

import argparse


def main() -> int:
    parser = argparse.ArgumentParser(description="Global, local, and Mertens crops.")
    parser.add_argument("--set", required=True, help="Set name under images/")
    parser.parse_args()
    raise NotImplementedError("scripts/fig_tonemap.py is a stub")


if __name__ == "__main__":
    main()
