"""One-command reproduction (Step 21).

    python scripts/reproduce.py --sample
    python scripts/reproduce.py --set night

Regenerates figures once the pipeline stubs are filled in. ``--sample`` uses
the committed crop in ``sample/``.
"""

from __future__ import annotations

import argparse


def main() -> int:
    parser = argparse.ArgumentParser(description="Regenerate Project 3 figures.")
    parser.add_argument("--set", default=None, help="Set name under images/")
    parser.add_argument("--sample", action="store_true", help="Use the committed sample crop")
    args = parser.parse_args()
    if not args.sample and not args.set:
        parser.error("pass --sample or --set NAME")
    target = "sample" if args.sample else args.set
    raise NotImplementedError(f"scripts/reproduce.py is a stub ({target})")


if __name__ == "__main__":
    main()
