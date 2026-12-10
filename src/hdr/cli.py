"""Command line: ``python -m hdr`` (Step 19).

The parser is real. The run itself is still a stub.
"""

from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hdr",
        description="Merge a NEF bracket to a radiance map and a tone-mapped PNG.",
    )
    parser.add_argument("bracket_folder", help="Folder of NEFs, or a set name")
    parser.add_argument("--out", required=True, help="Directory for radiance, variance, and PNG")
    parser.add_argument(
        "--weights",
        choices=("optimal", "hat", "equal"),
        default="optimal",
    )
    parser.add_argument(
        "--joint",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Cut a whole Bayer block when any channel nears clipping (M3j; for scenes with motion). "
        "Default off: per-site cuts (M3), the noise-optimal choice on a static scene (Step 12)",
    )
    parser.add_argument(
        "--times",
        choices=("estimated", "exif"),
        default="estimated",
    )
    parser.add_argument(
        "--tonemap",
        choices=("local", "global"),
        default="local",
    )
    parser.add_argument(
        "--lo", type=float, default=None,
        help="Low-signal threshold in DN (default: validation/operating_point.json, frozen in Step 13)",
    )
    parser.add_argument(
        "--hi", type=float, default=None,
        help="Clip threshold as a fraction of saturation (default: validation/operating_point.json)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    raise NotImplementedError(
        "hdr.cli.main is a stub. Parsed "
        f"folder={args.bracket_folder} out={args.out} weights={args.weights} "
        f"joint={args.joint} times={args.times} tonemap={args.tonemap} "
        f"lo={args.lo} hi={args.hi}"
    )


if __name__ == "__main__":
    main()
