"""Figure: noise-model validation against the reference stacks (Step 9 / 21).

Re-runs ``scripts/run_noise_model.py`` (measurement + plot) unless
``--from-json`` points at an existing ``validation/noise_model.json``.
"""

from __future__ import annotations

import argparse
import json
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", default="bracket_03_night_eval", help="Set name under images/")
    parser.add_argument(
        "--from-json",
        default=None,
        help="Plot from an existing noise_model.json instead of remeasuring",
    )
    parser.add_argument("--out", default=str(ROOT / "validation"))
    args = parser.parse_args()

    if args.from_json:
        sys.path.insert(0, str(ROOT / "src"))
        sys.path.insert(0, str(ROOT / "scripts"))
        from run_noise_model import _plot  # noqa: WPS433

        payload = json.loads(Path(args.from_json).read_text(encoding="utf-8"))
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        _plot(payload, out / "noise_model.png")
        print(f"wrote {out / 'noise_model.png'}")
        return 0

    sys.argv = [
        "run_noise_model.py",
        "--set",
        args.set,
        "--out",
        args.out,
    ]
    runpy.run_path(str(ROOT / "scripts" / "run_noise_model.py"), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
