"""Sample-bracket smoke test (Step 20.7)."""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def test_sample_cli_smoke(tmp_path):
    """``python -m hdr sample`` runs end to end on the committed sample crop."""
    sample = ROOT / "sample" / "bracket.npz"
    if not sample.is_file():
        import pytest

        pytest.skip("sample/bracket.npz not built yet; run scripts/make_sample.py")

    from hdr.cli import main

    out = tmp_path / "run"
    rc = main(["sample", "--out", str(out), "--tonemap", "local"])
    assert rc == 0
    assert (out / "radiance.npy").is_file()
    assert (out / "tonemapped.png").is_file()
    assert (out / "run.json").is_file()
    rgb = np.load(out / "radiance.npy")
    assert rgb.ndim == 3 and rgb.shape[2] == 3
    assert float(np.nanmax(rgb)) > 0
