"""Config aperture check (Step 20.6c).

Loading a set whose aperture disagrees with EXIF raises.
"""

from pathlib import Path

import pytest

from hdr.config import assert_aperture, load_set

_SET = """\
name: night
role: eval
folder: images/night
aperture: 11
filter: none
frames:
  bracket_A: [DSC_0001.NEF]
wb_patch: daylight
crops: null
patches: null
operating_point: validation/operating_point.json
"""


def test_aperture_mismatch_raises(tmp_path: Path):
    folder = tmp_path / "images" / "night"
    folder.mkdir(parents=True)
    (folder / "set.yaml").write_text(_SET, encoding="utf-8")
    config = load_set("night", root=tmp_path)
    assert_aperture(config, 11.0)
    with pytest.raises(ValueError, match="disagrees"):
        assert_aperture(config, 8.0)


def _write(tmp_path: Path, extra: str) -> Path:
    folder = tmp_path / "images" / "night"
    folder.mkdir(parents=True, exist_ok=True)
    text = _SET.replace("wb_patch: daylight", "wb_patch: [10, 20, 74, 84]") + extra
    (folder / "set.yaml").write_text(text, encoding="utf-8")
    return tmp_path


def test_wb_box_and_merge_roles_load(tmp_path: Path):
    root = _write(tmp_path, "merge:\n  bracket_A: M3j\n")
    config = load_set("night", root=root)
    assert config.wb_patch == [10, 20, 74, 84]
    assert config.merge == {"bracket_A": "M3j"}


def test_merge_rejects_unknown_role_or_method(tmp_path: Path):
    root = _write(tmp_path, "merge:\n  bracket_Z: M3\n")
    with pytest.raises(ValueError, match="not a frame role"):
        load_set("night", root=root)
    (tmp_path / "images" / "night" / "set.yaml").write_text(
        _SET + "merge:\n  bracket_A: M9\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="must be one of"):
        load_set("night", root=root)
