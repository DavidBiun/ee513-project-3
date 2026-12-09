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
