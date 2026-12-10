"""Joint weights remove false color (Step 11 / 20.3)."""

import numpy as np

from hdr.merge import hat_weight, joint_clip_mask, merge_hat, merge_hat_joint
from isp.burst import quarter_rgb


def test_joint_clip_mask_flags_whole_block_and_neighbors():
    frame = np.zeros((8, 8), dtype=np.float32)
    hi = np.full_like(frame, 100.0)
    # Only R of the (2,2) block (mosaic rows 4–5, cols 4–5) exceeds hi.
    frame[4, 4] = 200.0
    mask = joint_clip_mask(frame, hi)
    # The clipped block itself.
    assert mask[4:6, 4:6].all()
    # Dilated by one block: neighbors (1,1), (1,2), (1,3), (2,1), ...
    assert mask[2:4, 2:4].all()
    assert mask[2:4, 4:6].all()
    assert mask[2:4, 6:8].all()
    # Far corner stays clean.
    assert not mask[0:2, 0:2].any()


def test_joint_clip_zeros_unclipped_sibling_channels():
    """Green still below hi, but joint clipping drops it with the clipped R."""
    frame = np.full((4, 4), 50.0, dtype=np.float32)
    hi = np.full_like(frame, 100.0)
    frame[0, 0] = 150.0  # R clipped
    # G sites in the same block stay below hi.
    assert frame[0, 1] < 100 and frame[1, 0] < 100
    per = hat_weight(frame, lo=10.0, hi=hi)
    joint = hat_weight(frame, lo=10.0, hi=hi)
    joint = np.where(joint_clip_mask(frame, hi), 0.0, joint)
    assert per[0, 0] == 0.0
    assert per[0, 1] > 0.0  # per-channel would still trust G
    assert joint[0, 1] == 0.0
    assert joint[1, 0] == 0.0
    assert joint[1, 1] == 0.0


def test_joint_weights_remove_false_color():
    """Moving bright blob + green clips first: M1 false color, M2 neutral ghost.

    Frame 0: bright neutral blob on the left (greens clip, R/B still in range).
    Frame 1: same blob on the right; left is dim background. At the left locus M1
    still trusts R/B from frame 0 but takes G from frame 1 → magenta fringe. M2
    drops the whole block of frame 0, so only the dim frame 1 remains (neutral).
    """
    h, w = 64, 64
    # Long frame first: its left blob drives green into clip while R/B stay below hi.
    times = np.array([4.0, 1.0], dtype=np.float64)
    hi = np.empty((h, w), dtype=np.float32)
    hi[0::2, 0::2] = 12000
    hi[0::2, 1::2] = 9000
    hi[1::2, 0::2] = 9000
    hi[1::2, 1::2] = 12000
    lo = 20.0

    bg = 100.0  # DN/s
    blob = 2500.0
    stack = np.stack([np.full((h, w), bg * t, dtype=np.float32) for t in times])
    stack[0, :, 8:24] = blob * times[0]  # left, long: x=10000
    stack[1, :, 40:56] = blob * times[1]  # right, short
    for (r, c), level in (((0, 0), 12000), ((0, 1), 9000), ((1, 0), 9000), ((1, 1), 12000)):
        stack[:, r::2, c::2] = np.minimum(stack[:, r::2, c::2], level)

    assert stack[0, 10, 11] >= 9000 and stack[0, 10, 10] < 12000
    assert joint_clip_mask(stack[0], hi)[10, 10]

    m1 = merge_hat(stack, times, lo, hi)
    m2 = merge_hat_joint(stack, times, lo, hi)
    rgb1 = quarter_rgb(m1.radiance)
    rgb2 = quarter_rgb(m2.radiance)

    def chroma(rgb):
        return np.abs(rgb[..., 0] - rgb[..., 1]) + np.abs(rgb[..., 2] - rgb[..., 1])

    c1 = float(np.median(chroma(rgb1[4:12, 4:12])))
    c2 = float(np.median(chroma(rgb2[4:12, 4:12])))
    assert c1 > 50.0, f"M1 should show false color, chroma={c1}"
    assert c2 < 5.0, f"M2 should stay neutral, chroma={c2}"
    assert c1 > 5 * c2


def test_hot_pixel_does_not_trigger_joint_clipping():
    frame = np.full((8, 8), 50.0, dtype=np.float32)
    hi = np.full_like(frame, 100.0)
    frame[4, 4] = 5000.0  # a hot pixel, listed in the defect mask
    defect = np.zeros(frame.shape, dtype=bool)
    defect[4, 4] = True
    assert joint_clip_mask(frame, hi)[4:6, 4:6].all()
    assert not joint_clip_mask(frame, hi, defect).any()


def test_fill_defects_uses_same_channel_neighbours():
    from hdr.calib import fill_defects

    mosaic = np.zeros((8, 8), dtype=np.float32)
    mosaic[0::2, 0::2] = 10.0  # R
    mosaic[0::2, 1::2] = 20.0  # Gr
    mosaic[1::2, 0::2] = 30.0  # Gb
    mosaic[1::2, 1::2] = 40.0  # B
    defect = np.zeros(mosaic.shape, dtype=bool)
    defect[2, 2] = defect[3, 5] = True  # an R and a B site
    broken = mosaic.copy()
    broken[defect] = 0.0
    fixed = fill_defects(broken, defect)
    assert fixed[2, 2] == 10.0 and fixed[3, 5] == 40.0
    assert np.array_equal(fixed[~defect], mosaic[~defect])
