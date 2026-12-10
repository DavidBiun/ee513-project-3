"""Neighbor phase correlation, chained to the middle frame (Step 7)."""

import numpy as np

from hdr.align import SKIP_PX, align_bracket, warp_mosaic

_PLANES = ((0, 0), (0, 1), (1, 0), (1, 1))


def _scene(h=256, w=320, seed=0) -> np.ndarray:
    """Textured radiance inside the well-exposed window at 0.5 s and at 2 s."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    field = (
        3000
        + 400 * np.sin(xx / 7.0)
        + 300 * np.cos(yy / 5.0)
        + 200 * np.sin((xx + yy) / 11.0)
        + rng.normal(0, 8, size=(h, w))
    )
    return field.astype(np.float64)


def _expose(radiance: np.ndarray, t: float) -> np.ndarray:
    return np.clip(radiance * t, 0, 15000).astype(np.float32)


def _roll_mosaic(mosaic: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Circular mosaic shift. ``dx`` and ``dy`` are even mosaic pixels."""
    if dx % 2 or dy % 2:
        raise ValueError("roll_mosaic needs an even mosaic shift")
    out = np.empty_like(mosaic)
    sx, sy = dx // 2, dy // 2
    for row, col in _PLANES:
        plane = mosaic[row::2, col::2]
        out[row::2, col::2] = np.roll(np.roll(plane, sy, axis=0), sx, axis=1)
    return out


def _center_mae(a: np.ndarray, b: np.ndarray) -> float:
    height, width = a.shape
    y0, y1 = height // 10, height - height // 10
    x0, x1 = width // 10, width - width // 10
    return float(np.mean(np.abs(a[y0:y1, x0:x1].astype(np.float64) - b[y0:y1, x0:x1])))


def test_chained_shift_undoes_a_translation():
    radiance = _scene()
    times = np.array([0.5, 1.0, 2.0])
    base = [_expose(radiance, t) for t in times]
    frames = [
        _roll_mosaic(base[0], 4, -2),
        base[1],
        _roll_mosaic(base[2], -6, 2),
    ]
    stack = np.stack(frames)
    aligned, shifts = align_bracket(stack, times)
    assert shifts[1] == (0.0, 0.0)
    assert np.hypot(*shifts[0]) > 1.0
    assert np.hypot(*shifts[2]) > 1.0
    for index in (0, 2):
        raw = _center_mae(frames[index], base[index])
        done = _center_mae(aligned[index], base[index])
        assert done < 1.0
        assert done < raw / 20.0


def test_one_stop_brightness_does_not_bias_the_shift():
    radiance = _scene(seed=1)
    times = np.array([1.0, 2.0])
    dim = _expose(radiance, 1.0)
    bright = _roll_mosaic(_expose(radiance, 2.0), 2, -2)
    stack = np.stack([dim, bright])
    aligned, shifts = align_bracket(stack, times)
    raw = _center_mae(stack[0], stack[1] / 2.0)
    done = _center_mae(aligned[0], aligned[1] / 2.0)
    assert np.hypot(*shifts[0]) > 0.5 or np.hypot(*shifts[1]) > 0.5
    assert done < 1.0
    assert done < raw / 20.0


def test_subpixel_shifts_are_not_warped():
    from scipy.ndimage import fourier_shift

    radiance = _scene(seed=2)
    times = np.array([1.0, 1.0, 1.0])
    frames = [_expose(radiance, 1.0) for _ in times]

    def nudge(mosaic: np.ndarray, dx: float, dy: float) -> np.ndarray:
        out = np.empty_like(mosaic, dtype=np.float64)
        for row, col in _PLANES:
            plane = mosaic[row::2, col::2].astype(np.float64)
            spec = fourier_shift(np.fft.fft2(plane), (dy / 2.0, dx / 2.0))
            out[row::2, col::2] = np.fft.ifft2(spec).real
        return out.astype(np.float32)

    frames[0] = nudge(frames[0], 0.04, -0.02)
    frames[2] = nudge(frames[2], -0.03, 0.04)
    stack = np.stack(frames)
    aligned, shifts = align_bracket(stack, times)
    assert max(np.hypot(*s) for s in shifts) < SKIP_PX
    assert aligned is stack


def test_warp_does_not_mix_color_planes():
    mosaic = np.zeros((32, 40), dtype=np.float32)
    mosaic[0::2, 0::2] = 1000  # R only
    warped = warp_mosaic(mosaic, 2.0, 0.0)  # one pixel on the plane
    assert warped[0::2, 1::2].sum() == 0
    assert warped[1::2, 0::2].sum() == 0
    assert warped[1::2, 1::2].sum() == 0
    assert np.isclose(warped[0::2, 0::2].sum(), mosaic[0::2, 0::2].sum())


def test_direct_alignment_does_not_random_walk():
    """Twenty same-exposure frames with independent noise and no motion: every
    direct measurement stays near zero (a chained estimate would drift)."""
    from hdr.align import make_target, measure_frame, gr_plane

    rng = np.random.default_rng(5)
    radiance = _scene(h=512, w=640, seed=5)
    frames = [_expose(radiance + rng.normal(0, 40, radiance.shape), 1.0) for _ in range(20)]
    target = make_target([gr_plane(f) for f in frames[:5]], [1.0] * 5)
    worst = max(np.hypot(r["dx"], r["dy"]) for r in (measure_frame(gr_plane(f), 1.0, target) for f in frames))
    assert worst < SKIP_PX


def test_blurred_frame_is_flagged():
    from scipy.ndimage import uniform_filter1d

    from hdr.align import flag_blur, gr_plane, make_target, measure_frame

    rng = np.random.default_rng(6)
    radiance = _scene(h=512, w=640, seed=6) + 600 * (rng.random((512, 640)) > 0.97)
    frames = [_expose(radiance, 1.0) for _ in range(5)]
    blurred = frames[2].copy()
    for row, col in _PLANES:  # vertical smear on each plane, like shutter shock
        blurred[row::2, col::2] = uniform_filter1d(blurred[row::2, col::2], size=3, axis=0)
    frames[2] = blurred
    target = make_target([gr_plane(frames[0])], [1.0])
    recs = []
    for i, f in enumerate(frames):
        rec = measure_frame(gr_plane(f), 1.0, target)
        rec.update(file=f"f{i}", nominal_t=1.0)
        recs.append(rec)
    flag_blur(recs)
    assert [r["blurred"] for r in recs] == [False, False, True, False, False]


def test_dark_frame_is_not_trusted():
    from hdr.align import gr_plane, make_target, measure_frame

    radiance = _scene()
    target = make_target([gr_plane(_expose(radiance, 1.0))], [1.0])
    rec = measure_frame(gr_plane(_expose(radiance, 0.005)), 0.005, target)  # about 15 DN
    assert rec["n_tiles"] == 0 and not rec["trusted"] and (rec["dx"], rec["dy"]) == (0.0, 0.0)


def test_recorded_shifts_lookup(tmp_path):
    import json

    from hdr.align import load_alignment, shifts_for

    data = {"roles": {"bracket_A": {"frames": [
        {"file": "a.NEF", "dx": 0.5, "dy": -0.25, "trusted": True},
        {"file": "b.NEF", "dx": 3.0, "dy": 3.0, "trusted": False},
    ]}}}
    path = tmp_path / "alignment.json"
    path.write_text(json.dumps(data))
    rec = load_alignment(path)
    assert shifts_for(["x/a.NEF", "b.NEF", "c.NEF"], rec) == [(0.5, -0.25), (0.0, 0.0), (0.0, 0.0)]
