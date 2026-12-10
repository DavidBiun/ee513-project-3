"""Radiance merges on the aligned mosaic (Steps 10-12).

    M = sum_i w_i * (x_i / t_i) / sum_i w_i

Methods: B1 single metered frame, B2 per-patch oracle, B3 equal weights,
M1 hat weights with per-channel clipping, M2 hat weights with joint clipping,
M3 noise-optimal weights with joint clipping, M3e the same with EXIF times.

Frames are accumulated one at a time (:class:`WeightedMerge`), so a merge holds
two accumulators instead of several copies of the stack. Sites with zero total
weight are filled from one frame and flagged in ``filled``: bright sites (above
``hi`` everywhere) from the shortest frame, dark sites (below ``lo`` even in the
longest) from the longest. ``clipped`` marks values at saturation (lower bounds).
Exclude both from metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence, Union

import numpy as np

from hdr.calib import CHANNELS

DEFAULT_LO_DN = 20.0
DEFAULT_HI_FRACTION = 0.7
# A site counts as clipped (its value only a lower bound) at or above this fraction of
# the per-channel pile-up level. Lossy NEF codes near the top are ~5 DN apart.
CLIP_FRACTION = 0.999

FrameSource = Union[np.ndarray, Sequence[np.ndarray], Iterable[np.ndarray]]
WeightFn = Callable[[np.ndarray, int], np.ndarray]


@dataclass
class MergeResult:
    """Radiance map plus bookkeeping for uncovered, filled and clipped sites.

    ``filled``: zero total weight, value taken from one frame (shortest for bright
    sites, longest for dark ones); exclude from metrics. ``clipped``: the value used is
    at the sensor's saturation level, so it is only a lower bound (a subset of
    ``filled`` for B3/M1; the clipped sites of the one frame for B1).
    """

    radiance: np.ndarray  # DN/s, shape (H, W)
    weight_sum: np.ndarray  # sum of weights before fill, shape (H, W)
    filled: np.ndarray  # True where a single-frame fill was used
    method: str
    meta: dict[str, Any] | None = None
    clipped: np.ndarray | None = None
    variance: np.ndarray | None = None  # predicted Var[M] in (DN/s)^2 (M3)

    @property
    def covered_fraction(self) -> float:
        return float((~self.filled).mean())


def make_hi_map(
    shape: tuple[int, int],
    saturation: dict[str, float] | float | None,
    hi_fraction: float = DEFAULT_HI_FRACTION,
) -> np.ndarray:
    """Per-site threshold (DN) from per-channel saturation × ``hi_fraction``."""
    h, w = shape
    if h % 2 or w % 2:
        raise ValueError(f"mosaic shape must be even, got {shape}")
    if isinstance(saturation, (int, float)):
        return np.full(shape, float(saturation) * hi_fraction, dtype=np.float32)
    levels = {"R": 16383.0, "Gr": 16199.0, "Gb": 16199.0, "B": 16383.0}
    if saturation:
        levels.update({key: float(value) for key, value in saturation.items()})
    hi = np.empty(shape, dtype=np.float32)
    for name, (row, col) in CHANNELS.items():
        hi[row::2, col::2] = levels[name] * hi_fraction
    return hi


def middle_index(times_s: np.ndarray) -> int:
    """Index of the metered middle exposure (closest to the median log-time)."""
    times = np.asarray(times_s, dtype=np.float64).reshape(-1)
    if times.size < 1 or np.any(~np.isfinite(times) | (times <= 0)):
        raise ValueError("times_s must be positive")
    target = float(np.exp(np.median(np.log(times))))
    return int(np.argmin(np.abs(times - target)))


def hat_weight(x: np.ndarray, lo: float, hi: np.ndarray | float) -> np.ndarray:
    """Triangle that is 0 at ``lo`` and ``hi`` and 1 at their midpoint."""
    x = np.asarray(x, dtype=np.float32)
    hi_a = np.asarray(hi, dtype=np.float32)
    mid = 0.5 * (lo + hi_a)
    span_up = np.maximum(mid - lo, 1e-6)
    span_dn = np.maximum(hi_a - mid, 1e-6)
    w = np.where(x <= mid, (x - lo) / span_up, (hi_a - x) / span_dn)
    return np.where((x > lo) & (x < hi_a), np.clip(w, 0.0, 1.0), 0.0).astype(np.float32)


def equal_weight(x: np.ndarray, lo: float, hi: np.ndarray | float) -> np.ndarray:
    """1 where ``lo <= x <= hi``, else 0."""
    x = np.asarray(x, dtype=np.float32)
    return ((x >= lo) & (x <= np.asarray(hi, dtype=np.float32))).astype(np.float32)


def _iter_frames(x: FrameSource):
    if isinstance(x, np.ndarray):
        if x.ndim != 3:
            raise ValueError("a stack must be (N, H, W)")
        for i in range(x.shape[0]):
            yield x[i]
    else:
        yield from x


class WeightedMerge:
    """``M = Σ w·(x/t) / Σ w`` accumulated one frame at a time.

    Holds two float32 accumulators plus the shortest and longest frames (for the
    fill), so memory does not grow with the number of frames (float32 is ample for
    a sum of a dozen terms: relative rounding ~1e-7). ``weight_fn(x_i, i)``
    gives the weights of frame ``i``; defect sites get weight 0.
    """

    def __init__(
        self,
        t: Sequence[float],
        weight_fn: WeightFn,
        *,
        lo: float = DEFAULT_LO_DN,
        defect: np.ndarray | None = None,
        clip_level: np.ndarray | float | None = None,
        method: str = "weighted",
    ) -> None:
        self.t = np.asarray(t, dtype=np.float64).reshape(-1)
        if self.t.size < 1 or np.any(~np.isfinite(self.t) | (self.t <= 0)):
            raise ValueError("t must be one positive time per frame")
        self.weight_fn = weight_fn
        self.lo = float(lo)
        self.defect = None if defect is None else np.asarray(defect, dtype=bool)
        self.clip_level = clip_level
        self.method = method
        self.short = int(np.argmin(self.t))
        self.long = int(np.argmax(self.t))
        self._numer: np.ndarray | None = None
        self._wsum: np.ndarray | None = None
        self._x_short: np.ndarray | None = None
        self._x_long: np.ndarray | None = None
        self._n = 0

    def add(self, frame: np.ndarray, i: int) -> None:
        frame = np.asarray(frame, dtype=np.float32)
        if self._numer is None:
            self._numer = np.zeros(frame.shape, dtype=np.float32)
            self._wsum = np.zeros(frame.shape, dtype=np.float32)
        w = np.asarray(self.weight_fn(frame, i), dtype=np.float32)
        if w.shape != frame.shape:
            raise ValueError("weights must match the frame shape")
        if self.defect is not None:
            w = np.where(self.defect, np.float32(0.0), w)
        contrib = frame / np.float32(self.t[i])
        contrib *= w
        self._numer += contrib
        self._wsum += w
        del contrib
        if i == self.short:
            self._x_short = frame.copy()
        if i == self.long:
            self._x_long = frame.copy()
        self._n += 1

    def finish(self) -> MergeResult:
        if self._n != self.t.size:
            raise ValueError(f"added {self._n} frames, expected {self.t.size}")
        wsum = self._wsum
        zero = wsum <= 0
        radiance = self._numer  # divided in place to keep the peak memory low
        np.divide(radiance, wsum, out=radiance, where=~zero)
        radiance[zero] = 0.0
        if self.defect is not None:
            zero &= ~self.defect
        # Zero weight means every frame is out of range. Dark sites (even the longest
        # frame below lo) take the longest frame; bright ones (above hi everywhere) the
        # shortest, which is the only one that may still be unclipped.
        dark = zero & (self._x_long < self.lo)
        bright = zero & ~dark
        radiance[dark] = self._x_long[dark] / self.t[self.long]
        radiance[bright] = self._x_short[bright] / self.t[self.short]
        clipped = np.zeros(zero.shape, dtype=bool)
        if self.clip_level is not None:
            clipped = bright & (self._x_short >= np.asarray(self.clip_level, dtype=np.float32))
        meta = {
            "shortest_index": self.short,
            "shortest_t": float(self.t[self.short]),
            "longest_index": self.long,
            "n_fill_dark": int(dark.sum()),
            "n_fill_bright": int(bright.sum()),
            "n_fill_clipped": int(clipped.sum()) if self.clip_level is not None else None,
            "n_fill_above_hi_only": int((bright & ~clipped).sum()) if self.clip_level is not None else None,
        }
        self._numer = self._wsum = self._x_short = self._x_long = None
        return MergeResult(
            radiance=radiance,
            weight_sum=wsum,
            filled=zero,
            method=self.method,
            meta=meta,
            clipped=clipped,
        )


def merge_weighted(
    x: FrameSource,
    t: np.ndarray,
    weights: np.ndarray | WeightFn,
    *,
    lo: float = DEFAULT_LO_DN,
    defect: np.ndarray | None = None,
    clip_level: np.ndarray | float | None = None,
    method: str = "weighted",
) -> MergeResult:
    """``M = Σ w·(x/t) / Σ w`` over a stack or an iterable of frames.

    ``weights`` is an (N, H, W) array or a function ``(x_i, i) -> w_i``. Sites with
    zero total weight are filled from one frame (see :class:`WeightedMerge`).
    """
    if callable(weights):
        fn = weights
    else:
        w_all = np.asarray(weights)
        if w_all.ndim != 3:
            raise ValueError("weights must be (N, H, W)")
        if isinstance(x, np.ndarray) and w_all.shape != x.shape:
            raise ValueError("x and weights must both be (N, H, W)")
        fn = lambda frame, i: w_all[i]  # noqa: E731
    acc = WeightedMerge(t, fn, lo=lo, defect=defect, clip_level=clip_level, method=method)
    for i, frame in enumerate(_iter_frames(x)):
        acc.add(frame, i)
    return acc.finish()


def single_frame(
    frame: np.ndarray,
    t: float,
    index: int,
    *,
    defect: np.ndarray | None = None,
    clip_level: np.ndarray | float | None = None,
    hi: np.ndarray | float | None = None,
) -> MergeResult:
    """B1 from one frame: ``x / t``. Saturated sites are marked ``clipped`` (lower bounds)."""
    frame = np.asarray(frame, dtype=np.float32)
    weight_sum = np.ones(frame.shape, dtype=np.float32)
    if defect is not None:
        weight_sum[np.asarray(defect, dtype=bool)] = 0.0
    clipped = np.zeros(frame.shape, dtype=bool)
    meta: dict[str, Any] = {"index": int(index), "t": float(t)}
    if clip_level is not None:
        clipped = frame >= np.asarray(clip_level, dtype=np.float32)
        meta["n_clipped"] = int(clipped.sum())
    if hi is not None:
        meta["n_above_hi"] = int((frame >= np.asarray(hi, dtype=np.float32)).sum())
    return MergeResult(
        radiance=(frame / np.float32(t)).astype(np.float32),
        weight_sum=weight_sum,
        filled=np.zeros(frame.shape, dtype=bool),
        method="B1",
        meta=meta,
        clipped=clipped,
    )


def merge_single(
    x: FrameSource,
    t: np.ndarray,
    index: int | None = None,
    *,
    defect: np.ndarray | None = None,
    clip_level: np.ndarray | float | None = None,
    hi: np.ndarray | float | None = None,
) -> MergeResult:
    """B1: one frame, ``x[index] / t[index]`` (default: metered middle exposure)."""
    t = np.asarray(t, dtype=np.float64).reshape(-1)
    if index is None:
        index = middle_index(t)
    index = int(index)
    if not 0 <= index < t.size:
        raise ValueError(f"index {index} out of range for N={t.size}")
    for i, frame in enumerate(_iter_frames(x)):
        if i == index:
            return single_frame(frame, t[index], index, defect=defect, clip_level=clip_level, hi=hi)
    raise ValueError(f"index {index} out of range")


def merge_equal(
    x: FrameSource,
    t: np.ndarray,
    lo: float,
    hi: np.ndarray | float,
    *,
    defect: np.ndarray | None = None,
    clip_level: np.ndarray | float | None = None,
) -> MergeResult:
    """B3: weight 1 where ``lo <= x <= hi``, else 0."""
    return merge_weighted(
        x, t, lambda frame, i: equal_weight(frame, lo, hi),
        lo=lo, defect=defect, clip_level=clip_level, method="B3",
    )


def merge_hat(
    x: FrameSource,
    t: np.ndarray,
    lo: float,
    hi: np.ndarray | float,
    *,
    defect: np.ndarray | None = None,
    clip_level: np.ndarray | float | None = None,
) -> MergeResult:
    """M1: triangular hat; clipping tested per site (per channel via the ``hi`` map)."""
    return merge_weighted(
        x, t, lambda frame, i: hat_weight(frame, lo, hi),
        lo=lo, defect=defect, clip_level=clip_level, method="M1",
    )


def oracle_patch(
    crops: np.ndarray,
    t: np.ndarray,
    reference: np.ndarray,
    *,
    lo: float | None = None,
    hi: np.ndarray | float | None = None,
    defect: np.ndarray | None = None,
) -> dict[str, Any] | None:
    """B2 on one patch: the single frame whose ``x/t`` is closest (MSE) to ``reference``.

    ``crops`` is (N, h, w), the patch from every frame. With ``lo``/``hi``, a frame is
    scored only on its own in-range sites and only if at least half the patch is in
    range, so a mostly clipped or mostly dark frame cannot win on a few sites. If no
    frame qualifies, every frame is scored on all valid sites.
    """
    crops = np.asarray(crops, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64).reshape(-1)
    reference = np.asarray(reference, dtype=np.float64)
    keep = np.isfinite(reference)
    if defect is not None:
        keep &= ~np.asarray(defect, dtype=bool)
    if not np.any(keep):
        return None
    est_all = crops / t[:, None, None]

    def score(require_range: bool) -> tuple[int, float]:
        best_i, best_err = -1, np.inf
        for i in range(crops.shape[0]):
            use = keep & np.isfinite(est_all[i])
            if require_range:
                in_range = (crops[i] >= lo) & (crops[i] <= np.asarray(hi))
                if (in_range & use).sum() < 0.5 * use.sum():
                    continue
                use &= in_range
            if not np.any(use):
                continue
            err = float(np.mean((est_all[i][use] - reference[use]) ** 2))
            if err < best_err:
                best_i, best_err = i, err
        return best_i, best_err

    best_i, best_err = score(lo is not None and hi is not None)
    if best_i < 0:
        best_i, best_err = score(False)
    if best_i < 0:
        return None
    return {"index": best_i, "mse": best_err, "t": float(t[best_i]), "radiance": est_all[best_i]}


def merge_oracle(
    x: np.ndarray,
    t: np.ndarray,
    reference: np.ndarray,
    patches: Sequence[Sequence[int]],
    *,
    lo: float | None = None,
    hi: np.ndarray | float | None = None,
    defect: np.ndarray | None = None,
) -> MergeResult:
    """B2: per patch, the single frame with the lowest MSE vs. ``reference`` (an oracle).

    Outside the patches the radiance is NaN. To stream frames, collect the patch crops
    per frame and call :func:`oracle_patch` per patch instead.
    """
    x = np.asarray(x)
    t = np.asarray(t, dtype=np.float64).reshape(-1)
    reference = np.asarray(reference, dtype=np.float64)
    if reference.shape != x.shape[1:]:
        raise ValueError("reference must match the frame spatial shape")
    out = np.full(x.shape[1:], np.nan, dtype=np.float64)
    weight_sum = np.zeros(x.shape[1:], dtype=np.float64)
    chosen: list[dict[str, Any]] = []
    for box in patches:
        r0, c0, r1, c1 = (int(v) for v in box)
        hi_p = hi[r0:r1, c0:c1] if (hi is not None and np.ndim(hi)) else hi
        pick = oracle_patch(
            x[:, r0:r1, c0:c1], t, reference[r0:r1, c0:c1], lo=lo, hi=hi_p,
            defect=None if defect is None else defect[r0:r1, c0:c1],
        )
        if pick is None:
            continue
        out[r0:r1, c0:c1] = pick.pop("radiance")
        weight_sum[r0:r1, c0:c1] = 1.0
        chosen.append({"box": [r0, c0, r1, c1], **pick})
    return MergeResult(
        radiance=out.astype(np.float32),
        weight_sum=weight_sum.astype(np.float32),
        filled=np.zeros(x.shape[1:], dtype=bool),
        method="B2",
        meta={"patches": chosen, "n_patches": len(chosen)},
    )


def joint_clip_mask(
    x: np.ndarray,
    hi: np.ndarray | float,
    defect: np.ndarray | None = None,
    *,
    dilate: bool = True,
) -> np.ndarray:
    """True where joint (cross-channel) clipping zeros the weight.

    A 2×2 Bayer block is clipped if **any** of its four sites is at or above
    ``hi``. With ``dilate`` the flag is dilated by one block (so demosaic neighbors
    are dropped too), then expanded back onto all four sites of every flagged block. Defect
    sites never trigger the flag: a hot pixel is not a clipped highlight.
    """
    from scipy.ndimage import binary_dilation

    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 3:
        return np.stack([joint_clip_mask(frame, hi, defect, dilate=dilate) for frame in x], axis=0)
    if x.ndim != 2 or x.shape[0] % 2 or x.shape[1] % 2:
        raise ValueError(f"frame must be (H, W) with even H, W, got {x.shape}")
    hi_a = np.asarray(hi, dtype=np.float32)
    if hi_a.shape not in ((), x.shape):
        raise ValueError("hi must be a scalar or match the frame shape")
    if hi_a.shape == ():
        hi_a = np.broadcast_to(hi_a, x.shape)
    if defect is not None:
        x = np.where(np.asarray(defect, dtype=bool), np.float32(0.0), x)
    block = (
        (x[0::2, 0::2] >= hi_a[0::2, 0::2])
        | (x[0::2, 1::2] >= hi_a[0::2, 1::2])
        | (x[1::2, 0::2] >= hi_a[1::2, 0::2])
        | (x[1::2, 1::2] >= hi_a[1::2, 1::2])
    )
    dilated = binary_dilation(block, structure=np.ones((3, 3), dtype=bool)) if dilate else block
    out = np.empty(x.shape, dtype=bool)
    out[0::2, 0::2] = dilated
    out[0::2, 1::2] = dilated
    out[1::2, 0::2] = dilated
    out[1::2, 1::2] = dilated
    return out


def hat_weight_joint(
    x: np.ndarray, lo: float, hi: np.ndarray | float, defect: np.ndarray | None = None
) -> np.ndarray:
    """Hat weight with joint cross-channel clipping (low cut stays per site)."""
    w = hat_weight(x, lo, hi)
    return np.where(joint_clip_mask(x, hi, defect), np.float32(0.0), w)


def merge_hat_joint(
    x: FrameSource,
    t: np.ndarray,
    lo: float,
    hi: np.ndarray | float,
    *,
    defect: np.ndarray | None = None,
    clip_level: np.ndarray | float | None = None,
) -> MergeResult:
    """M2: triangular hat with joint cross-channel clipping."""
    return merge_weighted(
        x,
        t,
        lambda frame, i: hat_weight_joint(frame, lo, hi, defect),
        lo=lo,
        defect=defect,
        clip_level=clip_level,
        method="M2",
    )


def smooth_phi(phi: np.ndarray, size: int = 3, defect: np.ndarray | None = None) -> np.ndarray:
    """Box-smooth Φ on each Bayer plane (quarter resolution), then remosaic.

    Weights must not depend on a pixel's own noisy value (selection / bright-noise
    bias). A 3×3 box on each color plane is enough. Defect sites (left at 0 by the
    merge) and non-finite values are left out of the average (normalized box filter),
    so their neighbours are not predicted low; a defect site takes its neighbours' mean.
    """
    from scipy.ndimage import uniform_filter

    phi = np.asarray(phi, dtype=np.float32)
    if phi.ndim != 2 or phi.shape[0] % 2 or phi.shape[1] % 2:
        raise ValueError(f"phi must be (H, W) with even H, W, got {phi.shape}")
    if size < 1:
        raise ValueError("size must be >= 1")
    valid = np.isfinite(phi)
    if defect is not None:
        valid &= ~np.asarray(defect, dtype=bool)
    out = np.empty_like(phi, dtype=np.float32)
    for row, col in CHANNELS.values():
        plane = phi[row::2, col::2]
        ok = valid[row::2, col::2].astype(np.float32)
        num = uniform_filter(np.where(ok > 0, plane, np.float32(0.0)), size=size, mode="nearest")
        den = uniform_filter(ok, size=size, mode="nearest")
        with np.errstate(invalid="ignore", divide="ignore"):
            out[row::2, col::2] = np.where(den > 1e-6, num / den, np.float32(0.0))
    return out


JOINT_MODES = ("none", "block", "dilated")


def optimal_weights(
    frame: np.ndarray,
    t_i: float,
    phi0: np.ndarray,
    k: float,
    sr2: float,
    lo: float,
    hi: np.ndarray | float,
    *,
    clip_level: np.ndarray | float | None = None,
    defect: np.ndarray | None = None,
    joint: str = "none",
) -> np.ndarray:
    """Inverse-variance weights for one frame using predicted DN ``t_i·Φ̃``.

    ``w = t² / (K·t·Φ̃ + σ_r²)``, the inverse of Var[x/t]. The ``lo``/``hi`` cuts use
    the prediction (selection-bias fix); actual saturation (``clip_level``) is still
    rejected. ``joint`` sets how the cuts treat the four sites of a Bayer block:

    - ``"none"`` (M3, default): per site. Noise-optimal on a static scene.
    - ``"block"`` (M3j): a block is cut if any non-defect site is cut. Removes false
      color under motion, at the cost of the long-frame samples of the other channels.
    - ``"dilated"``: as ``"block"`` plus one block around it (M2's rule).
    """
    if joint not in JOINT_MODES:
        raise ValueError(f"joint must be one of {JOINT_MODES}")
    frame = np.asarray(frame, dtype=np.float32)
    phi0 = np.asarray(phi0, dtype=np.float32)
    if frame.shape != phi0.shape:
        raise ValueError("frame and phi0 must match spatially")
    t = np.float32(t_i)
    pred = t * phi0
    # Var[x/t] = (K·t·Φ + σ_r²) / t²  ⇒  w = t² / (K·pred + σ_r²)
    denom = np.float32(k) * pred + np.float32(sr2)
    w = (t * t) / np.maximum(denom, np.float32(1e-30))
    w = np.where(pred < np.float32(lo), np.float32(0.0), w)
    if joint == "none":
        cut = pred >= np.asarray(hi, dtype=np.float32)
        if clip_level is not None:
            cut |= frame >= np.asarray(clip_level, dtype=np.float32)
    else:
        dilate = joint == "dilated"
        cut = joint_clip_mask(pred, hi, defect, dilate=dilate)
        if clip_level is not None:
            cut |= joint_clip_mask(frame, clip_level, defect, dilate=dilate)
    w = np.where(cut, np.float32(0.0), w)
    return w.astype(np.float32, copy=False)


def merge_optimal(
    x: FrameSource,
    t: np.ndarray,
    phi0: np.ndarray,
    k: float,
    sr2: float,
    lo: float,
    hi: np.ndarray | float,
    *,
    defect: np.ndarray | None = None,
    clip_level: np.ndarray | float | None = None,
    smooth: bool = True,
    joint: str = "none",
) -> MergeResult:
    """M3 (``joint="none"``) or M3j (``joint="block"``): inverse-variance weights.

    ``phi0`` is a first-pass radiance (typically M2). It is box-smoothed per Bayer
    plane (defects left out) unless ``smooth=False``. Soft lo/hi use ``t·Φ̃``; sites at
    sensor saturation are rejected. ``variance`` is the predicted Var[M] = 1/Σw
    (shot and read noise only; time and alignment errors are not in it).
    """
    t = np.asarray(t, dtype=np.float64).reshape(-1)
    phi = smooth_phi(phi0, defect=defect) if smooth else np.asarray(phi0, dtype=np.float32)

    def weight_fn(frame: np.ndarray, i: int) -> np.ndarray:
        return optimal_weights(
            frame, float(t[i]), phi, k, sr2, lo, hi, clip_level=clip_level, defect=defect, joint=joint
        )

    method = {"none": "M3", "block": "M3j", "dilated": "M3j_dilated"}[joint]
    result = merge_weighted(
        x, t, weight_fn, lo=lo, defect=defect, clip_level=clip_level, method=method
    )
    wsum = result.weight_sum.astype(np.float64)
    variance = np.full(wsum.shape, np.nan, dtype=np.float32)
    good = wsum > 0
    variance[good] = (1.0 / wsum[good]).astype(np.float32)
    result.variance = variance
    if result.meta is None:
        result.meta = {}
    result.meta.update(
        {
            "K": float(k),
            "sr2": float(sr2),
            "smoothed_phi": bool(smooth),
            "joint": joint,
            "median_predicted_std_dn_per_s": (
                float(np.nanmedian(np.sqrt(variance))) if np.any(good) else None
            ),
        }
    )
    return result


def merge_optimal_exif(
    x: FrameSource,
    t_exif: np.ndarray,
    phi0: np.ndarray,
    k: float,
    sr2: float,
    lo: float,
    hi: np.ndarray | float,
    *,
    defect: np.ndarray | None = None,
    clip_level: np.ndarray | float | None = None,
    smooth: bool = True,
    joint: str = "none",
) -> MergeResult:
    """M3e: same as :func:`merge_optimal` but with EXIF / nominal times."""
    result = merge_optimal(
        x,
        t_exif,
        phi0,
        k,
        sr2,
        lo,
        hi,
        defect=defect,
        clip_level=clip_level,
        smooth=smooth,
        joint=joint,
    )
    result.method = "M3e"
    return result
