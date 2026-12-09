# Vendored from project_2/src/imaging/demosaic.py (course repo 6355499).
"""Bayer demosaicing: bilinear and Malvar, He and Cutler (MHC), on an RGGB mosaic.

Every function here assumes the top-left site is red. Run align_to_rggb first on
any other layout.
"""

import numpy as np

# The four 5x5 MHC patterns from the lecture 7 table. The eight cases reuse
# them, two of them rotated by ninety degrees. Weights before /8 (sum to 8).
G_AT_RB = np.array([
    [ 0,  0, -1,  0,  0],
    [ 0,  0,  2,  0,  0],
    [-1,  2,  4,  2, -1],
    [ 0,  0,  2,  0,  0],
    [ 0,  0, -1,  0,  0],
], dtype=float)

RB_AT_G_SAME_ROW = np.array([
    [ 0,  0, 0.5,  0,  0],
    [ 0, -1,   0, -1,  0],
    [-1,  4,   5,  4, -1],
    [ 0, -1,   0, -1,  0],
    [ 0,  0, 0.5,  0,  0],
], dtype=float)

RB_AT_G_SAME_COL = RB_AT_G_SAME_ROW.T  # same as rot90 for this pattern; lecture uses .T

RB_AT_BR = np.array([
    [   0,  0, -1.5,  0,    0],
    [   0,  2,    0,  2,    0],
    [-1.5,  0,    6,  0, -1.5],
    [   0,  2,    0,  2,    0],
    [   0,  0, -1.5,  0,    0],
], dtype=float)

MHC_KERNELS = {
    "G at R or B": G_AT_RB,
    "R/B at G, same row": RB_AT_G_SAME_ROW,
    "R/B at G, same column": RB_AT_G_SAME_COL,
    "R at B or B at R": RB_AT_BR,
}


def align_to_rggb(mosaic, layout):
    """Offset the mosaic so its top-left site is red. Returns (aligned, (row, col) offset)."""
    raise NotImplementedError


def site_masks(shape):
    """Boolean (R, G, B) masks of the measured sites in an RGGB mosaic of `shape`."""
    rows, cols = np.indices(shape[:2])
    r_mask = (rows % 2 == 0) & (cols % 2 == 0)
    b_mask = (rows % 2 == 1) & (cols % 2 == 1)
    g_mask = ~(r_mask | b_mask)
    return r_mask, g_mask, b_mask


def bilinear(mosaic):
    """Bilinear demosaic of an RGGB mosaic. Returns an (H, W, 3) float image.

    Each channel is interpolated from its own measured neighbors only, with the
    border handled so edge pixels average over the neighbors they actually have.
    """
    mosaic = np.asarray(mosaic, dtype=float)
    if mosaic.ndim != 2:
        raise ValueError(f"expected a 2-D mosaic, got shape {mosaic.shape}")

    r_mask, g_mask, b_mask = site_masks(mosaic.shape)

    # R and B sit on a 2x2 lattice: 2 neighbors along a row or column, 4 on the
    # diagonals. G sits on a quincunx: 4 neighbors in a plus shape.
    k_rb = np.array([[1.0, 2.0, 1.0],
                     [2.0, 4.0, 2.0],
                     [1.0, 2.0, 1.0]])
    k_g = np.array([[0.0, 1.0, 0.0],
                    [1.0, 4.0, 1.0],
                    [0.0, 1.0, 0.0]])

    out = np.empty(mosaic.shape + (3,))
    for c, (mask, kernel) in enumerate(((r_mask, k_rb), (g_mask, k_g), (b_mask, k_rb))):
        weights = mask.astype(float)
        num = _filter3x3(mosaic * weights, kernel)
        den = _filter3x3(weights, kernel)
        out[..., c] = np.where(mask, mosaic, num / den)
    return out


def _filter3x3(img, kernel):
    """Correlate `img` with a 3x3 `kernel`, treating everything outside the image as zero."""
    h, w = img.shape
    padded = np.pad(img, 1)
    result = np.zeros_like(img)
    for dr in range(3):
        for dc in range(3):
            if kernel[dr, dc] != 0:
                result += kernel[dr, dc] * padded[dr:dr + h, dc:dc + w]
    return result


def mhc(mosaic):
    """Malvar, He and Cutler demosaic of an RGGB mosaic. Returns an (H, W, 3) float image.

    Fixed linear filters only: convolve with each kernel in MHC_KERNELS, then pick
    the result per site with the masks. No per-pixel branching.
    """
    mosaic = np.asarray(mosaic, dtype=float)
    if mosaic.ndim != 2:
        raise ValueError(f"expected a 2-D mosaic, got shape {mosaic.shape}")

    rows, cols = np.indices(mosaic.shape)
    r_mask = (rows % 2 == 0) & (cols % 2 == 0)
    b_mask = (rows % 2 == 1) & (cols % 2 == 1)
    gr_mask = (rows % 2 == 0) & (cols % 2 == 1)  # G in a red row
    gb_mask = (rows % 2 == 1) & (cols % 2 == 0)  # G in a blue row

    # One convolution per pattern; /8 turns the integer weights into averages.
    g_at_rb = _filter5x5(mosaic, G_AT_RB) / 8.0
    rb_at_g_row = _filter5x5(mosaic, RB_AT_G_SAME_ROW) / 8.0
    rb_at_g_col = _filter5x5(mosaic, RB_AT_G_SAME_COL) / 8.0
    rb_at_br = _filter5x5(mosaic, RB_AT_BR) / 8.0

    out = np.empty(mosaic.shape + (3,))
    # R: measured / same-row at Gr / same-col at Gb / diagonals at B.
    out[..., 0] = (r_mask * mosaic + gr_mask * rb_at_g_row
                   + gb_mask * rb_at_g_col + b_mask * rb_at_br)
    # G: measured at both greens; G_AT_RB at every R and B site.
    out[..., 1] = (gr_mask | gb_mask) * mosaic + (r_mask | b_mask) * g_at_rb
    # B: measured / same-row at Gb / same-col at Gr / diagonals at R.
    out[..., 2] = (b_mask * mosaic + gb_mask * rb_at_g_row
                   + gr_mask * rb_at_g_col + r_mask * rb_at_br)
    return out


def _filter5x5(img, kernel):
    """Correlate `img` with a 5x5 `kernel`, reflecting at the border.

    mode='reflect' skips the edge pixel (numpy's name for cv2.BORDER_REFLECT_101).
    mode='symmetric' / cv2.BORDER_REFLECT repeats the edge, which puts the wrong
    Bayer color into the pad and mixes channels in MHC's outer two rows/cols.
    """
    h, w = img.shape
    padded = np.pad(img, 2, mode="reflect")
    result = np.zeros_like(img, dtype=float)
    for dr in range(5):
        for dc in range(5):
            if kernel[dr, dc] != 0:
                result += kernel[dr, dc] * padded[dr:dr + h, dc:dc + w]
    return result


def interior(img, margin):
    """`img` with `margin` pixels removed from every side."""
    if margin < 0:
        raise ValueError(f"margin must be >= 0, got {margin}")
    if margin == 0:
        return img
    return img[margin:-margin, margin:-margin]
