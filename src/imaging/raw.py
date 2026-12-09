# Vendored from project_2/src/imaging/raw.py (course repo 6355499).
"""Reading camera files: raw mosaics, the Bayer green plane, demosaiced BGR, EXIF exposure."""

import cv2
import numpy as np
import rawpy
import tifffile

RAW_EXTS = {".nef", ".dng", ".cr2", ".cr3", ".arw", ".raf", ".orf", ".rw2"}
JPEG_EXTS = {".jpg", ".jpeg", ".png"}


def list_nefs(folder):
    """Sorted .NEF files in a folder; an empty list if the folder does not exist."""
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() == ".nef")


def load_raw(path):
    """The visible Bayer mosaic, its CFA layout string (e.g. "RGGB"), mean black level, white level."""
    with rawpy.imread(str(path)) as raw:
        bayer = raw.raw_image_visible.copy()
        desc = raw.color_desc.decode()
        layout = "".join(desc[i] for i in raw.raw_pattern.flatten())
        black = float(np.mean(raw.black_level_per_channel))
        white = float(raw.white_level)
    return bayer, layout, black, white


def load_bgr(path):
    """8-bit BGR image; raw files are demosaiced by LibRaw, which applies no lens correction."""
    if path.suffix.lower() in RAW_EXTS:
        with rawpy.imread(str(path)) as raw:
            rgb = raw.postprocess(use_camera_wb=True, output_bps=8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return cv2.imread(str(path))


def green_plane(path):
    """Gr sites (green on the red rows) as float64 digital numbers, black level not subtracted.

    Returns (plane, info) with info keys row, col (the plane's offset in the mosaic),
    channel, black (that channel's level), blacks (all four), and white.
    """
    with rawpy.imread(str(path)) as raw:
        mosaic = raw.raw_image_visible
        pattern = raw.raw_pattern
        desc = raw.color_desc.decode()
        # The Gr site is the green in the same 2x2 row as red.
        red_row = int(np.argwhere(pattern == desc.index("R"))[0][0])
        gcol = [c for c in (0, 1) if desc[pattern[red_row, c]] == "G"][0]
        channel = int(pattern[red_row, gcol])
        plane = mosaic[red_row::2, gcol::2].astype(np.float64)
        info = {
            "row": red_row,
            "col": gcol,
            "channel": channel,
            "black": float(raw.black_level_per_channel[channel]),
            "blacks": [float(v) for v in raw.black_level_per_channel],
            "white": float(raw.white_level),
        }
    return plane, info


def linear_rgb(path, saturation):
    """Quarter-resolution linear RGB. No demosaic: one 2x2 block, one pixel.

    Each site has its own channel's black level removed; the result is divided by
    saturation minus the mean black level and clipped at 0.
    """
    with rawpy.imread(str(path)) as raw:
        mosaic = raw.raw_image_visible.astype(np.float64)
        pattern = np.asarray(raw.raw_pattern)
        desc = raw.color_desc.decode()
        blacks = [float(v) for v in raw.black_level_per_channel]
        file_white = float(raw.white_level)
    planes = {name: [] for name in "RGB"}
    layout = []
    for row in range(2):
        names = []
        for col in range(2):
            channel = int(pattern[row, col])
            name = desc[channel]
            plane = mosaic[row::2, col::2] - blacks[channel]
            planes[name].append(plane)
            names.append(name)
        layout.append("".join(names))
    rgb = np.stack([
        planes["R"][0],
        np.mean(planes["G"], axis=0),
        planes["B"][0],
    ], axis=-1)
    black = float(np.mean(blacks))
    rgb /= (saturation - black)
    rgb = np.clip(rgb, 0, None)
    info = {
        "cfa": layout[0] + layout[1],
        "blacks": blacks,
        "file_white": file_white,
        "saturation": float(saturation),
    }
    return rgb, info


def saturation_code(path, file_white):
    """The pile-up at the top of the raw histogram, if there is one.

    Returns (peak code or None, fraction of pixels at it, brightest code). A single
    hot pixel is not a saturation spike. The search stays in the top 2% of the
    file's range, where coarse quantization of a bright file would not be
    confused with the ceiling.
    """
    with rawpy.imread(str(path)) as raw:
        mosaic = raw.raw_image_visible.copy()
    top = int(file_white)
    floor = int(top * 0.98)
    counts = np.bincount(mosaic[mosaic >= floor].ravel(), minlength=top + 1)
    # A spike is a code that holds far more pixels than its neighbors.
    window = counts[floor:top + 1]
    if window.sum() == 0:
        return None, 0.0, int(mosaic.max())
    peak = int(floor + np.argmax(window))
    at_peak = int((mosaic == peak).sum())
    fraction = at_peak / mosaic.size
    # One or two pixels at the maximum is a hot pixel, not the ceiling.
    if at_peak < 100:
        return None, 0.0, int(mosaic.max())
    return peak, fraction, int(mosaic.max())


def exposure_record(path):
    """(numerator, denominator), ISO, f-number. The fraction is the grouping key."""
    with tifffile.TiffFile(path) as t:
        e = t.pages[0].tags["ExifTag"].value
    num, den = e["ExposureTime"]
    iso = e.get("ISOSpeedRatings")
    if isinstance(iso, (list, tuple)):
        iso = iso[0]
    fnum = e["FNumber"]
    return (int(num), int(den)), None if iso is None else int(iso), fnum[0] / fnum[1]


def exif_settings(path):
    """(f-number, exposure seconds, ISO) from the first IFD's EXIF."""
    with tifffile.TiffFile(path) as t:
        e = t.pages[0].tags["ExifTag"].value
    n, t_ = e["FNumber"], e["ExposureTime"]
    return n[0] / n[1], t_[0] / t_[1], e.get("ISOSpeedRatings")


def block_reduce(img, factor, stat="mean"):
    """Mean (or std) over non-overlapping factor x factor blocks; the ragged edge is dropped."""
    h, w = img.shape[:2]
    h2, w2 = (h // factor) * factor, (w // factor) * factor
    view = img[:h2, :w2].reshape(h2 // factor, factor, w2 // factor, factor)
    if stat == "mean":
        return view.mean(axis=(1, 3))
    return view.std(axis=(1, 3))
