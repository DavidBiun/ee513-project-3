# Vendored from project_2/src/imaging/exif.py (course repo 6355499).
"""Maker-note tags through ExifTool, and the check that a series came from one camera and lens.

The D5200 writes no LensModel to its standard EXIF. The lens is identified only by the
Nikon MakerNote LensData, which is encrypted with the body serial number and shutter count,
so these are read with ExifTool rather than tifffile.
"""

import exiftool
import numpy as np
import tifffile

LENS_TAGS = ["Composite:LensID", "MakerNotes:SerialNumber", "EXIF:FocalLength",
             "EXIF:FocalLengthIn35mmFormat", "Composite:ImageSize"]
SHOT_TAGS = ["MakerNotes:FocusMode", "MakerNotes:FocusDistance",
             "MakerNotes:VibrationReduction", "MakerNotes:ShootingMode"]


def read_tags(paths, tags):
    with exiftool.ExifToolHelper(common_args=["-G"]) as et:
        return et.get_tags([str(p) for p in paths], tags)


def lens_id(path):
    """The fingerprint of the camera that made this raw file:
    (lens, body serial number, focal length, 35 mm equivalent, raw image size)."""
    meta = read_tags([path], LENS_TAGS)[0]
    return tuple(meta.get(t, "unknown") for t in LENS_TAGS)


def assert_one_camera(paths):
    ids = {lens_id(p) for p in paths}
    if len(ids) != 1:
        raise SystemExit(f"more than one camera in this series:\n  " +
                         "\n  ".join(map(str, ids)))
    return ids.pop()


def noise_profile(path):
    """DNG tag 51041, if this file carries it. Otherwise None."""
    with tifffile.TiffFile(path) as t:
        for page in t.pages:
            tags = getattr(page, "tags", None)
            if not tags:
                continue
            for tag in tags.values():
                if getattr(tag, "name", "") == "NoiseProfile" or getattr(tag, "code", None) == 51041:
                    return np.asarray(tag.value, dtype=float).ravel()
    try:
        meta = read_tags([path], ["EXIF:NoiseProfile"])[0]
    except Exception:
        return None
    for key, value in meta.items():
        if "NoiseProfile" in key and value not in (None, ""):
            return np.asarray(value, dtype=float).ravel()
    return None
