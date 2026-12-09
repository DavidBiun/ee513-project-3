# Vendored from project_2/src/isp/__init__.py (course repo 6355499).
# Project 3 export is load, calibration, and the display pipeline only.
"""Classical image signal processor vendored from Project 2.

    from isp import run_isp, run_isp_file, load_calibration, PipelineConfig

    rgb = run_isp_file("capture.NEF")
"""

from isp.calibration import Calibration, default_calibration, ensure_maps, save_defaults
from isp.io import align_to_rggb, as_shot_wb_gains, load_raw, load_rggb
from isp.pipeline import PipelineConfig, run_isp, run_isp_file

load_calibration = default_calibration

__all__ = [
    "Calibration",
    "PipelineConfig",
    "align_to_rggb",
    "as_shot_wb_gains",
    "default_calibration",
    "ensure_maps",
    "load_calibration",
    "load_raw",
    "load_rggb",
    "run_isp",
    "run_isp_file",
    "save_defaults",
]

__version__ = "0.1.0"
