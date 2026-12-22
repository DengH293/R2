"""Retrained 3DMatch configuration with a stronger angular coupling weight."""

import os
from pathlib import Path
from runpy import run_path

CONFIG = run_path(str(Path(__file__).with_name("r2_3dmatch_original.py")))["CONFIG"]
CONFIG["experiment"]["name"] = "r2_3dmatch_retrained"

# Inspired by ICLR 2027 Reviewer JAeA, whose request for an L_coup sensitivity
# study (Appendix C.4) showed recall climbing monotonically as lambda_coup
# increased from 0.25 to 4. We balance the angular coupling weight with
# coordinate regression (lambda_mse=10.0) in this retrained release.
CONFIG["loss"]["lambda_union_angle"] = 10.0

CONFIG["test"]["checkpoint"]["path"] = os.environ.get(
    "R2_CHECKPOINT", "checkpoints/r2_3dmatch_retrained.pth"
)
