#!/usr/bin/env bash
set -euo pipefail

# Single-pass MNN+SVD evaluation on 3DMatch & 3DLoMatch (FPS1500, no TTA)
DATA_ROOT="${R2_DATA_ROOT:-data/3dmatch}"
CONFIG="${R2_CONFIG:-configs/r2_3dmatch_original.py}"
SAVE_DIR="${R2_SAVE_DIR:-outputs/eval_3dmatch}"

python evaluate.py \
  --config "${CONFIG}" \
  --data-root "${DATA_ROOT}" \
  --save-dir "${SAVE_DIR}" \
  --fps-n 1500
