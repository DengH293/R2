#!/usr/bin/env bash
set -euo pipefail

# Rigidity-guided TTA evaluation on 3DMatch & 3DLoMatch (FPS1500, progressive32)
DATA_ROOT="${R2_DATA_ROOT:-data/3dmatch}"
CONFIG="${R2_CONFIG:-configs/r2_3dmatch_original.py}"
SAVE_DIR="${R2_SAVE_DIR:-outputs/eval_3dmatch_tta}"

python -m r2.tta \
  --config "${CONFIG}" \
  --data-root "${DATA_ROOT}" \
  --save-dir "${SAVE_DIR}" \
  --rotation-set progressive32 \
  --metric worst \
  --start-threshold 0.02 \
  --threshold 0.015 \
  --max-passes 33 \
  --fps-n 1500
