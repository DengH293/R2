#!/usr/bin/env bash
set -euo pipefail

# Single-pass KITTI Odometry evaluation.
DATA_ROOT="${R2_DATA_ROOT:-data/kitti}"
CKPT="${R2_CHECKPOINT:-checkpoints/r2_kitti.pth}"
SAVE_DIR="${R2_SAVE_DIR:-outputs/eval_kitti}"

python evaluate.py \
  --config configs/r2_kitti.py \
  --data-root "${DATA_ROOT}" \
  --checkpoint "${CKPT}" \
  --save-dir "${SAVE_DIR}" \
  --fps-n 1500
