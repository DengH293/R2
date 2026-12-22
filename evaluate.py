"""Unified evaluation entry point for R2 (3DMatch/3DLoMatch and KITTI)."""

from __future__ import annotations

import argparse
import os

from r2.config import get_dataset_type, load_config
from r2.models import R2


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate R2 from a dataset configuration under configs/."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to a Python config exporting CONFIG (e.g., configs/r2_3dmatch_original.py).",
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint (.pth).")
    parser.add_argument("--data-root", type=str, default=None, help="Path to dataset root directory.")
    parser.add_argument("--save-dir", type=str, default=None, help="Output directory for logs and metrics.")
    parser.add_argument("--fps-n", type=int, default=None, help="Override FPS anchor count per view (default: 1500).")
    parser.add_argument(
        "--tta",
        action="store_true",
        help="Enable optional TTA during KITTI evaluation (for 3DMatch TTA, use `python -m r2.tta` or `scripts/eval_3dmatch_tta.sh`).",
    )
    parser.add_argument(
        "--tta-mode",
        choices=["gated33", "yaw4-min"],
        default="gated33",
        help="Optional TTA mode for KITTI evaluation.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    config_path = os.path.abspath(args.config)
    config = load_config(config_path, model_cls=R2)
    dataset = get_dataset_type(config)
    if dataset == "3dmatch":
        if args.tta:
            raise SystemExit(
                "3DMatch/3DLoMatch TTA is run via `python -m r2.tta` "
                "(or `bash scripts/eval_3dmatch_tta.sh`), not `evaluate.py --tta`."
            )
        from r2.engines.eval_3dmatch import run_eval

        run_eval(config, args)
    elif dataset == "kitti":
        from r2.engines.eval_kitti import run_eval

        run_eval(config, args)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")


if __name__ == "__main__":
    main()
