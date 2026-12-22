"""Prepare per-pair overlap masks for 3DMatch training on the CPU."""

import argparse
import sys
import tempfile
import zipfile
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from r2.config import get_dataset_type, load_config
from r2.datasets.threedmatch import (
    ThreeDMatchArchetypePairDataset,
    compute_overlap_mask_np,
    make_transform_np,
)


def masks_match(path: Path, ref_size: int, src_size: int) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            ref, src = data["ref_masks"], data["src_masks"]
            return (
                ref.shape == (ref_size,)
                and src.shape == (src_size,)
                and ref.dtype == src.dtype == np.bool_
            )
    except (EOFError, KeyError, TypeError, ValueError, zipfile.BadZipFile, zlib.error):
        return False


def save_masks(path: Path, ref: np.ndarray, src: np.ndarray) -> None:
    """Replace the destination only after the compressed file has been closed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        output = Path(tmp) / path.name
        np.savez_compressed(output, ref_masks=ref, src_masks=src)
        output.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", help="3DMatch root containing metadata/ and data/")
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs/r2_3dmatch_original.py"),
        help="3DMatch training configuration",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Recompute existing masks as well"
    )
    args = parser.parse_args()
    config = load_config(args.config)
    if get_dataset_type(config) != "3dmatch":
        parser.error("Use a 3DMatch configuration.")
    data = config["data"]
    dataset = ThreeDMatchArchetypePairDataset(
        dataset_root=args.data_root or data["dataset_root"],
        check_masks=False,
        **data["train_dataset"],
    )
    # Neighboring pairs often share a fragment. Keep points in their original order.
    load_cloud = lru_cache(maxsize=16)(dataset.load_point_cloud)
    pairs = list(dataset.overlap_mask_pairs())
    written = 0
    for meta, filename in tqdm(pairs, desc="3DMatch overlap masks", unit="pair"):
        path = Path(filename)
        ref = load_cloud(meta["pcd0"])
        src = load_cloud(meta["pcd1"])
        if not args.overwrite and masks_match(path, len(ref), len(src)):
            continue
        transform = make_transform_np(meta["rotation"], meta["translation"])
        masks = compute_overlap_mask_np(ref, src, transform, dataset.crop_positive_radius)
        save_masks(path, *masks)
        written += 1
    print(f"Overlap masks: {written:,} written, {len(pairs) - written:,} reused.")


if __name__ == "__main__":
    main()
