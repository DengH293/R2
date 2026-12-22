"""KITTI Odometry adapter (pcd1 source -> pcd0 target; GT in original meter frame)."""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from r2.datasets.kitti_augment import augment_pair
from r2.datasets.threedmatch import build_symmetric_archetype_gt

DEFAULT_KITTI_ROOT = Path(os.environ.get("R2_DATA_ROOT", "data/kitti"))


def unique_sample(points: torch.Tensor, offsets: torch.Tensor, size: float):
    """Deduplicate internal spconv voxel coordinates while retaining original input points."""
    from r2.models.sparse_encoder import _voxel_coordinates

    selected = torch.arange(len(points), device=points.device)
    for _ in range(12):
        coords, _ = _voxel_coordinates(points[selected], offsets, size)
        _, inverse = torch.unique(coords, dim=0, return_inverse=True)
        n = int(inverse.max()) + 1
        if n == len(selected):
            return selected, offsets
        first = torch.full(
            (n,), len(selected), device=points.device, dtype=torch.long
        )
        first.scatter_reduce_(
            0, inverse, torch.arange(len(selected), device=points.device), reduce="amin"
        )
        first = first.sort().values
        counts = torch.bincount(coords[first, 0].long(), minlength=len(offsets))
        selected = selected[first]
        offsets = counts.cumsum(0)
    raise RuntimeError("Internal voxel uniqueness did not stabilize")


class KITTIPairs(Dataset):
    def __init__(
        self,
        split: str,
        point_limit=30000,
        augment: bool = False,
        root=DEFAULT_KITTI_ROOT,
        geometry_augmentation=None,
    ):
        assert split in ["train", "val", "test"]
        self.root = Path(root)
        self.split = split
        self.point_limit = point_limit
        self.augment = augment
        self.epoch = 0
        self.geometry_augmentation = geometry_augmentation or {}
        self.last_augmentation_report = None
        if self.geometry_augmentation.get("enabled", False) and not augment:
            raise ValueError("Geometry augmentation is training-only")
        assert not augment or split == "train"
        with (self.root / "metadata" / f"{split}.pkl").open("rb") as f:
            self.metadata = pickle.load(f)

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, index):
        m = self.metadata[index]
        rng = np.random.default_rng(
            3407 + index + 10000 * self.epoch if self.augment else 3407 + index
        )
        clouds = []
        for key in ["pcd1", "pcd0"]:
            p = np.asarray(
                np.load(self.root / "KITTI" / m[key]), dtype=np.float32
            )[:, :3]
            assert np.isfinite(p).all() and len(p) >= 3
            if self.point_limit and len(p) > self.point_limit:
                p = p[rng.choice(len(p), self.point_limit, replace=False)]
            clouds.append(p)
        src, tgt = clouds
        ref = "src" if len(src) >= len(tgt) else "tgt"
        transform = np.asarray(m["transform"], dtype=np.float32)
        r, t = transform[:3, :3], transform[:3, 3]
        if self.augment and self.geometry_augmentation.get("enabled", False):
            src, tgt, self.last_augmentation_report = augment_pair(
                src, tgt, r, t, rng, self.geometry_augmentation
            )
            ref = "src" if len(src) >= len(tgt) else "tgt"
        if self.augment:
            rotations = []
            translations = []
            for _ in range(2):
                angle = rng.uniform(-np.pi, np.pi)
                c, s = np.cos(angle), np.sin(angle)
                rotations.append(
                    np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
                )
                translations.append(rng.uniform(-2.0, 2.0, 3).astype(np.float32))
            rs, rt = rotations
            ts, tt = translations
            src = src @ rs.T + ts
            tgt = tgt @ rt.T + tt
            r = rt @ r @ rs.T
            t = t @ rt.T + tt - ts @ r.T
            src += (rng.random(src.shape, dtype=np.float32) - 0.5) * 0.01
            tgt += (rng.random(tgt.shape, dtype=np.float32) - 0.5) * 0.01
        center = 0.5 * (src.mean(0) + tgt.mean(0))
        scale = float(np.ptp(src if ref == "src" else tgt, axis=0).max() + 1e-6)
        nt = (t + center @ r.T - center) / scale
        a, b = (src - center) / scale, (tgt - center) / scale
        x, y, *_ = build_symmetric_archetype_gt(a, b, r, nt, ref)
        assert np.allclose(a @ r.T + nt, (src @ r.T + t - center) / scale, atol=2e-6)
        return dict(
            P_src=torch.from_numpy(a),
            P_tgt=torch.from_numpy(b),
            X_src_mid_gt=torch.from_numpy(x),
            X_tgt_mid_gt=torch.from_numpy(y),
            ref_is_tgt=int(ref == "tgt"),
            center=torch.from_numpy(center),
            scale=torch.tensor(scale),
            R_gt=torch.from_numpy(r),
            t_gt=torch.from_numpy(t),
            scene_name=str(m["seq_id"]),
            frag_id0=int(m["frame1"]),
            frag_id1=int(m["frame0"]),
        )
