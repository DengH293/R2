"""Dataset adapters for indoor (3DMatch / 3DLoMatch) and outdoor (KITTI) registration."""

from .threedmatch import ThreeDMatchArchetypePairDataset, build_symmetric_archetype_gt
from .kitti import KITTIPairs, unique_sample

__all__ = [
    "ThreeDMatchArchetypePairDataset",
    "build_symmetric_archetype_gt",
    "KITTIPairs",
    "unique_sample",
]
