import os.path as osp
import pickle
from typing import Dict, Optional, Tuple
import math
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from scipy.spatial import cKDTree


def random_rotation(max_angle_deg: float = 45.0) -> np.ndarray:
    theta = math.radians(random.uniform(-max_angle_deg, max_angle_deg))
    axis = np.random.randn(3).astype(np.float32)
    axis /= np.linalg.norm(axis) + 1e-08
    x, y, z = axis
    c = math.cos(theta)
    s = math.sin(theta)
    C = 1.0 - c
    R = np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ],
        dtype=np.float32,
    )
    return R


def apply_transform_np(points: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return points @ R.T + t[None, :]


def make_transform_np(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = np.asarray(R, dtype=np.float32).reshape(3, 3)
    T[:3, 3] = np.asarray(t, dtype=np.float32).reshape(3)
    return T


def apply_transform4_np(points: np.ndarray, T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    return points @ R.T + t[None, :]


def uniform_2_sphere(num: int = None) -> np.ndarray:
    if num is not None:
        phi = np.random.uniform(0.0, 2 * np.pi, num)
        cos_theta = np.random.uniform(-1.0, 1.0, num)
    else:
        phi = np.random.uniform(0.0, 2 * np.pi)
        cos_theta = np.random.uniform(-1.0, 1.0)
    theta = np.arccos(cos_theta)
    x = np.sin(theta) * np.cos(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(theta)
    return np.stack((x, y, z), axis=-1).astype(np.float32)


def get_nearest_neighbor(
    q_points: np.ndarray, s_points: np.ndarray, return_index: bool = False
):
    s_tree = cKDTree(s_points)
    distances, indices = s_tree.query(q_points, k=1)
    if return_index:
        return (distances, indices)
    return distances


def compute_overlap_np(
    ref_points: np.ndarray,
    src_points: np.ndarray,
    transform: Optional[np.ndarray] = None,
    positive_radius: float = 0.1,
) -> float:
    if transform is not None:
        src_points = apply_transform4_np(src_points, transform)
    nn_distances = get_nearest_neighbor(ref_points, src_points)
    return float(np.mean(nn_distances < positive_radius))


def compute_overlap_mask_np(
    ref_points: np.ndarray,
    src_points: np.ndarray,
    transform: np.ndarray,
    positive_radius: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray]:
    src_warp = apply_transform4_np(src_points, transform)
    d_ref = get_nearest_neighbor(ref_points, src_warp)
    d_src = get_nearest_neighbor(src_warp, ref_points)
    ref_mask = d_ref < positive_radius
    src_mask = d_src < positive_radius
    return (ref_mask.astype(np.bool_), src_mask.astype(np.bool_))


def build_symmetric_archetype_gt(P_src, P_tgt, R_gt, t_gt, ref_view: str = "src"):
    P_src = np.asarray(P_src, dtype=np.float32)
    P_tgt = np.asarray(P_tgt, dtype=np.float32)
    R_gt = np.asarray(R_gt, dtype=np.float32).reshape(3, 3)
    t_gt = np.asarray(t_gt, dtype=np.float32).reshape(3)
    ref_view = str(ref_view).lower()
    if ref_view not in ["src", "tgt"]:
        raise ValueError(f"ref_view must be 'src' or 'tgt', got: {ref_view}")
    t_A = (0.5 * t_gt).astype(np.float32)
    t_B = (-0.5 * (t_gt @ R_gt)).astype(np.float32)
    if ref_view == "src":
        R_B = np.eye(3, dtype=np.float32)
        R_A = R_gt.astype(np.float32)
        X_src_mid = P_src - t_B[None, :]
        X_tgt_mid = (P_tgt - t_A[None, :]) @ R_A
    else:
        R_A = np.eye(3, dtype=np.float32)
        R_B = R_gt.T.astype(np.float32)
        X_tgt_mid = P_tgt - t_A[None, :]
        X_src_mid = (P_src - t_B[None, :]) @ R_B
    return (
        X_src_mid.astype(np.float32),
        X_tgt_mid.astype(np.float32),
        R_A.astype(np.float32),
        t_A.astype(np.float32),
        R_B.astype(np.float32),
        t_B.astype(np.float32),
    )


class ThreeDMatchArchetypePairDataset(Dataset):

    def __init__(
        self,
        dataset_root: str,
        subset: str = "train",
        point_limit: Optional[int] = None,
        center_input: bool = True,
        overlap_threshold: Optional[float] = None,
        use_augmentation: bool = True,
        augmentation_noise: float = 0.005,
        augmentation_rotation: float = 0.45,
        augmentation_translation: float = 0.1,
        augmentation_crop: bool = False,
        crop_probability: float = 1.0,
        point_keep_ratio: float = 1.0,
        rotated: bool = True,
        crop_overlap_meta_thresh: float = 0.3,
        crop_min_overlap_after: float = 0.1,
        crop_max_overlap_after: float = 1.0,
        crop_positive_radius: float = 0.1,
        augmentation_overlap_slab_crop: bool = False,
        overlap_slab_crop_probability: float = 0.0,
        overlap_slab_crop_meta_thresh: float = 0.3,
        overlap_slab_crop_target_min: float = 0.1,
        overlap_slab_crop_target_max: float = 0.3,
        overlap_slab_crop_target_tolerance: float = 0.025,
        overlap_slab_crop_min_keep_ratio: float = 0.5,
        overlap_slab_crop_min_points: int = 3000,
        overlap_slab_crop_max_attempts: int = 8,
        augmentation_shared_ball_cutout: bool = False,
        shared_ball_cutout_probability: float = 0.0,
        shared_ball_cutout_remove_ratio_min: float = 0.05,
        shared_ball_cutout_remove_ratio_max: float = 0.15,
        shared_ball_cutout_min_points: int = 3000,
        shared_ball_cutout_min_overlap_after: float = 0.1,
        shared_ball_cutout_max_attempts: int = 8,
        augmentation_swap_src_tgt: bool = False,
        swap_src_tgt_probability: float = 0.0,
        *,
        check_masks: bool = True,
    ):
        super().__init__()
        self.dataset_root = dataset_root
        self.metadata_root = osp.join(self.dataset_root, "metadata")
        self.data_root = osp.join(self.dataset_root, "data")
        if not osp.isdir(self.metadata_root):
            raise FileNotFoundError(f"metadata_root not found: {self.metadata_root}")
        if not osp.isdir(self.data_root):
            raise FileNotFoundError(f"data_root not found: {self.data_root}")
        self.subset = subset
        self.point_limit = point_limit
        self.center_input = center_input
        self.overlap_threshold = overlap_threshold
        self.use_augmentation = bool(use_augmentation)
        self.aug_noise = float(augmentation_noise)
        self.aug_rotation = float(augmentation_rotation)
        self.aug_translation = float(augmentation_translation)
        self.rotated = bool(rotated)
        self.augmentation_crop = bool(augmentation_crop)
        self.crop_probability = float(crop_probability)
        self.point_keep_ratio = float(point_keep_ratio)
        if not 0.0 <= self.crop_probability <= 1.0:
            raise ValueError("crop_probability must be in [0, 1].")
        self.crop_overlap_meta_thresh = float(crop_overlap_meta_thresh)
        self.crop_min_overlap_after = float(crop_min_overlap_after)
        self.crop_max_overlap_after = float(crop_max_overlap_after)
        self.crop_positive_radius = float(crop_positive_radius)
        if not 0.0 <= self.crop_min_overlap_after <= self.crop_max_overlap_after <= 1.0:
            raise ValueError(
                "crop overlap bounds must satisfy 0 <= crop_min_overlap_after <= crop_max_overlap_after <= 1"
            )
        self.augmentation_overlap_slab_crop = bool(augmentation_overlap_slab_crop)
        self.overlap_slab_crop_probability = float(overlap_slab_crop_probability)
        self.overlap_slab_crop_meta_thresh = float(overlap_slab_crop_meta_thresh)
        self.overlap_slab_crop_target_min = float(overlap_slab_crop_target_min)
        self.overlap_slab_crop_target_max = float(overlap_slab_crop_target_max)
        self.overlap_slab_crop_target_tolerance = float(
            overlap_slab_crop_target_tolerance
        )
        self.overlap_slab_crop_min_keep_ratio = float(overlap_slab_crop_min_keep_ratio)
        self.overlap_slab_crop_min_points = int(overlap_slab_crop_min_points)
        self.overlap_slab_crop_max_attempts = int(overlap_slab_crop_max_attempts)
        if self.augmentation_crop and self.augmentation_overlap_slab_crop:
            raise ValueError(
                "augmentation_crop and augmentation_overlap_slab_crop are mutually exclusive."
            )
        if not 0.0 <= self.overlap_slab_crop_probability <= 1.0:
            raise ValueError("overlap_slab_crop_probability must be in [0, 1].")
        if not 0.0 <= self.overlap_slab_crop_meta_thresh <= 1.0:
            raise ValueError("overlap_slab_crop_meta_thresh must be in [0, 1].")
        if (
            not 0.0
            <= self.overlap_slab_crop_target_min
            <= self.overlap_slab_crop_target_max
            <= 1.0
        ):
            raise ValueError(
                "overlap slab target bounds must satisfy 0 <= min <= max <= 1."
            )
        if not 0.0 < self.overlap_slab_crop_target_tolerance <= 1.0:
            raise ValueError("overlap_slab_crop_target_tolerance must be in (0, 1].")
        if not 0.0 < self.overlap_slab_crop_min_keep_ratio <= 1.0:
            raise ValueError("overlap_slab_crop_min_keep_ratio must be in (0, 1].")
        if self.overlap_slab_crop_min_points < 1:
            raise ValueError("overlap_slab_crop_min_points must be positive.")
        if self.overlap_slab_crop_max_attempts < 1:
            raise ValueError("overlap_slab_crop_max_attempts must be positive.")
        self.augmentation_shared_ball_cutout = bool(augmentation_shared_ball_cutout)
        self.shared_ball_cutout_probability = float(shared_ball_cutout_probability)
        self.shared_ball_cutout_remove_ratio_min = float(
            shared_ball_cutout_remove_ratio_min
        )
        self.shared_ball_cutout_remove_ratio_max = float(
            shared_ball_cutout_remove_ratio_max
        )
        self.shared_ball_cutout_min_points = int(shared_ball_cutout_min_points)
        self.shared_ball_cutout_min_overlap_after = float(
            shared_ball_cutout_min_overlap_after
        )
        self.shared_ball_cutout_max_attempts = int(shared_ball_cutout_max_attempts)
        if not 0.0 <= self.shared_ball_cutout_probability <= 1.0:
            raise ValueError("shared_ball_cutout_probability must be in [0, 1].")
        if (
            not 0.0
            < self.shared_ball_cutout_remove_ratio_min
            <= self.shared_ball_cutout_remove_ratio_max
            < 1.0
        ):
            raise ValueError(
                "shared ball cutout removal ratios must satisfy 0 < min <= max < 1."
            )
        if self.shared_ball_cutout_min_points < 1:
            raise ValueError("shared_ball_cutout_min_points must be positive.")
        if not 0.0 <= self.shared_ball_cutout_min_overlap_after <= 1.0:
            raise ValueError("shared_ball_cutout_min_overlap_after must be in [0, 1].")
        if self.shared_ball_cutout_max_attempts < 1:
            raise ValueError("shared_ball_cutout_max_attempts must be positive.")
        self.augmentation_swap_src_tgt = bool(augmentation_swap_src_tgt)
        self.swap_src_tgt_probability = float(swap_src_tgt_probability)
        if not 0.0 <= self.swap_src_tgt_probability <= 1.0:
            raise ValueError("swap_src_tgt_probability must be in [0, 1].")
        meta_path = osp.join(self.metadata_root, f"{subset}.pkl")
        if not osp.isfile(meta_path):
            raise FileNotFoundError(f"metadata file not found: {meta_path}")
        with open(meta_path, "rb") as f:
            metadata_list = pickle.load(f)
        if overlap_threshold is not None:
            metadata_list = [
                m for m in metadata_list if m.get("overlap", 1.0) > overlap_threshold
            ]
        self.metadata_list = metadata_list
        print(f"[3DMatch] {subset}: {len(self.metadata_list):,} pairs")
        if check_masks:
            for _, path in self.overlap_mask_pairs():
                if not osp.isfile(path):
                    raise FileNotFoundError(
                        f"Missing overlap mask: {path}\n"
                        f'Run python scripts/prepare_masks.py --data-root "{dataset_root}" '
                        "before training."
                    )

    def __len__(self):
        return len(self.metadata_list)

    def _mask_path(self, scene_name: str, ref_frame: str, src_frame: str) -> str:
        return osp.join(
            self.data_root,
            f"train_pair_overlap_masks/{scene_name}/masks_{ref_frame}_{src_frame}.npz",
        )

    def overlap_mask_pairs(self):
        """Yield the metadata and mask path for every pair eligible for cropping."""
        if (
            self.augmentation_crop
            and self.point_keep_ratio < 1.0
            and self.crop_probability > 0.0
        ):
            threshold = self.crop_overlap_meta_thresh
        elif (
            self.augmentation_overlap_slab_crop
            and self.overlap_slab_crop_probability > 0.0
        ):
            threshold = self.overlap_slab_crop_meta_thresh
        else:
            return
        for meta in self.metadata_list:
            if float(meta.get("overlap", 0.0)) > threshold:
                yield meta, self._mask_path(
                    meta["scene_name"], meta["frag_id0"], meta["frag_id1"]
                )

    def load_point_cloud(self, rel_path: str) -> np.ndarray:
        full_path = osp.join(self.data_root, rel_path)
        if not osp.isfile(full_path):
            dirpath, filename = osp.split(full_path)
            alt_path = osp.normpath(osp.join(dirpath, "fragments", filename))
            if osp.isfile(alt_path):
                full_path = alt_path
            else:
                raise FileNotFoundError(
                    f"point cloud file not found.\ntried: {full_path}\nand  : {alt_path}"
                )
        pts = torch.load(full_path, map_location="cpu", weights_only=False)
        if isinstance(pts, torch.Tensor):
            pts = pts.cpu().numpy()
        pts = np.asarray(pts, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] < 3:
            raise ValueError(f"Invalid point shape {pts.shape} in {full_path}")
        return pts[:, :3].astype(np.float32)

    def _augment_noise_only(self, P_tgt_world: np.ndarray, P_src_world: np.ndarray):
        if not self.use_augmentation or self.aug_noise <= 0:
            return (P_tgt_world, P_src_world)
        P_tgt_world = (
            P_tgt_world
            + (np.random.rand(*P_tgt_world.shape).astype(np.float32) - 0.5)
            * self.aug_noise
        )
        P_src_world = (
            P_src_world
            + (np.random.rand(*P_src_world.shape).astype(np.float32) - 0.5)
            * self.aug_noise
        )
        return (P_tgt_world, P_src_world)

    def _augment_independent_rotations(self, P_tgt, P_src, R_gt, t_gt):
        if not self.use_augmentation or not self.rotated or self.aug_rotation <= 0:
            return (P_tgt, P_src, R_gt, t_gt)
        max_deg = self.aug_rotation * 180.0
        R_src_aug = random_rotation(max_angle_deg=max_deg).astype(np.float32)
        R_tgt_aug = random_rotation(max_angle_deg=max_deg).astype(np.float32)
        P_src2 = P_src @ R_src_aug.T
        P_tgt2 = P_tgt @ R_tgt_aug.T
        R_gt2 = (R_tgt_aug @ R_gt @ R_src_aug.T).astype(np.float32)
        t_gt2 = (t_gt @ R_tgt_aug.T).astype(np.float32)
        return (P_tgt2, P_src2, R_gt2, t_gt2)

    def _augment_independent_translations(self, P_tgt, P_src, R_gt, t_gt):
        if not self.use_augmentation or self.aug_translation <= 0:
            return (P_tgt, P_src, R_gt, t_gt)
        max_shift = float(self.aug_translation)
        t_src = np.random.uniform(-max_shift, max_shift, size=(3,)).astype(np.float32)
        t_tgt = np.random.uniform(-max_shift, max_shift, size=(3,)).astype(np.float32)
        P_src2 = P_src + t_src[None, :]
        P_tgt2 = P_tgt + t_tgt[None, :]
        R_gt2 = R_gt.astype(np.float32)
        t_gt2 = (t_gt + t_tgt - t_src @ R_gt2.T).astype(np.float32)
        return (P_tgt2, P_src2, R_gt2, t_gt2)

    def _augment_swap_src_tgt(self, P_tgt, P_src, R_gt, t_gt):
        enabled = (
            self.use_augmentation
            and self.augmentation_swap_src_tgt
            and (self.swap_src_tgt_probability > 0.0)
        )
        if not enabled or np.random.random() >= self.swap_src_tgt_probability:
            return (P_tgt, P_src, R_gt, t_gt, False)
        R_inverse = R_gt.T.astype(np.float32)
        t_inverse = (-(t_gt @ R_gt)).astype(np.float32)
        return (P_src, P_tgt, R_inverse, t_inverse, True)

    def _load_overlap_masks(self, scene_name: str, ref_frame: str, src_frame: str):
        path = self._mask_path(scene_name, ref_frame, src_frame)
        with np.load(path, allow_pickle=False) as data:
            return data["ref_masks"], data["src_masks"]

    def _random_crop(self, ref_points, src_points, ref_masks, src_masks, p_keep):
        """Planar overlap-reducing crop adapted from PARE-Net."""
        rand_xyz = uniform_2_sphere()
        centroid = np.mean(ref_points, axis=0)
        dist_from_plane = np.dot(ref_points - centroid, rand_xyz)
        mask1 = dist_from_plane > np.percentile(dist_from_plane, (1.0 - p_keep) * 100)
        mask2 = dist_from_plane < np.percentile(dist_from_plane, p_keep * 100)
        mask = mask1 if ref_masks[mask1].sum() < ref_masks[mask2].sum() else mask2
        ref_points = ref_points[mask]
        rand_xyz = uniform_2_sphere()
        centroid = np.mean(src_points, axis=0)
        dist_from_plane = np.dot(src_points - centroid, rand_xyz)
        mask1 = dist_from_plane > np.percentile(dist_from_plane, (1.0 - p_keep) * 100)
        mask2 = dist_from_plane < np.percentile(dist_from_plane, p_keep * 100)
        mask = mask1 if src_masks[mask1].sum() < src_masks[mask2].sum() else mask2
        src_points = src_points[mask]
        return (ref_points, src_points)

    def _overlap_slab_crop(
        self, ref_points, src_points, R_gt, t_gt, ref_overlap_mask, src_overlap_mask
    ):
        """Create a low-overlap pair with two parallel cuts in one GT frame.

        The reference keeps one side of the axis and the aligned source keeps the
        opposite side. Their common geometry is therefore one contiguous slab,
        instead of two unrelated fragments produced by independent random planes.
        """
        src_aligned = apply_transform_np(src_points, R_gt, t_gt)
        ref_overlap_mask = np.asarray(ref_overlap_mask, dtype=np.bool_)
        src_overlap_mask = np.asarray(src_overlap_mask, dtype=np.bool_)
        if (
            ref_overlap_mask.shape[0] != ref_points.shape[0]
            or src_overlap_mask.shape[0] != src_points.shape[0]
        ):
            raise ValueError(
                "Overlap mask length does not match the sampled point cloud."
            )
        min_keep = self.overlap_slab_crop_min_keep_ratio
        keep_quantiles = np.linspace(min_keep, max(min_keep, 0.8), num=7)
        target_low = self.overlap_slab_crop_target_min
        target_high = self.overlap_slab_crop_target_max
        transform = make_transform_np(R_gt, t_gt)
        for _ in range(self.overlap_slab_crop_max_attempts):
            axis = uniform_2_sphere()
            ref_projection = ref_points @ axis
            src_projection = src_aligned @ axis
            target_overlap = np.random.uniform(target_low, target_high)
            high_values = np.quantile(ref_projection, keep_quantiles)
            low_values = np.quantile(src_projection, 1.0 - keep_quantiles)
            candidates = []
            for high in high_values:
                ref_keep = ref_projection <= high
                if int(ref_keep.sum()) < self.overlap_slab_crop_min_points:
                    continue
                for low in low_values:
                    if low >= high:
                        continue
                    src_keep = src_projection >= low
                    if int(src_keep.sum()) < self.overlap_slab_crop_min_points:
                        continue
                    ref_shared = (
                        ref_overlap_mask
                        & ref_keep
                        & (ref_projection >= low - self.crop_positive_radius)
                    )
                    src_shared = (
                        src_overlap_mask
                        & src_keep
                        & (src_projection <= high + self.crop_positive_radius)
                    )
                    estimated_overlap = min(
                        float(ref_shared.sum()) / float(ref_keep.sum()),
                        float(src_shared.sum()) / float(src_keep.sum()),
                    )
                    candidates.append(
                        (abs(estimated_overlap - target_overlap), ref_keep, src_keep)
                    )
            candidates.sort(key=lambda item: item[0])
            for _, ref_keep, src_keep in candidates[:2]:
                ref_candidate = ref_points[ref_keep]
                src_candidate = src_points[src_keep]
                ref_mask_after, src_mask_after = compute_overlap_mask_np(
                    ref_candidate,
                    src_candidate,
                    transform,
                    positive_radius=self.crop_positive_radius,
                )
                overlap_after = min(
                    float(ref_mask_after.mean()), float(src_mask_after.mean())
                )
                if (
                    target_low <= overlap_after <= target_high
                    and abs(overlap_after - target_overlap)
                    <= self.overlap_slab_crop_target_tolerance
                ):
                    return (ref_candidate, src_candidate, overlap_after)
        return (ref_points, src_points, None)

    def _shared_ball_cutout(self, ref_points, src_points, R_gt, t_gt):
        """Delete one ball from the GT-aligned union while keeping the pose unchanged.

        The source is warped into the reference frame only to define a shared spatial
        region. The resulting masks are then applied to the two original point arrays,
        so both views may be affected or the sampled ball may intersect only one view.
        Invalid samples fall back to the unmodified pair instead of replacing the pair.
        """
        enabled = (
            self.use_augmentation
            and self.augmentation_shared_ball_cutout
            and (self.shared_ball_cutout_probability > 0.0)
        )
        if not enabled or np.random.random() >= self.shared_ball_cutout_probability:
            return (ref_points, src_points, None)
        src_aligned = apply_transform_np(src_points, R_gt, t_gt)
        union = np.concatenate([ref_points, src_aligned], axis=0)
        if union.shape[0] < 2:
            return (ref_points, src_points, None)
        for _ in range(self.shared_ball_cutout_max_attempts):
            remove_ratio = np.random.uniform(
                self.shared_ball_cutout_remove_ratio_min,
                self.shared_ball_cutout_remove_ratio_max,
            )
            center = union[np.random.randint(0, union.shape[0])]
            union_dist2 = np.sum((union - center[None, :]) ** 2, axis=1)
            kth = min(
                union.shape[0] - 1,
                max(0, int(math.ceil(remove_ratio * union.shape[0])) - 1),
            )
            radius2 = float(np.partition(union_dist2, kth)[kth])
            ref_keep = np.sum((ref_points - center[None, :]) ** 2, axis=1) > radius2
            src_keep = np.sum((src_aligned - center[None, :]) ** 2, axis=1) > radius2
            if (
                int(ref_keep.sum()) < self.shared_ball_cutout_min_points
                or int(src_keep.sum()) < self.shared_ball_cutout_min_points
            ):
                continue
            ref_candidate = ref_points[ref_keep]
            src_candidate = src_points[src_keep]
            transform = make_transform_np(R_gt, t_gt)
            overlap_after = compute_overlap_np(
                ref_candidate,
                src_candidate,
                transform,
                positive_radius=self.crop_positive_radius,
            )
            if overlap_after < self.shared_ball_cutout_min_overlap_after:
                continue
            return (ref_candidate, src_candidate, overlap_after)
        return (ref_points, src_points, None)

    def __getitem__(self, index):
        meta: Dict = self.metadata_list[index]
        scene_name = meta["scene_name"]
        overlap_meta = float(meta.get("overlap", 0.0))
        frag_id0 = meta["frag_id0"]
        frag_id1 = meta["frag_id1"]
        R_gt = np.asarray(meta["rotation"], dtype=np.float32).reshape(3, 3)
        t_gt_world = np.asarray(meta["translation"], dtype=np.float32).reshape(3)
        P_tgt_full = self.load_point_cloud(meta["pcd0"])
        P_src_full = self.load_point_cloud(meta["pcd1"])
        ref_view = "src" if P_src_full.shape[0] >= P_tgt_full.shape[0] else "tgt"
        P_tgt_world = P_tgt_full
        P_src_world = P_src_full
        tgt_indices = None
        src_indices = None
        if self.point_limit is not None:
            lim = int(self.point_limit)
            if P_src_world.shape[0] > lim:
                src_indices = np.random.permutation(P_src_world.shape[0])[:lim]
                P_src_world = P_src_world[src_indices]
            if P_tgt_world.shape[0] > lim:
                tgt_indices = np.random.permutation(P_tgt_world.shape[0])[:lim]
                P_tgt_world = P_tgt_world[tgt_indices]
        P_tgt_world, P_src_world = self._augment_noise_only(P_tgt_world, P_src_world)
        P_tgt_world, P_src_world, R_gt, t_gt_world = (
            self._augment_independent_rotations(
                P_tgt_world, P_src_world, R_gt, t_gt_world
            )
        )
        P_tgt_world, P_src_world, R_gt, t_gt_world = (
            self._augment_independent_translations(
                P_tgt_world, P_src_world, R_gt, t_gt_world
            )
        )
        overlap_used = None
        if (
            self.subset != "train"
            and "overlap" in meta
            and P_tgt_world is P_tgt_full
            and P_src_world is P_src_full
            and self.crop_positive_radius == 0.1
        ):
            overlap_used = overlap_meta
        cropped = False
        if (
            self.augmentation_crop
            and self.point_keep_ratio < 1.0
            and (overlap_meta > self.crop_overlap_meta_thresh)
            and (np.random.random() < self.crop_probability)
        ):
            ref_masks, src_masks = self._load_overlap_masks(
                scene_name, meta["frag_id0"], meta["frag_id1"]
            )
            if tgt_indices is not None:
                ref_masks = ref_masks[tgt_indices]
            if src_indices is not None:
                src_masks = src_masks[src_indices]
            P_tgt_world, P_src_world = self._random_crop(
                P_tgt_world, P_src_world, ref_masks, src_masks, self.point_keep_ratio
            )
            T_now = make_transform_np(R_gt, t_gt_world)
            overlap_after = compute_overlap_np(
                P_tgt_world,
                P_src_world,
                T_now,
                positive_radius=self.crop_positive_radius,
            )
            if (
                not self.crop_min_overlap_after
                <= overlap_after
                <= self.crop_max_overlap_after
            ):
                return self.__getitem__(np.random.randint(0, len(self.metadata_list)))
            overlap_used = overlap_after
            cropped = True
        slab_cropped = False
        if (
            self.augmentation_overlap_slab_crop
            and overlap_meta > self.overlap_slab_crop_meta_thresh
            and (np.random.random() < self.overlap_slab_crop_probability)
        ):
            ref_masks, src_masks = self._load_overlap_masks(
                scene_name, meta["frag_id0"], meta["frag_id1"]
            )
            if tgt_indices is not None:
                ref_masks = ref_masks[tgt_indices]
            if src_indices is not None:
                src_masks = src_masks[src_indices]
            P_tgt_world, P_src_world, slab_overlap = self._overlap_slab_crop(
                P_tgt_world, P_src_world, R_gt, t_gt_world, ref_masks, src_masks
            )
            if slab_overlap is not None:
                overlap_used = slab_overlap
                slab_cropped = True
        P_tgt_world, P_src_world, ball_cutout_overlap = self._shared_ball_cutout(
            P_tgt_world, P_src_world, R_gt, t_gt_world
        )
        if ball_cutout_overlap is not None:
            overlap_used = ball_cutout_overlap
        P_tgt_world, P_src_world, R_gt, t_gt_world, swapped = (
            self._augment_swap_src_tgt(P_tgt_world, P_src_world, R_gt, t_gt_world)
        )
        if swapped:
            ref_view = "tgt" if ref_view == "src" else "src"
            frag_id0, frag_id1 = (frag_id1, frag_id0)
            overlap_used = None
        if overlap_used is None:
            T_now = make_transform_np(R_gt, t_gt_world)
            overlap_used = compute_overlap_np(
                P_tgt_world,
                P_src_world,
                T_now,
                positive_radius=self.crop_positive_radius,
            )
        if self.center_input:
            mu_src = P_src_world.mean(axis=0, keepdims=True)
            mu_tgt = P_tgt_world.mean(axis=0, keepdims=True)
            center = 0.5 * (mu_src + mu_tgt)
            P_src = P_src_world - center
            P_tgt = P_tgt_world - center
            delta = center @ R_gt.T - center
            t_gt_centered = (t_gt_world + delta.squeeze(0)).astype(np.float32)
        else:
            center = np.zeros((1, 3), dtype=np.float32)
            P_src = P_src_world
            P_tgt = P_tgt_world
            t_gt_centered = t_gt_world.astype(np.float32)
        if ref_view == "src":
            mn = P_src.min(axis=0)
            mx = P_src.max(axis=0)
        else:
            mn = P_tgt.min(axis=0)
            mx = P_tgt.max(axis=0)
        scale = float(np.max(mx - mn) + 1e-06)
        P_src = (P_src / scale).astype(np.float32)
        P_tgt = (P_tgt / scale).astype(np.float32)
        t_gt_centered = (t_gt_centered / scale).astype(np.float32)
        X_src_mid, X_tgt_mid, R_A, t_A, R_B, t_B = build_symmetric_archetype_gt(
            P_src, P_tgt, R_gt.astype(np.float32), t_gt_centered, ref_view=ref_view
        )
        return {
            "P_src": torch.from_numpy(P_src),
            "P_tgt": torch.from_numpy(P_tgt),
            "X_src_mid_gt": torch.from_numpy(X_src_mid),
            "X_tgt_mid_gt": torch.from_numpy(X_tgt_mid),
            "R_gt": torch.from_numpy(R_gt.astype(np.float32)),
            "t_gt": torch.from_numpy(t_gt_centered),
            "R_A": torch.from_numpy(R_A),
            "t_A": torch.from_numpy(t_A),
            "R_B": torch.from_numpy(R_B),
            "t_B": torch.from_numpy(t_B),
            "center": torch.from_numpy(center.squeeze(0)).float(),
            "ref_view": ref_view,
            "ref_is_tgt": torch.tensor(1 if ref_view == "tgt" else 0, dtype=torch.long),
            "scene_name": scene_name,
            "overlap": torch.tensor(float(overlap_used), dtype=torch.float32),
            "frag_id0": frag_id0,
            "frag_id1": frag_id1,
            "scale": torch.tensor(scale, dtype=torch.float32),
            "cropped": torch.tensor(cropped, dtype=torch.bool),
            "slab_cropped": torch.tensor(slab_cropped, dtype=torch.bool),
            "swapped": torch.tensor(swapped, dtype=torch.bool),
        }
