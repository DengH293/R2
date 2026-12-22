"""Official GeoTransformer-style evaluation for R2 on 3DMatch and 3DLoMatch."""

from __future__ import annotations

import argparse
import csv
import logging
import os
import os.path as osp
import random
from collections import defaultdict

import numpy as np
import torch
import torch.distributed as dist
from torch.amp import autocast
from torch.utils.data import DataLoader, Dataset
from torch_cluster import grid_cluster
from torch_scatter import segment_min_csr
from tqdm.auto import tqdm

from r2.checkpoints import checkpoint_sha256, read_model_weights
from r2.config import assert_model_configs_equal, load_config
from r2.datasets.threedmatch import ThreeDMatchArchetypePairDataset
from r2.losses import coordinate_regression_losses
from r2.models import R2, knn_query
from r2.ops import metric_voxel_sample

SCENE_FRAGMENTS = {
    "7-scenes-redkitchen": 60,
    "sun3d-home_at-home_at_scan1_2013_jan_1": 60,
    "sun3d-home_md-home_md_scan9_2012_sep_30": 60,
    "sun3d-hotel_uc-scan3": 55,
    "sun3d-hotel_umd-maryland_hotel1": 57,
    "sun3d-hotel_umd-maryland_hotel3": 37,
    "sun3d-mit_76_studyroom-76-1studyroom2": 66,
    "sun3d-mit_lab_hj-lab_hj_tea_nov_2_2012_scan1_erika": 38,
}
SCENE_ABBR = {
    "7-scenes-redkitchen": "Kitchen",
    "sun3d-home_at-home_at_scan1_2013_jan_1": "Home_1",
    "sun3d-home_md-home_md_scan9_2012_sep_30": "Home_2",
    "sun3d-hotel_uc-scan3": "Hotel_1",
    "sun3d-hotel_umd-maryland_hotel1": "Hotel_2",
    "sun3d-hotel_umd-maryland_hotel3": "Hotel_3",
    "sun3d-mit_76_studyroom-76-1studyroom2": "Study",
    "sun3d-mit_lab_hj-lab_hj_tea_nov_2_2012_scan1_erika": "MIT_Lab",
}


def setup_logger(path: str) -> logging.Logger:
    os.makedirs(osp.dirname(path), exist_ok=True)
    logger = logging.getLogger(f"r2.eval.{osp.abspath(path)}")
    logger.handlers.clear()
    logger.propagate = False
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S"
    )
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(stream)
    logger.addHandler(file_handler)
    return logger


def _read_blocks(path: str, block_size: int, matrix_rows: int, matrix_key: str):
    with open(path, "r", encoding="utf-8") as file:
        lines = [line.strip() for line in file]
    records = []
    for start in range(0, len(lines), block_size):
        frag0, frag1, num_fragments = map(int, lines[start].split()[:3])
        matrix = np.array(
            [lines[start + row].split() for row in range(1, matrix_rows + 1)],
            dtype=np.float32,
        )
        records.append(
            {
                "test_pair": [frag0, frag1],
                "num_fragments": num_fragments,
                matrix_key: matrix,
            }
        )
    return records


def load_scene_ground_truth(dataset_root: str, benchmark: str, scene: str) -> dict:
    root = osp.join(dataset_root, "metadata", "benchmarks", benchmark, scene)
    logs = _read_blocks(osp.join(root, "gt.log"), 5, 4, "transform")
    infos = _read_blocks(osp.join(root, "gt.info"), 7, 6, "covariance")
    pair_to_index = {
        tuple(log["test_pair"]): index
        for index, log in enumerate(logs)
        if log["test_pair"][1] > log["test_pair"][0] + 1
    }
    return {"logs": logs, "infos": infos, "pair_to_index": pair_to_index}


def mat2quat(rotation: np.ndarray) -> np.ndarray:
    matrix = rotation.astype(np.float64)
    trace = np.trace(matrix)
    if trace > 0:
        scale = np.sqrt(trace + 1.0) * 2.0
        quat = np.array(
            [
                0.25 * scale,
                (matrix[2, 1] - matrix[1, 2]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
            ]
        )
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        scale = np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
        quat = np.array(
            [
                (matrix[2, 1] - matrix[1, 2]) / scale,
                0.25 * scale,
                (matrix[0, 1] + matrix[1, 0]) / scale,
                (matrix[0, 2] + matrix[2, 0]) / scale,
            ]
        )
    elif matrix[1, 1] > matrix[2, 2]:
        scale = np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
        quat = np.array(
            [
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[0, 1] + matrix[1, 0]) / scale,
                0.25 * scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
            ]
        )
    else:
        scale = np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
        quat = np.array(
            [
                (matrix[1, 0] - matrix[0, 1]) / scale,
                (matrix[0, 2] + matrix[2, 0]) / scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
                0.25 * scale,
            ]
        )
    quat = (quat / (np.linalg.norm(quat) + 1e-12)).astype(np.float32)
    return -quat if quat[0] < 0 else quat


def compute_transform_error(
    ground_truth: np.ndarray, covariance: np.ndarray, estimate: np.ndarray
) -> float:
    relative = np.linalg.inv(ground_truth) @ estimate
    error = np.concatenate([relative[:3, 3], mat2quat(relative[:3, :3])[1:]])
    return float((error[None] @ covariance @ error[:, None]).item() / covariance[0, 0])


def compute_registration_error(ground_truth: np.ndarray, estimate: np.ndarray):
    cosine = 0.5 * (np.trace(estimate[:3, :3].T @ ground_truth[:3, :3]) - 1.0)
    rre = float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
    rte = float(np.linalg.norm(ground_truth[:3, 3] - estimate[:3, 3]))
    return (rre, rte)


def offset2batch(offset: torch.Tensor) -> torch.Tensor:
    counts = torch.diff(offset, prepend=offset.new_zeros(1))
    return torch.arange(len(counts), device=offset.device).repeat_interleave(counts)


def batch2offset(batch: torch.Tensor, num_batches: int) -> torch.Tensor:
    return torch.cumsum(batch.bincount(minlength=num_batches), dim=0).long()


@torch.inference_mode()
def voxel_sample(points: torch.Tensor, offset: torch.Tensor, voxel_size: float):
    points_shifted = points - points.min(0).values
    batch = offset2batch(offset)
    extent = points_shifted.max(0).values - points_shifted.min(0).values
    clusters = grid_cluster(
        points_shifted + batch[:, None] * extent[None],
        torch.full((3,), voxel_size, device=points.device, dtype=points.dtype),
    )
    sorted_clusters, order = torch.sort(clusters)
    _, counts = torch.unique(sorted_clusters, sorted=True, return_counts=True)
    pointers = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
    residual = torch.remainder(points_shifted, voxel_size).square().sum(1)
    _, selected = segment_min_csr(residual[order], pointers)
    selected = order[selected]
    selected_batch = batch.index_select(0, selected)
    return (selected.contiguous(), batch2offset(selected_batch, len(offset)))


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def load_model(ckpt_path: str, expected_config: dict, device: torch.device):
    state, config, _ = read_model_weights(ckpt_path)
    if config is None:
        config = expected_config
    else:
        assert_model_configs_equal(expected_config["model"], config["model"])
    model = R2(**config["model"]).to(device)
    model.load_state_dict(state, strict=True)
    return (model.eval(), config)


class IndexedDataset(Dataset):
    def __init__(self, dataset: Dataset, indices: list[int]):
        self.dataset = dataset
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.dataset[self.indices[index]]


def select_official_pairs(dataset, scene_ground_truth: dict[str, dict]) -> list[int]:
    wanted = {
        (scene, *pair)
        for scene, ground_truth in scene_ground_truth.items()
        for pair in ground_truth["pair_to_index"]
    }
    indices = [
        index
        for index, record in enumerate(dataset.metadata_list)
        if (str(record["scene_name"]), int(record["frag_id0"]), int(record["frag_id1"]))
        in wanted
    ]
    if len(indices) != len(wanted):
        raise RuntimeError(
            f"Dataset contains {len(indices)}/{len(wanted)} official pairs."
        )
    return indices


def mean_alignment_distance(source, ground_truth, estimate):
    """Mean displacement in meters, equivalent to GeoTransformer validation's RMSE label."""
    if not np.isfinite(estimate).all():
        return float("inf")
    expected = source @ ground_truth[:3, :3].T + ground_truth[:3, 3]
    predicted = source @ estimate[:3, :3].T + estimate[:3, 3]
    return float(np.linalg.norm(predicted - expected, axis=1).mean())


def make_eval_collate():
    def collate(samples):
        points = []
        targets = []
        view_ids = []
        sample_ids = []
        center_flags = []
        view_lengths = []
        sample_lengths = []
        for sample_index, sample in enumerate(samples):
            source, target = (sample["P_src"], sample["P_tgt"])
            source_target = sample["X_src_mid_gt"]
            target_target = sample["X_tgt_mid_gt"]
            ref_is_tgt = int(sample["ref_is_tgt"])
            source_count, target_count = (len(source), len(target))
            points.extend([source, target])
            targets.extend([source_target, target_target])
            view_lengths.extend([source_count, target_count])
            sample_lengths.append(source_count + target_count)
            view_ids.extend(
                [
                    torch.zeros(source_count, dtype=torch.long),
                    torch.ones(target_count, dtype=torch.long),
                ]
            )
            sample_ids.extend(
                [
                    torch.full((source_count,), sample_index, dtype=torch.long),
                    torch.full((target_count,), sample_index, dtype=torch.long),
                ]
            )
            center_flags.extend(
                [
                    torch.full((source_count,), 1 - ref_is_tgt, dtype=torch.long),
                    torch.full((target_count,), ref_is_tgt, dtype=torch.long),
                ]
            )
        return {
            "P_all": torch.cat(points),
            "X_all_mid_gt": torch.cat(targets),
            "offset_view": torch.tensor(view_lengths).cumsum(0),
            "offset_sample": torch.tensor(sample_lengths).cumsum(0),
            "view_id": torch.cat(view_ids),
            "sample_id": torch.cat(sample_ids),
            "center_flag": torch.cat(center_flags),
            "center": torch.stack([sample["center"].view(3) for sample in samples]),
            "scale": torch.stack([sample["scale"] for sample in samples]),
            "R_gt": torch.stack([sample["R_gt"] for sample in samples]),
            "t_gt": torch.stack([sample["t_gt"] for sample in samples]),
            "source_world": [
                sample["P_src"] * sample["scale"] + sample["center"].view(1, 3)
                for sample in samples
            ],
            "scene_name": [str(sample["scene_name"]) for sample in samples],
            "frag_id0": [int(sample["frag_id0"]) for sample in samples],
            "frag_id1": [int(sample["frag_id1"]) for sample in samples],
        }

    return collate


@torch.inference_mode()
def mutual_nearest_neighbors(source, target, source_offset, target_offset):
    target_index, _ = knn_query(
        1,
        target.contiguous(),
        target_offset.contiguous(),
        source.contiguous(),
        source_offset.contiguous(),
    )
    source_index, _ = knn_query(
        1,
        source.contiguous(),
        source_offset.contiguous(),
        target.contiguous(),
        target_offset.contiguous(),
    )
    target_index = target_index[:, 0].long()
    source_index = source_index[:, 0].long()
    arange = torch.arange(len(source), device=source.device)
    keep = source_index.index_select(0, target_index) == arange
    return (arange[keep], target_index[keep])


@torch.inference_mode()
def estimate_transform(source, target, batch, batch_size: int):
    counts = torch.bincount(batch, minlength=batch_size)
    denominator = counts.clamp_min(1).to(source.dtype)[:, None]
    source_sum = source.new_zeros((batch_size, 3))
    target_sum = target.new_zeros((batch_size, 3))
    source_sum.scatter_add_(0, batch[:, None].expand(-1, 3), source)
    target_sum.scatter_add_(0, batch[:, None].expand(-1, 3), target)
    source_mean = source_sum / denominator
    target_mean = target_sum / denominator
    source_centered = source - source_mean.index_select(0, batch)
    target_centered = target - target_mean.index_select(0, batch)
    outer = torch.bmm(target_centered[:, :, None], source_centered[:, None, :])
    covariance = source.new_zeros((batch_size, 9))
    covariance.scatter_add_(0, batch[:, None].expand(-1, 9), outer.reshape(-1, 9))
    u, _, vh = torch.linalg.svd(covariance.view(batch_size, 3, 3))
    rotation = u @ vh
    negative = torch.det(rotation) < 0
    u[negative, :, 2] *= -1
    rotation = u @ vh
    translation = target_mean - torch.bmm(rotation, source_mean[:, :, None]).squeeze(2)
    valid = counts >= 3
    rotation[~valid] = torch.eye(3, device=source.device, dtype=source.dtype)
    translation[~valid] = 0
    transform = torch.eye(4, device=source.device, dtype=source.dtype).repeat(
        batch_size, 1, 1
    )
    transform[:, :3, :3] = rotation
    transform[:, :3, 3] = translation
    return (transform, counts)


@torch.inference_mode()
def register(
    source_xyz, target_xyz, source_pred, target_pred, source_offset, target_offset
):
    source_index, target_index = mutual_nearest_neighbors(
        source_pred, target_pred, source_offset, target_offset
    )
    correspondence_batch = offset2batch(source_offset).index_select(0, source_index)
    return estimate_transform(
        source_xyz.index_select(0, source_index),
        target_xyz.index_select(0, target_index),
        correspondence_batch,
        len(source_offset),
    )


def configure_runtime(config: dict) -> None:
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    deterministic = bool(config["deterministic"])
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.allow_tf32 = bool(config["allow_tf32"])
    torch.backends.cuda.matmul.allow_tf32 = bool(config["allow_tf32"])


def shard_evaluation_indices(indices, batch_size, rank, world_size):
    """Assign whole batches without padding, duplicates, or changing batch peers."""
    if batch_size < 1 or world_size < 1 or not 0 <= rank < world_size:
        raise ValueError("Invalid evaluation sharding arguments")
    return [
        index
        for start in range(0, len(indices), batch_size)
        if (start // batch_size) % world_size == rank
        for index in indices[start : start + batch_size]
    ]


def merge_evaluation_states(states):
    """Merge raw counts/sums before applying the original scene-level scoring."""
    merged = {}
    for key in ("scene_success", "scene_evaluated", "loss_sums"):
        merged[key] = dict(states[0][key])
        for state in states[1:]:
            for name, value in state[key].items():
                merged[key][name] = merged[key].get(name, 0) + value
    for key in ("scene_rre", "scene_rte", "scene_correspondences"):
        merged[key] = defaultdict(list)
        for state in states:
            for name, values in state[key].items():
                merged[key][name].extend(values)
    for key in ("input_points", "output_points"):
        merged[key] = [value for state in states for value in state[key]]
    for key in ("loss_weight", "validation_success"):
        merged[key] = sum(state[key] for state in states)
    return merged


@torch.no_grad()
def evaluate(
    model,
    config: dict,
    benchmark_config: dict,
    save_dir: str,
    device: torch.device,
    model_source: str,
    logger: logging.Logger | None = None,
    epoch: int | None = None,
    distributed: bool = False,
):
    if distributed and not (dist.is_available() and dist.is_initialized()):
        raise RuntimeError("Distributed evaluation requires an initialized process group")
    rank = dist.get_rank() if distributed else 0
    world_size = dist.get_world_size() if distributed else 1
    data_config = config["data"]
    is_validation = benchmark_config.get("protocol") == "validation"
    test_config = config["train"]["evaluation"] if is_validation else config["test"]
    benchmark = benchmark_config["benchmark"].lower()
    subset = benchmark_config["subset"]
    benchmark_folder = "3DMatch" if benchmark == "3dmatch" else "3DLoMatch"
    suffix = f"_rank{rank}" if rank else ""
    log_path = osp.join(save_dir, f"eval_{benchmark}_{subset}{suffix}.txt")
    logger = logger or setup_logger(log_path)
    os.makedirs(save_dir, exist_ok=True)
    scene_ground_truth = (
        {}
        if is_validation
        else {
            scene: load_scene_ground_truth(
                data_config["dataset_root"], benchmark_folder, scene
            )
            for scene in SCENE_FRAGMENTS
        }
    )
    dataset = ThreeDMatchArchetypePairDataset(
        dataset_root=data_config["dataset_root"],
        subset=subset,
        **data_config["val_dataset" if is_validation else "test_dataset"],
    )
    all_indices = (
        list(range(len(dataset)))
        if is_validation
        else select_official_pairs(dataset, scene_ground_truth)
    )
    if not all_indices:
        raise ValueError(f"Empty evaluation split: {subset}")
    max_pairs = None if is_validation else test_config["max_pairs"]
    indices = all_indices if max_pairs is None else all_indices[:max_pairs]
    official_complete = len(indices) == len(all_indices)
    local_indices = shard_evaluation_indices(
        indices, test_config["batch_size"], rank, world_size
    )
    loader = DataLoader(
        IndexedDataset(dataset, local_indices),
        batch_size=test_config["batch_size"],
        shuffle=False,
        num_workers=test_config["num_workers"],
        pin_memory=True,
        collate_fn=make_eval_collate(),
    )
    scene_success = {scene: 0 for scene in SCENE_FRAGMENTS}
    scene_evaluated = {scene: 0 for scene in SCENE_FRAGMENTS}
    scene_rre = defaultdict(list)
    scene_rte = defaultdict(list)
    scene_correspondences = defaultdict(list)
    threshold_squared = test_config.get("rmse_threshold", 0.2) ** 2
    voxel_size = data_config["pre_downsample_voxel_size"]
    input_points = []
    output_points = []
    loss_sums = {name: 0.0 for name in ("total", "mse", "u_angle")}
    loss_weight = 0
    validation_success = 0
    logger.info(
        f"benchmark={benchmark} subset={subset} model={model_source} "
        f"attention_sampling={model.attention_sampling} "
        f"attention_voxel_size={model.attention_voxel_size:.4f} "
        f"fps_n={('all' if model.fps_n is None else model.fps_n)}"
    )
    logger.info(
        f"evaluation rank={rank}/{world_size} local_pairs={len(local_indices)} "
        f"total_pairs={len(indices)}"
    )
    progress = tqdm(loader, desc=f"Eval {benchmark}", leave=True, disable=rank != 0)
    for batch in progress:
        points = batch["P_all"].to(device, non_blocking=True).float()
        offset_view = batch["offset_view"].to(device, non_blocking=True).long()
        view_id = batch["view_id"].to(device, non_blocking=True).long()
        sample_id = batch["sample_id"].to(device, non_blocking=True).long()
        center_flag = batch["center_flag"].to(device, non_blocking=True).long()
        center = batch["center"].to(device, non_blocking=True).float()
        scale = batch["scale"].to(device, non_blocking=True).float()
        if model.voxel_coordinate_space == "metric":
            metric_points = (
                points * scale.index_select(0, sample_id)[:, None]
            ).contiguous()
            selected, offset_view = metric_voxel_sample(
                metric_points, offset_view, voxel_size
            )
        else:
            selected, offset_view = voxel_sample(points, offset_view, voxel_size)
        points = points.index_select(0, selected)
        view_id = view_id.index_select(0, selected)
        sample_id = sample_id.index_select(0, selected)
        center_flag = center_flag.index_select(0, selected)
        view_counts = torch.diff(offset_view, prepend=offset_view.new_zeros(1))
        input_points.extend(view_counts.cpu().tolist())
        offset_sample = (view_counts[0::2] + view_counts[1::2]).cumsum(0)
        with autocast(device_type="cuda", enabled=True, dtype=torch.float16):
            output = model(
                points, offset_view, offset_sample, center_flag, sample_id, scale
            )
        sampled_index = output["idx_ds"]
        points = output["P_ds"]
        prediction = output["pred_all"].float()
        offset_view = output["offset_view_ds"]
        offset_sample = output["offset_sample_ds"]
        view_id = view_id.index_select(0, sampled_index)
        sample_id = sample_id.index_select(0, sampled_index)
        output_counts = torch.diff(offset_view, prepend=offset_view.new_zeros(1))
        output_points.extend(output_counts.cpu().tolist())
        world_points = points * scale.index_select(0, sample_id)[
            :, None
        ] + center.index_select(0, sample_id)
        source_mask = view_id == 0
        target_mask = ~source_mask
        source_offset = output_counts[0::2].cumsum(0)
        target_offset = output_counts[1::2].cumsum(0)
        transform, correspondence_count = register(
            world_points[source_mask],
            world_points[target_mask],
            prediction[source_mask],
            prediction[target_mask],
            source_offset,
            target_offset,
        )
        transforms = transform.cpu().numpy().astype(np.float32)
        target = (
            batch["X_all_mid_gt"]
            .to(device, non_blocking=True)
            .float()
            .index_select(0, selected)
            .index_select(0, sampled_index)
        )
        losses = coordinate_regression_losses(
            prediction=prediction,
            target=target,
            offset_sample=offset_sample,
            view_id=view_id,
            config=config["loss"],
        )
        batch_weight = len(batch["scene_name"])
        for name, value in losses.items():
            loss_sums[name] += float(value.item()) * batch_weight
        loss_weight += batch_weight
        if is_validation:
            for index, source in enumerate(batch["source_world"]):
                rotation = batch["R_gt"][index].numpy()
                sample_center = batch["center"][index].numpy()
                ground_truth = np.eye(4, dtype=np.float64)
                ground_truth[:3, :3] = rotation
                ground_truth[:3, 3] = (
                    batch["t_gt"][index].numpy() * float(batch["scale"][index])
                    + sample_center
                    - sample_center @ rotation.T
                )
                distance = mean_alignment_distance(
                    source.numpy(), ground_truth, transforms[index]
                )
                validation_success += int(
                    distance < test_config.get("acceptance_distance", 0.2)
                )
            progress.set_postfix(rr=validation_success / loss_weight)
            continue
        batch_success = 0
        for index, scene in enumerate(batch["scene_name"]):
            pair = (batch["frag_id0"][index], batch["frag_id1"][index])
            gt_index = scene_ground_truth[scene]["pair_to_index"][pair]
            ground_truth = scene_ground_truth[scene]["logs"][gt_index]["transform"]
            covariance = scene_ground_truth[scene]["infos"][gt_index]["covariance"]
            success = (
                compute_transform_error(ground_truth, covariance, transforms[index])
                < threshold_squared
            )
            scene_success[scene] += int(success)
            scene_evaluated[scene] += 1
            scene_correspondences[scene].append(int(correspondence_count[index]))
            batch_success += int(success)
            if success:
                rre, rte = compute_registration_error(ground_truth, transforms[index])
                scene_rre[scene].append(rre)
                scene_rte[scene].append(rte)
        progress.set_postfix(
            success=f"{batch_success}/{len(batch['scene_name'])}",
            loss=f"{float(losses['total'].item()):.4f}",
        )
    if distributed:
        local_state = dict(
            scene_success=scene_success,
            scene_evaluated=scene_evaluated,
            scene_rre=dict(scene_rre),
            scene_rte=dict(scene_rte),
            scene_correspondences=dict(scene_correspondences),
            input_points=input_points,
            output_points=output_points,
            loss_sums=loss_sums,
            loss_weight=loss_weight,
            validation_success=validation_success,
        )
        gathered = [None] * world_size
        dist.all_gather_object(gathered, local_state)
        merged = merge_evaluation_states(gathered)
        scene_success, scene_evaluated = (
            merged["scene_success"],
            merged["scene_evaluated"],
        )
        scene_rre, scene_rte = merged["scene_rre"], merged["scene_rte"]
        scene_correspondences = merged["scene_correspondences"]
        input_points, output_points = merged["input_points"], merged["output_points"]
        loss_sums, loss_weight = merged["loss_sums"], merged["loss_weight"]
        validation_success = merged["validation_success"]
    if loss_weight != len(indices):
        raise RuntimeError(
            f"Evaluation pair count mismatch: {loss_weight} != {len(indices)}"
        )
    if is_validation:
        metrics = {
            "loss_" + name: value / loss_weight for name, value in loss_sums.items()
        }
        metrics.update(
            rr=validation_success / loss_weight, total_success=validation_success
        )
        metrics.update(
            subset=subset,
            benchmark="val",
            evaluated_pairs=loss_weight,
            protocol="validation",
        )
        logger.info(
            "Validation subset=%s pairs=%d RR=%.2f%%",
            subset, loss_weight, 100 * metrics["rr"],
        )
        return metrics
    scene_rows = []
    for scene in SCENE_FRAGMENTS:
        gt_pairs = len(scene_ground_truth[scene]["pair_to_index"])
        success = scene_success[scene]
        scene_rows.append(
            {
                "scene": scene,
                "scene_abbr": SCENE_ABBR[scene],
                "gt_pairs": gt_pairs,
                "eval_gt_pairs": scene_evaluated[scene],
                "success": success,
                "rr": success / gt_pairs,
                "mean_rre_succ": (
                    float(np.mean(scene_rre[scene])) if scene_rre[scene] else np.nan
                ),
                "mean_rte_succ": (
                    float(np.mean(scene_rte[scene])) if scene_rte[scene] else np.nan
                ),
                "avg_ncorr": (
                    float(np.mean(scene_correspondences[scene]))
                    if scene_correspondences[scene]
                    else np.nan
                ),
            }
        )
    rr = float(np.mean([row["rr"] for row in scene_rows]))
    mean_rre = float(
        np.mean([np.mean(values) for values in scene_rre.values() if values])
    )
    mean_rte = float(
        np.mean([np.mean(values) for values in scene_rte.values() if values])
    )
    total_gt_pairs = sum(row["gt_pairs"] for row in scene_rows)
    total_success = sum(row["success"] for row in scene_rows)
    mean_losses = {
        name: value / max(1, loss_weight) for name, value in loss_sums.items()
    }
    logger.info(
        f"RR(scene-unweighted)={rr:.4f} | RRE={mean_rre:.3f} deg | RTE={mean_rte:.4f} m | "
        f"success={total_success}/{total_gt_pairs} | official_complete={official_complete}"
    )
    logger.info(
        f"points/view external={min(input_points)}/{np.mean(input_points):.1f}/{max(input_points)} "
        f"network={min(output_points)}/{np.mean(output_points):.1f}/{max(output_points)}"
    )
    logger.info(
        f"loss total={mean_losses['total']:.8f} | mse={mean_losses['mse']:.8f} | "
        f"u_angle={mean_losses['u_angle']:.8f}"
    )
    for row in scene_rows:
        logger.info(
            f"{row['scene_abbr']:<10} RR={row['rr']:.4f} success={row['success']}/{row['gt_pairs']}"
        )
    return {
        "ckpt_path": model_source,
        "epoch": epoch,
        "subset": subset,
        "benchmark": benchmark,
        "official_complete": official_complete,
        "evaluated_pairs": len(indices),
        "requested_max_pairs": max_pairs,
        "rr_scene_unweighted": rr,
        "total_success": total_success,
        "total_gt_pairs": total_gt_pairs,
        "mean_rre_succ_scene_unweighted": mean_rre,
        "mean_rte_succ_scene_unweighted": mean_rte,
        "loss_total": mean_losses["total"],
        "loss_mse": mean_losses["mse"],
        "loss_u_angle": mean_losses["u_angle"],
        "log_path": log_path,
        "per_scene_rows": scene_rows,
    }


@torch.no_grad()
def evaluate_model(
    model,
    config,
    benchmark_cfg,
    save_dir,
    device,
    logger=None,
    epoch=None,
    distributed=False,
):
    model = unwrap_model(model)
    was_training = model.training
    model.eval()
    numpy_state = np.random.get_state()
    python_state = random.getstate()
    rng_context = torch.random.fork_rng(devices=[torch.device(device)])
    try:
        with rng_context:
            seed = int(config["runtime"]["seed"])
            np.random.seed(seed)
            random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
            return evaluate(
                model,
                config,
                benchmark_cfg,
                save_dir,
                torch.device(device),
                f"in_memory_epoch_{epoch}" if epoch is not None else "in_memory",
                logger,
                epoch,
                distributed=distributed,
            )
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)
        model.train(was_training)


def checkpoint_path(config):
    path = osp.abspath(osp.expanduser(config["checkpoint"]["path"]))
    if not osp.isfile(path):
        raise FileNotFoundError(path)
    return path


def checkpoint_id(path: str) -> str:
    digest = checkpoint_sha256(path)[:12]
    return f"{osp.splitext(osp.basename(path))[0]}-{digest}"


def write_csv(path: str, rows: list[dict], fields: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field) for field in fields} for row in rows)


def run_eval(config: dict, args=None) -> None:
    if args is not None:
        if getattr(args, "data_root", None):
            config["data"]["dataset_root"] = args.data_root
        if getattr(args, "checkpoint", None):
            config["test"]["checkpoint"]["path"] = args.checkpoint
        if getattr(args, "save_dir", None):
            config["test"]["save_dir"] = args.save_dir
        if getattr(args, "fps_n", None) is not None:
            config["test"]["fps_n_override"] = args.fps_n
    test_config = config["test"]
    save_dir = test_config["save_dir"]
    os.makedirs(save_dir, exist_ok=True)
    path = checkpoint_path(test_config)
    device = torch.device("cuda")
    summary_rows, scene_rows = ([], [])
    model, _ = load_model(path, config, device)
    fps_override = test_config.get("fps_n_override")
    model.fps_n = (
        None
        if fps_override == "all"
        else int(fps_override) if fps_override is not None else model.fps_n
    )
    output_id = checkpoint_id(path)
    for benchmark_config in test_config["benchmarks"]:
        configure_runtime(config["runtime"])
        metrics = evaluate_model(
            model, config, benchmark_config, osp.join(save_dir, output_id), device
        )
        metrics["ckpt_path"] = osp.basename(path)
        metrics["log_path"] = osp.relpath(metrics["log_path"], save_dir)
        summary_rows.append({**metrics, "ckpt_output_id": output_id})
        scene_rows.extend(
            {
                **row,
                "ckpt_path": osp.basename(path),
                "ckpt_output_id": output_id,
                "benchmark": metrics["benchmark"],
                "subset": metrics["subset"],
            }
            for row in metrics["per_scene_rows"]
        )
    summary_fields = [
        "ckpt_path",
        "ckpt_output_id",
        "benchmark",
        "subset",
        "official_complete",
        "evaluated_pairs",
        "requested_max_pairs",
        "rr_scene_unweighted",
        "total_success",
        "total_gt_pairs",
        "mean_rre_succ_scene_unweighted",
        "mean_rte_succ_scene_unweighted",
        "loss_total",
        "loss_mse",
        "loss_u_angle",
        "log_path",
    ]
    scene_fields = [
        "ckpt_path",
        "ckpt_output_id",
        "benchmark",
        "subset",
        "scene",
        "scene_abbr",
        "gt_pairs",
        "eval_gt_pairs",
        "success",
        "rr",
        "mean_rre_succ",
        "mean_rte_succ",
        "avg_ncorr",
    ]
    write_csv(osp.join(save_dir, "eval_summary.csv"), summary_rows, summary_fields)
    write_csv(osp.join(save_dir, "eval_per_scene.csv"), scene_rows, scene_fields)
    print(f"Evaluation results saved to {save_dir}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate R2 on 3DMatch / 3DLoMatch.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--save-dir", default=None)
    parser.add_argument("--fps-n", type=int, default=None)
    args = parser.parse_args()
    config = load_config(osp.abspath(args.config), model_cls=R2)
    run_eval(config, args)


if __name__ == "__main__":
    main()
