"""DDP / single-GPU training engine for R2 on 3DMatch."""

from __future__ import annotations

import argparse
import csv
import logging
import math
import os
import random
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch_cluster import grid_cluster
from torch_scatter import segment_min_csr
from tqdm.auto import tqdm

from r2.checkpoints import read_model_weights, save_checkpoints
from r2.config import (
    CONFIG_VERSION,
    ConfigError,
    apply_train_overrides,
    assert_model_configs_equal,
    save_config_snapshot,
    validate_checkpoint_config,
)
from r2.datasets.threedmatch import ThreeDMatchArchetypePairDataset
from r2.engines.eval_3dmatch import evaluate_model
from r2.losses import (
    build_stage_supervision_targets,
    coordinate_regression_losses,
    deep_supervision_stage_coordinate_losses,
    packed_coordinate_knn,
)
from r2.models import R2
from r2.ops import metric_voxel_sample


def append_metrics_csv(csv_path: str, row: dict):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    file_exists = os.path.isfile(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def _is_dist_avail_and_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if _is_dist_avail_and_initialized() else 0


def get_world_size() -> int:
    return dist.get_world_size() if _is_dist_avail_and_initialized() else 1


def is_main_process() -> bool:
    return get_rank() == 0


def init_distributed_from_env(args):
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        args.rank = int(os.environ["RANK"])
        args.world_size = int(os.environ["WORLD_SIZE"])
        args.local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank))
        args.distributed = True
    else:
        args.rank = 0
        args.world_size = 1
        args.local_rank = 0
        args.distributed = False
    if args.distributed:
        torch.cuda.set_device(args.local_rank)
        dist.init_process_group(
            backend=args.dist_backend,
            init_method="env://",
            timeout=timedelta(minutes=float(args.dist_timeout_minutes)),
        )
        dist.barrier()


def cleanup_distributed():
    if _is_dist_avail_and_initialized():
        dist.barrier()
        dist.destroy_process_group()


def ddp_all_reduce_mean(x: float, device: torch.device) -> float:
    if not _is_dist_avail_and_initialized():
        return x
    t = torch.tensor([x], device=device, dtype=torch.float32)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    t /= get_world_size()
    return float(t.item())


def broadcast_string_from_rank0(s: str) -> str:
    if not _is_dist_avail_and_initialized():
        return s
    obj_list = [s] if is_main_process() else [""]
    dist.broadcast_object_list(obj_list, src=0)
    return obj_list[0]


def seed_everything(seed: int, deterministic: bool = False):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass


def make_worker_init_fn(base_seed: int):
    base_seed = int(base_seed)

    def _init_fn(worker_id: int):
        s = base_seed + int(worker_id)
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)

    return _init_fn


class WarmupCosineLR:
    """Step-based linear warmup + cosine annealing scheduler."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        base_lr: float,
        total_steps: int,
        warmup_steps: int = 0,
        min_lr: float = 0.0,
    ):
        assert total_steps >= 1, "total_steps must be >= 1"
        self.optimizer = optimizer
        self.base_lr = float(base_lr)
        self.total_steps = int(total_steps)
        self.warmup_steps = int(max(0, warmup_steps))
        self.min_lr = float(min_lr)
        self.global_step = 0
        self._set_lr(self._lr_at_step(0))

    def _lr_at_step(self, step: int) -> float:
        step = int(step)
        if self.warmup_steps > 0 and step < self.warmup_steps:
            return self.base_lr * float(step + 1) / float(self.warmup_steps)
        if self.total_steps <= self.warmup_steps:
            return self.base_lr
        t = step - self.warmup_steps
        T = self.total_steps - self.warmup_steps
        t = min(max(t, 0), T)
        cos = 0.5 * (1.0 + math.cos(math.pi * float(t) / float(T)))
        return self.min_lr + (self.base_lr - self.min_lr) * cos

    def _set_lr(self, lr: float):
        for pg in self.optimizer.param_groups:
            pg["lr"] = float(lr)

    def get_last_lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    def step(self):
        lr = self._lr_at_step(self.global_step)
        self._set_lr(lr)
        self.global_step += 1

    def state_dict(self) -> dict:
        return {
            "global_step": int(self.global_step),
            "base_lr": float(self.base_lr),
            "total_steps": int(self.total_steps),
            "warmup_steps": int(self.warmup_steps),
            "min_lr": float(self.min_lr),
        }

    def load_state_dict(self, state: dict):
        if int(state.get("total_steps", self.total_steps)) != self.total_steps:
            raise ConfigError(
                "The number of training steps changed. Resume with the original "
                "schedule and GPU count or use --weight to start a new run."
            )
        self.base_lr = float(state.get("base_lr", self.base_lr))
        self.warmup_steps = int(state.get("warmup_steps", self.warmup_steps))
        self.min_lr = float(state.get("min_lr", self.min_lr))
        self.global_step = int(state.get("global_step", 0))
        lr = self._lr_at_step(self.global_step)
        self._set_lr(lr)


def get_model_to_save(model):
    return model.module if hasattr(model, "module") else model


def optimizer_state_to_device(optimizer: torch.optim.Optimizer, device: torch.device):
    for state in optimizer.state.values():
        for k, v in state.items():
            if torch.is_tensor(v):
                state[k] = v.to(device=device, non_blocking=True)


def _find_latest_checkpoint(experiment_root: str) -> Optional[str]:
    root = os.path.abspath(os.path.expanduser(experiment_root))
    if not os.path.isdir(root):
        return None
    candidates = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            name
            for name in dirnames
            if name not in {"__pycache__", ".ipynb_checkpoints"}
        ]
        if "latest.pth" not in filenames:
            continue
        path = os.path.join(dirpath, "latest.pth")
        try:
            modified_ns = os.stat(path).st_mtime_ns
        except OSError:
            continue
        candidates.append((modified_ns, os.path.normcase(os.path.realpath(path)), path))
    if not candidates:
        return None
    return os.path.abspath(max(candidates)[2])


def _resolve_resume_path(resume: Optional[str], experiment_root: str) -> Optional[str]:
    if resume is None:
        return None
    if resume.strip().lower() == "auto":
        return _find_latest_checkpoint(experiment_root)
    path = os.path.abspath(os.path.expanduser(resume))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Explicit resume checkpoint not found: {path}")
    return path


def resolve_resume_path_distributed(
    resume: Optional[str], experiment_root: str
) -> Optional[str]:
    if not _is_dist_avail_and_initialized():
        return _resolve_resume_path(resume, experiment_root)
    payload = None
    if is_main_process():
        try:
            payload = {
                "path": _resolve_resume_path(resume, experiment_root),
                "error": None,
            }
        except Exception as exc:
            payload = {"path": None, "error": f"{type(exc).__name__}: {exc}"}
    objects = [payload]
    dist.broadcast_object_list(objects, src=0)
    payload = objects[0]
    if payload["error"] is not None:
        raise RuntimeError(f"Unable to resolve train.resume: {payload['error']}")
    return payload["path"]


def _resume_protocol_config(config: dict) -> dict:
    return {
        "model": config["model"],
        "data": config["data"],
        "train": {
            key: value
            for key, value in config["train"].items()
            if key not in {"resume", "init_checkpoint", "evaluation"}
        },
        "evaluation": dict(config["train"]["evaluation"]),
        "loss": config["loss"],
        "test": {
            key: value
            for key, value in config["test"].items()
            if key not in {"checkpoint", "save_dir"}
        },
        "runtime": {
            key: config["runtime"][key]
            for key in ("seed", "deterministic", "allow_tf32")
        },
    }


def _config_differences(expected, actual, prefix: str = "CONFIG"):
    differences = []
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in sorted(set(expected) | set(actual)):
            path = f"{prefix}.{key}"
            if key not in expected:
                differences.append(
                    f"{path}: current=<missing>, checkpoint={actual[key]!r}"
                )
            elif key not in actual:
                differences.append(
                    f"{path}: current={expected[key]!r}, checkpoint=<missing>"
                )
            else:
                differences.extend(
                    _config_differences(expected[key], actual[key], path)
                )
    elif expected != actual:
        differences.append(f"{prefix}: current={expected!r}, checkpoint={actual!r}")
    return differences


def assert_resume_configs_compatible(expected_config, checkpoint_config):
    differences = _config_differences(
        _resume_protocol_config(expected_config),
        _resume_protocol_config(checkpoint_config),
    )
    if differences:
        raise ConfigError("Resume protocol mismatch:\n" + "\n".join(differences))


def load_checkpoint(
    model,
    optimizer,
    scaler,
    scheduler,
    path: str,
    device: torch.device,
    expected_config: dict,
    strict: bool = True,
):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "optimizer_state" not in ckpt or "epoch" not in ckpt:
        raise ConfigError("Use --resume with a full training checkpoint or --weight with model weights.")
    checkpoint_config = validate_checkpoint_config(ckpt, model_cls=R2)
    completed_epoch = int(ckpt.get("epoch", 0))
    assert_resume_configs_compatible(expected_config, checkpoint_config)
    m = get_model_to_save(model)
    m.load_state_dict(ckpt["model_state"], strict=strict)
    if optimizer is not None and ckpt.get("optimizer_state") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state"])
        optimizer_state_to_device(optimizer, device)
    if scaler is not None and ckpt.get("scaler_state") is not None:
        scaler.load_state_dict(ckpt["scaler_state"])
    if scheduler is not None and ckpt.get("scheduler_state") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state"])
    best_val = float(ckpt.get("best_val", -1.0))
    best_epoch = int(ckpt.get("best_val_epoch", -1))
    return completed_epoch + 1, best_val, best_epoch


def load_initial_weights(
    model, path: str, expected_model_config: dict, strict: bool = True
) -> dict:
    ckpt_path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Initial model checkpoint not found: {ckpt_path}")
    model_state, checkpoint_config, epoch = read_model_weights(ckpt_path)
    expected_model = dict(expected_model_config)
    import_fields = (
        "fps_n",
        "voxel_size_in",
        "voxel_coordinate_space",
        "attention_sampling",
        "attention_voxel_size",
    )
    expected_import = {key: expected_model.pop(key) for key in import_fields}
    checkpoint_import = None
    if checkpoint_config is not None:
        checkpoint_model = dict(checkpoint_config["model"])
        checkpoint_import = {key: checkpoint_model.pop(key) for key in import_fields}
        assert_model_configs_equal(expected_model, checkpoint_model)
    get_model_to_save(model).load_state_dict(model_state, strict=strict)
    return {
        "path": ckpt_path,
        "epoch": epoch,
        "checkpoint_model_runtime": checkpoint_import,
        "current_model_runtime": expected_import,
    }


@torch.inference_mode()
def offset2batch(offset: torch.Tensor) -> torch.Tensor:
    offset = offset.to(torch.long)
    bincount = torch.diff(offset, prepend=offset.new_zeros((1,)))
    return torch.arange(
        bincount.numel(), device=offset.device, dtype=torch.long
    ).repeat_interleave(bincount)


@torch.inference_mode()
def batch2offset(
    batch: torch.Tensor, num_batches: Optional[int] = None
) -> torch.Tensor:
    if num_batches is None:
        bc = batch.bincount()
    else:
        bc = batch.bincount(minlength=int(num_batches))
    return torch.cumsum(bc, dim=0).long()


def linearization_sampling(
    coord: torch.Tensor, offset: torch.Tensor, grid_size: float = 0.01
) -> Tuple[torch.Tensor, torch.Tensor]:
    device = coord.device
    coord = coord - coord.min(0)[0]
    size = torch.tensor(
        [grid_size, grid_size, grid_size], device=device, dtype=coord.dtype
    )
    batch = offset2batch(offset)
    bbox_extent = coord.max(0)[0] - coord.min(0)[0]
    batch_shift = batch.unsqueeze(1) * bbox_extent.unsqueeze(0)
    center = coord + batch_shift
    coord_relative_cluster = torch.remainder(coord, size[0])
    coord_relative_cluster = torch.sum(coord_relative_cluster**2, dim=-1)
    cluster = grid_cluster(center, size)
    sorted_center, index = torch.sort(cluster)
    _, _, counts = torch.unique(
        sorted_center, sorted=True, return_inverse=True, return_counts=True
    )
    idx_ptr = torch.cat([counts.new_zeros(1), torch.cumsum(counts, dim=0)])
    _, idx = segment_min_csr(coord_relative_cluster[index], idx_ptr)
    idx = index[idx]
    batch_new = batch[idx]
    new_offset = batch2offset(batch_new, num_batches=int(offset.numel()))
    return (idx.contiguous(), new_offset.contiguous())


class _RankFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.rank = get_rank()
        return True


def setup_logger_ddp(log_dir: str, filename: str = "train.log") -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, filename)
    logger = logging.getLogger("R2Train")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        logger.handlers.clear()
    logger.filters.clear()
    logger.addFilter(_RankFilter())
    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [R%(rank)d] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    if is_main_process():
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        ch.setFormatter(formatter)
        fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
        fh.setLevel(logging.INFO)
        fh.setFormatter(formatter)
        logger.addHandler(ch)
        logger.addHandler(fh)
    else:
        logger.addHandler(logging.NullHandler())
    return logger


def backup_py_files(run_dir: str):
    """Save the package source alongside the run configuration."""
    package = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for directory, _, files in os.walk(package):
        relative = os.path.relpath(directory, package)
        for name in files:
            if name.endswith(".py"):
                target = os.path.join(run_dir, "code_backup", relative)
                os.makedirs(target, exist_ok=True)
                shutil.copy2(os.path.join(directory, name), target)


@torch.inference_mode()
def pre_downsample(
    P_all: torch.Tensor,
    X_all_gt: torch.Tensor,
    offset_view: torch.Tensor,
    view_id: torch.Tensor,
    sample_id: torch.Tensor,
    center_flag: torch.Tensor,
    scale: torch.Tensor,
    voxel_coordinate_space: str,
    voxel_size: float,
):
    if voxel_size is None or float(voxel_size) <= 0:
        return (P_all, X_all_gt, offset_view, view_id, sample_id, center_flag, None)
    V = int(offset_view.numel())
    if voxel_coordinate_space == "metric":
        metric_points = (P_all * scale.index_select(0, sample_id)[:, None]).contiguous()
        idx, _ = metric_voxel_sample(metric_points, offset_view, float(voxel_size))
    else:
        idx, _ = linearization_sampling(
            coord=P_all, offset=offset_view, grid_size=float(voxel_size)
        )
    idx = idx.to(P_all.device, non_blocking=True).long()
    b_view = offset2batch(offset_view).index_select(0, idx)
    perm = torch.argsort(b_view, stable=True)
    idx = idx[perm]
    b_view = b_view[perm]
    offset_view_ds = batch2offset(b_view, num_batches=V).to(offset_view.device)
    P_ds = P_all.index_select(0, idx)
    X_ds = X_all_gt.index_select(0, idx)
    view_id_ds = view_id.index_select(0, idx)
    sample_id_ds = sample_id.index_select(0, idx)
    center_flag_ds = center_flag.index_select(0, idx)
    return (P_ds, X_ds, offset_view_ds, view_id_ds, sample_id_ds, center_flag_ds, idx)


def make_concat_collate_fn():
    @torch.inference_mode()
    def concat_collate_fn(batch):
        P_src_list = [b["P_src"] for b in batch]
        P_tgt_list = [b["P_tgt"] for b in batch]
        X_src_list = [b["X_src_mid_gt"] for b in batch]
        X_tgt_list = [b["X_tgt_mid_gt"] for b in batch]
        B = len(batch)
        Ns_src = torch.tensor([p.shape[0] for p in P_src_list], dtype=torch.long)
        Ns_tgt = torch.tensor([p.shape[0] for p in P_tgt_list], dtype=torch.long)
        lens_view = torch.empty((2 * B,), dtype=torch.long)
        lens_view[0::2] = Ns_src
        lens_view[1::2] = Ns_tgt
        offset_view = torch.cumsum(lens_view, dim=0)
        lens_sample = Ns_src + Ns_tgt
        offset_sample = torch.cumsum(lens_sample, dim=0)
        ref_is_tgt = torch.tensor(
            [int(sample["ref_is_tgt"]) for sample in batch], dtype=torch.long
        )
        P_all_list, X_all_list = [], []
        view_id_list, sample_id_list, center_flag_list = [], [], []
        for i in range(B):
            Ps, Xs = P_src_list[i], X_src_list[i]
            n0 = int(Ps.shape[0])
            P_all_list.append(Ps)
            X_all_list.append(Xs)
            view_id_list.append(torch.zeros((n0,), dtype=torch.long))
            sample_id_list.append(torch.full((n0,), i, dtype=torch.long))
            center_flag_list.append(
                torch.full((n0,), int(ref_is_tgt[i].item() == 0), dtype=torch.long)
            )
            Pt, Xt = P_tgt_list[i], X_tgt_list[i]
            n1 = int(Pt.shape[0])
            P_all_list.append(Pt)
            X_all_list.append(Xt)
            view_id_list.append(torch.ones((n1,), dtype=torch.long))
            sample_id_list.append(torch.full((n1,), i, dtype=torch.long))
            center_flag_list.append(
                torch.full((n1,), int(ref_is_tgt[i].item() == 1), dtype=torch.long)
            )
        return {
            "P_all": torch.cat(P_all_list, dim=0),
            "X_all_mid_gt": torch.cat(X_all_list, dim=0),
            "offset_view": offset_view,
            "offset_sample": offset_sample,
            "view_id": torch.cat(view_id_list, dim=0),
            "sample_id": torch.cat(sample_id_list, dim=0),
            "center_flag": torch.cat(center_flag_list, dim=0),
            "scale": torch.stack([sample["scale"] for sample in batch]).float(),
            "swapped": torch.tensor(
                [bool(sample.get("swapped", False)) for sample in batch],
                dtype=torch.float32,
            ),
            "cropped": torch.tensor(
                [bool(sample.get("cropped", False)) for sample in batch],
                dtype=torch.float32,
            ),
            "slab_cropped": torch.tensor(
                [bool(sample.get("slab_cropped", False)) for sample in batch],
                dtype=torch.float32,
            ),
        }

    return concat_collate_fn


def train_one_epoch(
    model,
    loader,
    optimizer,
    device,
    epoch,
    logger,
    scaler: Optional[GradScaler] = None,
    use_amp: bool = False,
    voxel_size: float = 0.0,
    loss_cfg: Optional[dict] = None,
    grad_clip_norm: float = 0.0,
    scheduler: Optional[WarmupCosineLR] = None,
    gradient_accumulation_steps: int = 1,
):
    model.train()
    loss_cfg = loss_cfg or {}
    deep_supervision_config = loss_cfg.get("deep_supervision", {"enabled": False})
    deep_supervision_enabled = bool(deep_supervision_config["enabled"])
    lambda_mse = float(loss_cfg["lambda_mse"])
    lambda_union_angle = float(loss_cfg["lambda_union_angle"])
    union_k = int(loss_cfg["union_k"])
    union_radius = float(loss_cfg["union_radius"])
    union_min_edge = float(loss_cfg.get("union_min_edge", 0.05))
    union_angle_tol = float(loss_cfg.get("union_angle_tol", 0.001))

    gradient_accumulation_steps = int(gradient_accumulation_steps)
    if gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be a positive integer.")
    num_micro_batches = len(loader)
    optimizer.zero_grad(set_to_none=True)
    stats = {
        k: 0.0
        for k in [
            "total",
            "mse",
            "u_angle",
            "deep_supervision",
            "deep_supervision_mse",
            "deep_supervision_u_angle",
            "voxel_size",
            "swap_fraction",
            "crop_fraction",
            "slab_crop_fraction",
        ]
    }
    stats["steps"] = 0
    pbar = tqdm(
        loader,
        desc=f"Train {epoch} (rank {get_rank()})",
        leave=False,
        disable=not is_main_process(),
    )
    for it, batch in enumerate(pbar):
        accumulation_group_start = (
            it // gradient_accumulation_steps * gradient_accumulation_steps
        )
        accumulation_group_end = min(
            accumulation_group_start + gradient_accumulation_steps, num_micro_batches
        )
        accumulation_divisor = accumulation_group_end - accumulation_group_start
        should_update = it + 1 == accumulation_group_end
        if scheduler is not None and it == accumulation_group_start:
            scheduler.step()
        P_all0 = batch["P_all"].to(device, non_blocking=True).float()
        X_all0 = batch["X_all_mid_gt"].to(device, non_blocking=True).float()
        offset_view0 = batch["offset_view"].to(device, non_blocking=True).long()
        view_id0 = batch["view_id"].to(device, non_blocking=True).long()
        sample_id0 = batch["sample_id"].to(device, non_blocking=True).long()
        center_flag0 = batch["center_flag"].to(device, non_blocking=True).long()
        scale = batch["scale"].to(device, non_blocking=True).float()
        swap_fraction = float(batch["swapped"].float().mean().item())
        crop_fraction = float(batch["cropped"].float().mean().item())
        slab_crop_fraction = float(batch["slab_cropped"].float().mean().item())
        active_voxel_size = float(voxel_size)
        P_all, X_all_gt, offset_view, view_id, sample_id, center_flag, _ = (
            pre_downsample(
                P_all0,
                X_all0,
                offset_view0,
                view_id0,
                sample_id0,
                center_flag0,
                scale,
                (
                    model.module.voxel_coordinate_space
                    if hasattr(model, "module")
                    else model.voxel_coordinate_space
                ),
                voxel_size=active_voxel_size,
            )
        )
        cnt_view = torch.diff(offset_view, prepend=offset_view.new_zeros((1,)))
        lens_sample = cnt_view[0::2] + cnt_view[1::2]
        offset_sample = torch.cumsum(lens_sample, dim=0).long().to(device)
        with autocast(device_type="cuda", enabled=use_amp, dtype=torch.float16):
            out = model(
                P_all=P_all,
                offset_view=offset_view,
                offset_sample=offset_sample,
                center_flag=center_flag,
                sample_id=sample_id,
                scale=scale,
                voxel_size_in=None,
            )
        X_pred = out["pred_all"]
        idx_ds = out["idx_ds"]
        P_all = out["P_ds"]
        offset_view = out["offset_view_ds"]
        offset_sample = out["offset_sample_ds"]
        X_all_gt = X_all_gt.index_select(0, idx_ds)
        view_id = view_id.index_select(0, idx_ds)
        sample_id = sample_id.index_select(0, idx_ds)
        center_flag = center_flag.index_select(0, idx_ds)
        with autocast(device_type="cuda", enabled=False):
            stage_loss_cfg = {
                "lambda_mse": lambda_mse,
                "lambda_union_angle": lambda_union_angle,
                "union_k": union_k,
                "union_radius": union_radius,
                "union_min_edge": union_min_edge,
                "union_angle_tol": union_angle_tol,
            }
            union_knn = None
            deep_supervision_predictions = None
            deep_supervision_targets = None
            if deep_supervision_enabled:
                deep_supervision_predictions = out.get("deep_supervision_pred_all")
                if not isinstance(deep_supervision_predictions, dict):
                    raise RuntimeError(
                        "deep supervision is enabled, but model returned no auxiliary outputs"
                    )
                configured_layers = tuple(
                    int(layer) for layer in deep_supervision_config["layers"]
                )
                if tuple(deep_supervision_predictions) != configured_layers:
                    raise RuntimeError(
                        f"Deep supervision layer mismatch: "
                        f"model={tuple(deep_supervision_predictions)}, config={configured_layers}"
                    )
                deep_supervision_targets = build_stage_supervision_targets(
                    target=X_all_gt, num_stages=len(configured_layers)
                )
                if lambda_union_angle != 0.0:
                    union_knn = packed_coordinate_knn(X_all_gt, offset_sample, union_k)
            losses = coordinate_regression_losses(
                prediction=X_pred,
                target=X_all_gt,
                offset_sample=offset_sample,
                view_id=view_id,
                config=stage_loss_cfg,
                union_knn=union_knn,
            )
            deep_supervision_loss = torch.zeros(
                (), device=X_pred.device, dtype=torch.float32
            )
            deep_supervision_mse = torch.zeros_like(deep_supervision_loss)
            deep_supervision_u_angle = torch.zeros_like(deep_supervision_loss)
            if deep_supervision_enabled:
                num_stages = len(deep_supervision_targets)
                for layer, target, beta in zip(
                    deep_supervision_config["layers"],
                    deep_supervision_targets,
                    deep_supervision_config["betas"],
                ):
                    stage_losses = deep_supervision_stage_coordinate_losses(
                        prediction=deep_supervision_predictions[int(layer)],
                        target=target,
                        offset_sample=offset_sample,
                        view_id=view_id,
                        config=stage_loss_cfg,
                        union_knn=union_knn,
                    )
                    deep_supervision_loss = (
                        deep_supervision_loss + float(beta) * stage_losses["total"]
                    )
                    deep_supervision_mse = (
                        deep_supervision_mse + stage_losses["mse"] / num_stages
                    )
                    deep_supervision_u_angle = (
                        deep_supervision_u_angle + stage_losses["u_angle"] / num_stages
                    )
            loss = losses["total"] + deep_supervision_loss
            loss_mse = losses["mse"]
            loss_u_angle = losses["u_angle"]
        loss_for_backward = loss / float(accumulation_divisor)
        if use_amp and scaler is not None:
            scaler.scale(loss_for_backward).backward()
            if should_update:
                if grad_clip_norm is not None and float(grad_clip_norm) > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), max_norm=float(grad_clip_norm)
                    )
                scaler.step(optimizer)
                scaler.update()
        else:
            loss_for_backward.backward()
            if should_update:
                if grad_clip_norm is not None and float(grad_clip_norm) > 0:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), max_norm=float(grad_clip_norm)
                    )
                optimizer.step()
        if should_update:
            optimizer.zero_grad(set_to_none=True)
        stats["total"] += float(loss.item())
        stats["mse"] += float(loss_mse.item())
        stats["u_angle"] += float(loss_u_angle.item())
        stats["deep_supervision"] += float(deep_supervision_loss.item())
        stats["deep_supervision_mse"] += float(deep_supervision_mse.item())
        stats["deep_supervision_u_angle"] += float(deep_supervision_u_angle.item())
        stats["voxel_size"] += active_voxel_size
        stats["swap_fraction"] += swap_fraction
        stats["crop_fraction"] += crop_fraction
        stats["slab_crop_fraction"] += slab_crop_fraction
        stats["steps"] += 1
        if is_main_process():
            lr_now = optimizer.param_groups[0]["lr"]
            progress = dict(
                total=f"{loss.item():.4f}",
                mse=f"{loss_mse.item():.4f}",
                uang=f"{loss_u_angle.item():.4f}",
                lr=f"{lr_now:.2e}",
            )
            if deep_supervision_enabled:
                progress["dcs"] = f"{deep_supervision_loss.item():.4f}"
            pbar.set_postfix(**progress)
    steps = max(1, int(stats["steps"]))
    outm = {
        k: ddp_all_reduce_mean(stats[k] / steps, device)
        for k in [
            "total",
            "mse",
            "u_angle",
            "deep_supervision",
            "deep_supervision_mse",
            "deep_supervision_u_angle",
            "voxel_size",
            "swap_fraction",
            "crop_fraction",
            "slab_crop_fraction",
        ]
    }
    if is_main_process():
        logger.info(
            f"[Epoch {epoch:03d}] Train total={outm['total']:.8f} | mse={outm['mse']:.8f} | "
            f"u_angle={outm['u_angle']:.8f} | dcs={outm['deep_supervision']:.8f} | "
            f"dcs_mse={outm['deep_supervision_mse']:.8f} | "
            f"dcs_u_angle={outm['deep_supervision_u_angle']:.8f} | "
            f"lr={optimizer.param_groups[0]['lr']:.2e}"
        )
    outm["lr"] = float(optimizer.param_groups[0]["lr"])
    return outm


def evaluate_validation(
    model, config: dict, run_dir: str, device: torch.device, epoch: int
) -> dict:
    evaluation = config["train"]["evaluation"]
    eval_model = get_model_to_save(model)
    distributed = _is_dist_avail_and_initialized()
    if distributed:
        for parameter in eval_model.parameters():
            dist.broadcast(parameter.data, src=0)
        for buffer in eval_model.buffers():
            dist.broadcast(buffer.data, src=0)
        dist.barrier()

    training_fps_n = eval_model.fps_n
    fps_override = evaluation.get("fps_n_override")
    if fps_override is not None:
        eval_model.fps_n = None if fps_override == "all" else int(fps_override)
    try:
        metrics = evaluate_model(
            model=eval_model,
            config=config,
            benchmark_cfg={
                "benchmark": "val",
                "protocol": "validation",
                "subset": evaluation["subset"],
            },
            save_dir=os.path.join(run_dir, "evaluation", f"epoch_{epoch:03d}", "val"),
            device=device,
            epoch=epoch,
            distributed=distributed,
        )
    finally:
        eval_model.fps_n = training_fps_n
    return metrics


def run_train(config: dict, config_path: str, args=None) -> None:
    apply_train_overrides(config, args)

    experiment_cfg = config["experiment"]
    model_cfg = config["model"]
    data_cfg = config["data"]
    train_cfg = config["train"]
    loss_cfg = config["loss"]
    runtime_cfg = config["runtime"]

    runtime = argparse.Namespace(
        local_rank=0,
        dist_backend=runtime_cfg["dist_backend"],
        dist_timeout_minutes=runtime_cfg["dist_timeout_minutes"],
    )
    init_distributed_from_env(runtime)
    seed = int(runtime_cfg["seed"])
    deterministic = bool(runtime_cfg["deterministic"])
    seed_everything(seed + get_rank(), deterministic=deterministic)
    allow_tf32 = bool(runtime_cfg["allow_tf32"])
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32
    device = torch.device(
        f"cuda:{runtime.local_rank}" if torch.cuda.is_available() else "cpu"
    )
    assert device.type == "cuda", "CUDA is required"
    use_amp = bool(train_cfg["amp"])
    torch.backends.cudnn.benchmark = not deterministic

    experiment_root = os.path.join(experiment_cfg["output_dir"], experiment_cfg["name"])
    if experiment_cfg["use_timestamp"]:
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") if is_main_process() else ""
        ts = broadcast_string_from_rank0(ts)
        run_dir = os.path.join(experiment_root, ts)
    else:
        run_dir = experiment_root

    resume = train_cfg["resume"]
    resume_path = resolve_resume_path_distributed(resume, experiment_root)
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    if is_main_process():
        os.makedirs(ckpt_dir, exist_ok=True)
    logger = setup_logger_ddp(run_dir, filename="train.log")
    if is_main_process():
        logger.info(
            f"Using device: {device}, AMP: {use_amp}, "
            f"distributed={runtime.distributed}, world_size={get_world_size()}"
        )
        logger.info("Config: %s", os.path.basename(config_path))
        save_config_snapshot(config, run_dir)
        backup_py_files(run_dir)
    if runtime.distributed:
        dist.barrier()

    train_dataset_cfg = dict(data_cfg["train_dataset"])
    train_ds = ThreeDMatchArchetypePairDataset(
        dataset_root=data_cfg["dataset_root"], **train_dataset_cfg
    )
    train_sampler = (
        DistributedSampler(train_ds, shuffle=True, drop_last=False)
        if runtime.distributed
        else None
    )
    collate_fn = make_concat_collate_fn()
    g = torch.Generator()
    g.manual_seed(seed)
    worker_init_fn = make_worker_init_fn(seed + 1000 * int(get_rank()))
    loader_cfg = data_cfg["loader"]
    train_loader = DataLoader(
        train_ds,
        batch_size=int(loader_cfg["batch_size_per_gpu"]),
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=int(loader_cfg["num_workers"]),
        pin_memory=bool(loader_cfg["pin_memory"]),
        worker_init_fn=worker_init_fn,
        generator=g,
        drop_last=bool(loader_cfg["drop_last"]),
        collate_fn=collate_fn,
    )

    base_model = R2(**model_cfg).to(device)
    init_checkpoint = train_cfg.get("init_checkpoint")
    if init_checkpoint is not None:
        load_initial_weights(
            model=base_model,
            path=init_checkpoint,
            expected_model_config=model_cfg,
            strict=True,
        )
    model = base_model
    if runtime.distributed:
        model = DDP(
            model,
            device_ids=[runtime.local_rank],
            output_device=runtime.local_rank,
            broadcast_buffers=False,
        )

    optimizer_cfg = train_cfg["optimizer"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(optimizer_cfg["lr"]),
        weight_decay=float(optimizer_cfg["weight_decay"]),
    )
    scaler = GradScaler("cuda", enabled=use_amp)
    gradient_accumulation_steps = int(train_cfg.get("gradient_accumulation_steps", 1))
    steps_per_epoch = int(math.ceil(len(train_loader) / gradient_accumulation_steps))
    num_epochs = int(train_cfg["num_epochs"])
    total_steps = max(1, int(num_epochs * steps_per_epoch))
    scheduler_cfg = train_cfg["scheduler"]
    warmup_steps = (
        int(scheduler_cfg["warmup_steps"])
        if scheduler_cfg.get("warmup_steps", 0) > 0
        else int(max(0, scheduler_cfg.get("warmup_epochs", 0)) * steps_per_epoch)
    )
    scheduler = WarmupCosineLR(
        optimizer=optimizer,
        base_lr=float(optimizer_cfg["lr"]),
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        min_lr=float(scheduler_cfg["min_lr"]),
    )

    start_epoch = 1
    best_val, best_epoch = -1.0, -1
    if resume_path is not None:
        if runtime.distributed:
            dist.barrier()
        start_epoch, best_val, best_epoch = load_checkpoint(
            model=model,
            optimizer=optimizer,
            scaler=scaler if use_amp else None,
            scheduler=scheduler,
            path=resume_path,
            device=device,
            expected_config=config,
            strict=True,
        )
        if is_main_process():
            source = Path(resume_path).resolve().parent / "best_val.pth"
            target = Path(ckpt_dir).resolve() / "best_val.pth"
            if source != target and best_val >= 0:
                if source.is_file():
                    shutil.copy2(source, target)
                else:
                    logger.warning("Missing best_val.pth in the resume directory.")
            logger.info("Resuming %s at epoch %d", os.path.basename(resume_path), start_epoch)
        if runtime.distributed:
            dist.barrier()

    for epoch in range(start_epoch, num_epochs + 1):
        if runtime.distributed and train_sampler is not None:
            train_sampler.set_epoch(epoch)
        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            logger=logger,
            scaler=scaler,
            use_amp=use_amp,
            voxel_size=data_cfg["pre_downsample_voxel_size"],
            loss_cfg=loss_cfg,
            grad_clip_norm=float(train_cfg["grad_clip_norm"]),
            scheduler=scheduler,
            gradient_accumulation_steps=gradient_accumulation_steps,
        )
        metrics = evaluate_validation(model, config, run_dir, device, epoch)
        if is_main_process():
            val_rr = float(metrics["rr"])
            state = {
                "epoch": epoch,
                "model_state": get_model_to_save(model).state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scaler_state": scaler.state_dict() if use_amp else None,
                "scheduler_state": scheduler.state_dict(),
                "config_version": CONFIG_VERSION,
                "config": config,
            }
            best_val, best_epoch = save_checkpoints(
                ckpt_dir, state, val_rr, best_val, best_epoch
            )
            metrics_csv = os.path.join(run_dir, "metrics.csv")
            row = {
                "epoch": epoch,
                "lr": train_metrics["lr"],
                "train_fps_n": get_model_to_save(model).fps_n,
                "train_batch_size_per_gpu": int(train_loader.batch_size),
                "train_gradient_accumulation_steps": gradient_accumulation_steps,
                "train_total": train_metrics["total"],
                "train_mse": train_metrics["mse"],
                "train_u_angle": train_metrics["u_angle"],
                "train_deep_supervision": train_metrics["deep_supervision"],
                "train_deep_supervision_mse": train_metrics["deep_supervision_mse"],
                "train_deep_supervision_u_angle": train_metrics[
                    "deep_supervision_u_angle"
                ],
                "train_voxel_mean": train_metrics["voxel_size"],
                "train_swap_mean": train_metrics["swap_fraction"],
                "train_crop_mean": train_metrics["crop_fraction"],
                "train_slab_crop_mean": train_metrics["slab_crop_fraction"],
                "val_rr": val_rr,
                "val_loss_total": metrics["loss_total"],
                "val_loss_mse": metrics["loss_mse"],
                "val_loss_u_angle": metrics["loss_u_angle"],
                "best_val": best_val,
                "best_val_epoch": best_epoch,
                "is_best_val": int(epoch == best_epoch),
            }
            append_metrics_csv(metrics_csv, row)
        if runtime.distributed:
            dist.barrier()
    cleanup_distributed()
