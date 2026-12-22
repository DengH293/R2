"""DDP / single-GPU training engine for R2 on KITTI Odometry."""

from __future__ import annotations

import os
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset

from r2.checkpoints import save_checkpoints
from r2.config import apply_train_overrides, save_config_snapshot
from r2.datasets.kitti import KITTIPairs, unique_sample
from r2.engines.eval_3dmatch import make_eval_collate, register
from r2.engines.train_3dmatch import (
    append_metrics_csv,
    load_initial_weights,
    backup_py_files,
    setup_logger_ddp,
)
from r2.losses import cross_view_angle_loss, packed_coordinate_knn
from r2.models import R2


def _stage_metrics(pred, truth, idx, view, cfg):
    mse = (pred.float() - truth).square().mean()
    angle = cross_view_angle_loss(
        truth,
        pred.float(),
        idx,
        view.long(),
        radius=cfg["union_radius"],
        min_edge_len=cfg["union_min_edge"],
        res_tol=cfg["union_angle_tol"],
    )
    return cfg["lambda_mse"] * mse + cfg["lambda_union_angle"] * angle, mse, angle


def _load_resume_checkpoint(path: str) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    required = {"epoch", "optimizer", "scheduler", "scaler"}
    if (
        not isinstance(checkpoint, dict)
        or not required.issubset(checkpoint)
        or not isinstance(checkpoint.get("model", checkpoint.get("model_state")), dict)
    ):
        raise ValueError(
            "Use --resume with a full KITTI training checkpoint or --weight with model weights."
        )
    return checkpoint


def run_train(config: dict, config_path: str, args=None) -> None:
    apply_train_overrides(config, args)
    train = config["train"]
    loader_config = config["data"]["loader"]
    epochs = int(train["num_epochs"])
    batch_size = int(loader_config["batch_size_per_gpu"])
    workers = int(loader_config["num_workers"])
    resume = train.get("resume")
    ck = _load_resume_checkpoint(resume) if resume else None
    if ck is not None and ck["scheduler"]["T_max"] != epochs:
        raise ValueError(
            f"Resume requires the original schedule of {ck['scheduler']['T_max']} epochs. "
            "Use --weight to start a new schedule."
        )

    distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if distributed:
        local = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local)
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        world = dist.get_world_size()
    else:
        local, rank, world = 0, 0, 1
        torch.cuda.set_device(0)

    device = torch.device("cuda", local)
    seed = int(config["runtime"]["seed"])
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    torch.cuda.manual_seed_all(seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    exp = config["experiment"]
    candidate = Path(exp["output_dir"]) / exp["name"]
    if exp.get("use_timestamp", True):
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") if rank == 0 else ""
        if distributed:
            obj = [ts]
            dist.broadcast_object_list(obj, src=0)
            ts = obj[0]
        candidate = candidate / ts
    out = Path(resume).resolve().parent.parent if resume else candidate
    ckpt_dir = out / "checkpoints"

    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(exist_ok=True)
        if not resume:
            save_config_snapshot(config, str(out))
            backup_py_files(str(out))
    if distributed:
        dist.barrier()

    logger = setup_logger_ddp(str(out))
    if rank == 0:
        logger.info("Config: %s", os.path.basename(config_path))
    base_model = R2(**config["model"]).to(device)
    if train.get("init_checkpoint"):
        load_initial_weights(base_model, train["init_checkpoint"], config["model"])
    model = (
        DDP(base_model, device_ids=[local], broadcast_buffers=False)
        if distributed
        else base_model
    )
    raw_model = model.module if distributed else model

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["train"]["optimizer"]["lr"]),
        weight_decay=float(config["train"]["optimizer"]["weight_decay"]),
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=float(config["train"]["scheduler"]["min_lr"])
    )
    scaler = torch.amp.GradScaler("cuda")

    start = 0
    best_val, best_epoch = -1.0, -1
    if ck is not None:
        raw_model.load_state_dict(ck.get("model", ck.get("model_state")), strict=True)
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start = int(ck["epoch"])
        best_val = float(ck.get("best_val", -1.0))
        best_epoch = int(ck.get("best_val_epoch", -1))
        del ck

    train_ds = KITTIPairs(
        "train",
        config["data"]["train_dataset"]["point_limit"],
        augment=config["data"]["train_dataset"]["use_augmentation"],
        root=config["data"]["dataset_root"],
        geometry_augmentation=config["data"]["train_dataset"].get(
            "geometry_augmentation"
        ),
    )
    val_ds = KITTIPairs(
        "val",
        config["data"]["test_dataset"]["point_limit"],
        augment=False,
        root=config["data"]["dataset_root"],
    )
    sampler = (
        DistributedSampler(
            train_ds,
            num_replicas=world,
            rank=rank,
            shuffle=True,
            seed=seed,
            drop_last=False,
        )
        if distributed
        else None
    )
    collate = make_eval_collate()
    loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=workers,
        pin_memory=True,
        collate_fn=collate,
        persistent_workers=False,
        **({"prefetch_factor": 2} if workers else {}),
    )
    vi = list(range(rank, len(val_ds), world))
    vloader = DataLoader(
        Subset(val_ds, vi),
        batch_size=1,
        num_workers=int(config["train"]["evaluation"]["num_workers"]),
        pin_memory=True,
        collate_fn=collate,
    )

    loss_cfg = dict(config["loss"])
    ds_cfg = loss_cfg["deep_supervision"]
    voxel_size = float(config["model"]["voxel_size_in"])

    def prepare(batch):
        b = {
            k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
            for k, v in batch.items()
        }
        ix, off = unique_sample(b["P_all"], b["offset_view"], voxel_size)
        counts = off.diff(prepend=off.new_zeros(1))
        so = (counts[::2] + counts[1::2]).cumsum(0)
        return b, ix, off, so

    def forward(net, b, ix, off, so):
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pred = net(
                b["P_all"][ix],
                off,
                so,
                b["center_flag"][ix],
                b["sample_id"][ix],
                b["scale"],
            )
        selected = ix[pred["idx_ds"]]
        return pred, selected, b["view_id"][selected]

    for epoch in range(start, epochs):
        train_ds.epoch = epoch
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        overflows = 0
        train_sums = torch.zeros(5, device=device, dtype=torch.float64)
        epoch_lr = opt.param_groups[0]["lr"]
        for step, batch in enumerate(loader):
            opt.zero_grad(set_to_none=True)
            b, ix, off, so = prepare(batch)
            pred, selected, view = forward(model, b, ix, off, so)
            truth = b["X_all_mid_gt"][selected].float()
            knn = packed_coordinate_knn(
                truth, pred["offset_sample_ds"], int(loss_cfg["union_k"])
            )
            loss, mse, angle = _stage_metrics(
                pred["pred_all"], truth, knn, view, loss_cfg
            )
            auxiliary = loss.detach().new_zeros(())
            if ds_cfg.get("enabled", False):
                for layer, beta in zip(ds_cfg["layers"], ds_cfg["betas"]):
                    aux, _, _ = _stage_metrics(
                        pred["deep_supervision_pred_all"][layer],
                        truth,
                        knn,
                        view,
                        loss_cfg,
                    )
                    loss = loss + float(beta) * aux
                    auxiliary = auxiliary + float(beta) * aux.detach()
            train_sums += torch.stack(
                [
                    loss.detach(),
                    mse.detach(),
                    angle.detach(),
                    auxiliary,
                    loss.new_ones(()),
                ]
            ).double()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(config["train"]["grad_clip_norm"])
            )
            valid = torch.isfinite(norm).int()
            if distributed:
                dist.all_reduce(valid, op=dist.ReduceOp.MIN)
            if valid.item():
                scaler.step(opt)
                scaler.update()
                overflows = 0
            else:
                scaler.update(new_scale=scaler.get_scale() / 2)
                overflows += 1
                if overflows >= 8:
                    raise RuntimeError("Persistent nonfinite gradients")
            if rank == 0 and step % int(config["runtime"]["log_every"]) == 0:
                logger.info(
                    "[Epoch %03d] step=%d/%d loss=%.6f lr=%.2e",
                    epoch + 1,
                    step + 1,
                    len(loader),
                    float(loss.detach()),
                    epoch_lr,
                )

        if distributed:
            for buffer in raw_model.buffers():
                if buffer.is_floating_point():
                    dist.all_reduce(buffer)
                    buffer.div_(world)
                else:
                    dist.broadcast(buffer, src=0)

        model.eval()
        sums = torch.zeros(6, device=device, dtype=torch.float64)
        with torch.no_grad():
            for batch in vloader:
                b, ix, off, so = prepare(batch)
                pred, selected, view = forward(raw_model, b, ix, off, so)
                sid = b["sample_id"][selected]
                world_pts = (
                    b["P_all"][selected] * b["scale"][sid, None] + b["center"][sid]
                )
                c = pred["offset_view_ds"].diff(prepend=off.new_zeros(1))
                transform, _ = register(
                    world_pts[view == 0],
                    world_pts[view == 1],
                    pred["pred_all"][view == 0].float(),
                    pred["pred_all"][view == 1].float(),
                    c[::2].cumsum(0),
                    c[1::2].cumsum(0),
                )
                rre = torch.rad2deg(
                    torch.acos(
                        (
                            (torch.trace(transform[0, :3, :3].T @ b["R_gt"][0]) - 1) / 2
                        ).clamp(-1, 1)
                    )
                )
                rte = torch.linalg.norm(transform[0, :3, 3] - b["t_gt"][0])
                accepted = (
                    (rre < config["test"]["rotation_threshold_deg"])
                    & (rte < config["test"]["translation_threshold_m"])
                ).double()
                sums += torch.stack(
                    [
                        accepted,
                        rre.double(),
                        rte.double(),
                        rre.new_tensor(1.0).double(),
                        accepted * rre.double(),
                        accepted * rte.double(),
                    ]
                )
        if distributed:
            dist.all_reduce(train_sums)
            dist.all_reduce(sums)
        if len(val_ds) == 0 or int(sums[3]) != len(val_ds):
            raise RuntimeError("Expected one result per KITTI validation pair.")
        val_rr = float(sums[0] / sums[3])
        sched.step()

        if rank == 0:
            state = dict(
                model=raw_model.state_dict(),
                optimizer=opt.state_dict(),
                scheduler=sched.state_dict(),
                scaler=scaler.state_dict(),
                config=config,
                epoch=epoch + 1,
            )
            best_val, best_epoch = save_checkpoints(
                ckpt_dir, state, val_rr, best_val, best_epoch
            )
            result = {
                "epoch": epoch + 1,
                "eval_split": "val",
                "val_rr": val_rr,
                "val_rre_deg_succ": (
                    float(sums[4] / sums[0]) if sums[0] > 0 else float("nan")
                ),
                "val_rte_m_succ": (
                    float(sums[5] / sums[0]) if sums[0] > 0 else float("nan")
                ),
                "best_val": best_val,
                "train_total": float(train_sums[0] / train_sums[4].clamp_min(1)),
                "train_mse": float(train_sums[1] / train_sums[4].clamp_min(1)),
                "train_u_angle": float(train_sums[2] / train_sums[4].clamp_min(1)),
                "train_dcs": float(train_sums[3] / train_sums[4].clamp_min(1)),
                "lr": epoch_lr,
            }
            append_metrics_csv(str(out / "metrics.csv"), result)
            logger.info(
                "Epoch %d/%d | loss %.5f | val RR %.2f%% | best %.2f%%",
                epoch + 1, epochs, result["train_total"], 100 * val_rr, 100 * best_val,
            )
        if distributed:
            dist.barrier()

    if distributed:
        dist.destroy_process_group()
