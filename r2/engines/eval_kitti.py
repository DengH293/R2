"""Standalone KITTI Odometry evaluation for R2 (555 official test pairs, MNN+SVD)."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from r2.checkpoints import checkpoint_sha256, read_model_weights
from r2.config import assert_model_configs_equal, load_config
from r2.datasets.kitti import KITTIPairs, unique_sample
from r2.engines.eval_3dmatch import (
    compute_registration_error,
    make_eval_collate,
    register,
)
from r2.models import R2
from r2.tta import candidate_rotation, fit_residual, progressive32, select_policy


def _load_kitti_model(ckpt_path: Path, expected_config: dict, device: torch.device):
    state, config, epoch = read_model_weights(ckpt_path)
    if config is not None:
        assert_model_configs_equal(expected_config["model"], config["model"])
    model = R2(**expected_config["model"]).to(device)
    model.load_state_dict(state, strict=True)
    return model.eval(), epoch


def run_eval(config: dict, args=None) -> dict:
    if args is not None:
        if getattr(args, "data_root", None):
            config["data"]["dataset_root"] = args.data_root
        if getattr(args, "checkpoint", None):
            config["test"]["checkpoint"]["path"] = args.checkpoint
        if getattr(args, "save_dir", None):
            config["test"]["save_dir"] = args.save_dir
        if getattr(args, "fps_n", None) is not None:
            config["test"]["fps_n_override"] = args.fps_n

    use_tta = bool(getattr(args, "tta", False)) if args is not None else False
    tta_mode = getattr(args, "tta_mode", "gated33") if args is not None else "gated33"

    seed = int(config["runtime"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ckpt_path = Path(os.path.abspath(os.path.expanduser(config["test"]["checkpoint"]["path"])))
    if not ckpt_path.is_file():
        raise FileNotFoundError(ckpt_path)
    out = Path(config["test"]["save_dir"])
    out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    model, epoch = _load_kitti_model(ckpt_path, config, device)
    fps_override = config["test"].get("fps_n_override")
    if fps_override is not None:
        model.fps_n = None if fps_override == "all" else int(fps_override)

    root = Path(config["data"]["dataset_root"])
    data = KITTIPairs("test", point_limit=None, augment=False, root=root)
    loader = DataLoader(
        data,
        batch_size=1,
        num_workers=int(config["test"].get("num_workers", 2)),
        pin_memory=True,
        collate_fn=make_eval_collate(),
    )

    rot_thresh = float(config["test"]["rotation_threshold_deg"])
    trans_thresh = float(config["test"]["translation_threshold_m"])
    voxel_size = float(config["model"]["voxel_size_in"])

    print(
        f"KITTI eval | checkpoint={ckpt_path.name} | pairs={len(data)} | "
        f"fps_n={model.fps_n} | tta={use_tta}",
        flush=True,
    )

    records = []
    transforms = []
    began = time.perf_counter()
    pairs_path = out / "pairs.jsonl"
    with torch.no_grad(), pairs_path.open("w", encoding="utf-8") as file:
        for i, batch in enumerate(loader):
            b = {
                k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                for k, v in batch.items()
            }
            candidates = []
            if use_tta:
                rotations = (
                    [(0, 0, d) for d in (0, 90, 180, 270)]
                    if tta_mode == "yaw4-min"
                    else progressive32()
                )
            else:
                rotations = [(0, 0, 0)]
            for angles in rotations:
                points = b["P_all"]
                if angles != (0, 0, 0):
                    rotation = candidate_rotation(angles, points.device, points.dtype)
                    points = (points @ rotation.T).contiguous()
                ix, off = unique_sample(points, b["offset_view"], voxel_size)
                counts = off.diff(prepend=off.new_zeros(1))
                so = (counts[::2] + counts[1::2]).cumsum(0)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    pred = model(
                        points[ix],
                        off,
                        so,
                        b["center_flag"][ix],
                        b["sample_id"][ix],
                        b["scale"],
                    )
                selected = ix[pred["idx_ds"]]
                view = b["view_id"][selected]
                sid = b["sample_id"][selected]
                xyz = b["P_all"][selected]
                prediction = pred["pred_all"].float()
                world = xyz * b["scale"][sid, None] + b["center"][sid]
                c = pred["offset_view_ds"].diff(prepend=off.new_zeros(1))
                transform, _ = register(
                    world[view == 0],
                    world[view == 1],
                    prediction[view == 0],
                    prediction[view == 1],
                    c[::2].cumsum(0),
                    c[1::2].cumsum(0),
                )
                candidate = dict(
                    angles=angles, transform=transform[0].cpu().numpy().tolist()
                )
                if use_tta:
                    es = fit_residual(xyz[view == 0], prediction[view == 0])
                    et = fit_residual(xyz[view == 1], prediction[view == 1])
                    candidate.update(
                        source_rmse=float(es),
                        target_rmse=float(et),
                        worst=float(torch.maximum(es, et)),
                    )
                candidates.append(candidate)
                if not use_tta or (
                    tta_mode == "gated33"
                    and select_policy(candidates, "worst", 0.015, 0.02)[1]
                ):
                    break

            if use_tta and tta_mode == "yaw4-min":
                choice = min(range(len(candidates)), key=lambda j: candidates[j]["worst"])
            elif use_tta:
                choice, _ = select_policy(candidates, "worst", 0.015, 0.02)
            else:
                choice = 0

            est_t = np.asarray(candidates[choice]["transform"], dtype=np.float32)
            m = data.metadata[i]
            rre, rte = compute_registration_error(np.asarray(m["transform"]), est_t)
            row = dict(
                index=i,
                seq_id=int(m["seq_id"]),
                source_frame=int(m["frame1"]),
                target_frame=int(m["frame0"]),
                rre_deg=float(rre),
                rte_m=float(rte),
                success=bool(rre < rot_thresh and rte < trans_thresh),
                transform=est_t.tolist(),
            )
            records.append(row)
            transforms.append(est_t)
            file.write(json.dumps(row) + "\n")
            file.flush()
            if (i + 1) % 50 == 0 or i + 1 == len(data):
                failed = sum(not r["success"] for r in records)
                print(f"KITTI {i + 1}/{len(data)} | failed={failed}", flush=True)

    good = [r for r in records if r["success"]]
    summary = dict(
        checkpoint=ckpt_path.name,
        checkpoint_sha256=checkpoint_sha256(ckpt_path),
        fps_n=model.fps_n,
        pairs=len(records),
        successes=len(good),
        failures=len(records) - len(good),
        tr_percent=100.0 * len(good) / max(1, len(records)),
        re_deg_success_mean=float(np.mean([r["rre_deg"] for r in good])) if good else None,
        te_cm_success_mean=(
            100.0 * float(np.mean([r["rte_m"] for r in good])) if good else None
        ),
        failed_indices=[r["index"] for r in records if not r["success"]],
        tta=use_tta,
        elapsed_seconds=time.perf_counter() - began,
    )
    if epoch is not None:
        summary["checkpoint_epoch"] = epoch
    np.save(out / "transforms.npy", np.stack(transforms))
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"KITTI eval complete: {json.dumps(summary, indent=2)}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Evaluate R2 on KITTI Odometry.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--save-dir", default=None)
    parser.add_argument("--fps-n", type=int, default=None)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--tta-mode", choices=["gated33", "yaw4-min"], default="gated33")
    args = parser.parse_args()
    config = load_config(os.path.abspath(args.config), model_cls=R2)
    run_eval(config, args)


if __name__ == "__main__":
    main()
