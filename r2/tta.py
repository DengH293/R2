"""Sequential rigidity-guided TTA for R2 on 3DMatch and 3DLoMatch.

Both scans rotate together after voxelization. By default, the larger
normalized rigid-fit RMSE determines whether to try another rotation.
Ground truth is used to report registration metrics.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.amp import autocast
from torch.utils.data import DataLoader

from r2.checkpoints import checkpoint_sha256
from r2.config import get_dataset_type, load_config
from r2.datasets.threedmatch import ThreeDMatchArchetypePairDataset
from r2.engines.eval_3dmatch import (
    SCENE_ABBR,
    SCENE_FRAGMENTS,
    IndexedDataset,
    checkpoint_path,
    compute_registration_error,
    compute_transform_error,
    configure_runtime,
    estimate_transform,
    load_model,
    load_scene_ground_truth,
    make_eval_collate,
    mutual_nearest_neighbors,
    select_official_pairs,
    voxel_sample,
)
from r2.models import R2
from r2.ops import metric_voxel_sample


def progressive32():
    """Identity then eight XYZ sign combinations per 15/30/45/60 degree tier."""
    return [(0, 0, 0)] + [
        (x * a, y * a, z * a)
        for a in [15, 30, 45, 60]
        for x in [1, -1]
        for y in [1, -1]
        for z in [1, -1]
    ]


def matrix_xyz(spec):
    x, y, z = np.deg2rad(spec)
    cx, cy, cz = np.cos([x, y, z])
    sx, sy, sz = np.sin([x, y, z])
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def yaw_rotation(degrees: float, device: torch.device, dtype: torch.dtype):
    radians = torch.tensor(np.deg2rad(degrees), device=device, dtype=dtype)
    cosine = torch.cos(radians)
    sine = torch.sin(radians)
    rotation = torch.eye(3, device=device, dtype=dtype)
    rotation[0, 0] = cosine
    rotation[0, 1] = -sine
    rotation[1, 0] = sine
    rotation[1, 1] = cosine
    return rotation


def _empty_method_stats():
    return {
        "success": {scene: 0 for scene in SCENE_FRAGMENTS},
        "evaluated": {scene: 0 for scene in SCENE_FRAGMENTS},
        "rre": defaultdict(list),
        "rte": defaultdict(list),
    }


def _record_result(
    stats, scene, ground_truth, covariance, transform, threshold_squared
):
    success = (
        compute_transform_error(ground_truth, covariance, transform) < threshold_squared
    )
    stats["success"][scene] += int(success)
    stats["evaluated"][scene] += 1
    if success:
        rre, rte = compute_registration_error(ground_truth, transform)
        stats["rre"][scene].append(rre)
        stats["rte"][scene].append(rte)
    return bool(success)


def _summarize_method(method, stats, scene_ground_truth):
    scene_rows = []
    for scene in SCENE_FRAGMENTS:
        gt_pairs = len(scene_ground_truth[scene]["pair_to_index"])
        rre_values = stats["rre"][scene]
        rte_values = stats["rte"][scene]
        scene_rows.append(
            {
                "method": method,
                "scene": scene,
                "scene_abbr": SCENE_ABBR[scene],
                "gt_pairs": gt_pairs,
                "eval_gt_pairs": stats["evaluated"][scene],
                "success": stats["success"][scene],
                "rr": stats["success"][scene] / gt_pairs,
                "mean_rre_succ": float(np.mean(rre_values)) if rre_values else None,
                "mean_rte_succ": float(np.mean(rte_values)) if rte_values else None,
            }
        )
    valid_rre = [np.mean(values) for values in stats["rre"].values() if values]
    valid_rte = [np.mean(values) for values in stats["rte"].values() if values]
    return {
        "method": method,
        "rr_scene_unweighted": float(np.mean([row["rr"] for row in scene_rows])),
        "total_success": sum(row["success"] for row in scene_rows),
        "total_gt_pairs": sum(row["gt_pairs"] for row in scene_rows),
        "mean_rre_succ_scene_unweighted": float(np.mean(valid_rre)) if valid_rre else None,
        "mean_rte_succ_scene_unweighted": float(np.mean(valid_rte)) if valid_rte else None,
        "per_scene_rows": scene_rows,
    }


def candidate_rotation(spec, device, dtype):
    if isinstance(spec, (tuple, list)):
        if spec[0] == 0 and spec[1] == 0:
            return yaw_rotation(spec[2], device, dtype)
        return torch.tensor(matrix_xyz(spec), device=device, dtype=dtype)
    return yaw_rotation(spec, device, dtype)


def fit_residual(xyz, pred):
    batch = torch.zeros(len(xyz), dtype=torch.long, device=xyz.device)
    fitted, _ = estimate_transform(xyz.float(), pred.float(), batch, 1)
    difference = xyz.float() @ fitted[0, :3, :3].T + fitted[0, :3, 3] - pred.float()
    return difference.square().sum(1).mean().sqrt()


def select_candidate(candidates, metric, threshold):
    for i, candidate in enumerate(candidates):
        if candidate[metric] <= threshold:
            return (i, True)
    return (min(range(len(candidates)), key=lambda i: candidates[i][metric]), False)


def select_policy(candidates, metric, threshold, start_threshold):
    if candidates[0][metric] <= start_threshold:
        return (0, True)
    return select_candidate(candidates, metric, threshold)


def self_check(device):
    xyz = torch.randn(128, 3, device=device)
    rot = yaw_rotation(37, device, xyz.dtype)
    truth = xyz @ rot.T + xyz.new_tensor([0.2, -0.4, 0.6])
    assert fit_residual(xyz, truth).item() < 1e-05
    assert fit_residual(xyz, truth * 0.6).item() > 0.1
    assert select_candidate(
        [{"rmse": 0.03}, {"rmse": 0.01}, {"rmse": 0.001}], "rmse", 0.02
    ) == (1, True)
    assert select_candidate([{"rmse": 0.03}, {"rmse": 0.04}], "rmse", 0.02) == (
        0,
        False,
    )


@torch.inference_mode()
def evaluate(model, config, bc, args, device, checkpoint):
    data, test = (config["data"], config["test"])
    benchmark = bc["benchmark"].lower()
    folder = "3DMatch" if benchmark == "3dmatch" else "3DLoMatch"
    gt = {
        scene: load_scene_ground_truth(data["dataset_root"], folder, scene)
        for scene in SCENE_FRAGMENTS
    }
    dataset = ThreeDMatchArchetypePairDataset(
        dataset_root=data["dataset_root"], subset=bc["subset"], **data["test_dataset"]
    )
    indices = select_official_pairs(dataset, gt)
    official_count = sum(len(s["pair_to_index"]) for s in gt.values())
    assert len(indices) == official_count, (len(indices), official_count)
    if args.max_pairs is not None:
        indices = indices[: args.max_pairs]
    prefix = {}
    if args.reuse_prefix:
        previous = json.loads(
            (Path(args.reuse_prefix) / (benchmark + "_summary.json")).read_text()
        )
        if previous.get("checkpoint_sha256") != args.checkpoint_sha256:
            raise ValueError("Cached candidates require the same checkpoint SHA256.")
        new_angles = json.loads(json.dumps(args.angles))
        assert (
            previous["angles"] == new_angles[: len(previous["angles"])]
        ), "Cache must be an identical ordered prefix"
        assert previous.get("fps_n", model.fps_n) == model.fps_n
        old_rows = [
            json.loads(line)
            for line in (Path(args.reuse_prefix) / (benchmark + ".jsonl"))
            .read_text()
            .splitlines()
        ]
        prefix = {(r["scene"], r["frag_id0"], r["frag_id1"]): r for r in old_rows}
        assert len(prefix) == len(old_rows)
    loader = DataLoader(
        IndexedDataset(dataset, indices),
        batch_size=1,
        shuffle=False,
        num_workers=test["num_workers"],
        pin_memory=True,
        collate_fn=make_eval_collate(),
    )
    stats = _empty_method_stats()
    base_stats = _empty_method_stats()
    total_passes = 0
    accepted_bad = rescue = harm = 0
    cuda_ms = 0.0
    identity_ms = 0.0
    new_passes = 0
    wall_start = time.perf_counter()
    path = Path(args.save_dir) / (benchmark + ".jsonl")
    with path.open("w", encoding="utf-8") as stream:
        for pair_index, batch in enumerate(loader):
            points = batch["P_all"].to(device).float()
            ov = batch["offset_view"].to(device).long()
            vid = batch["view_id"].to(device).long()
            sid = batch["sample_id"].to(device).long()
            flag = batch["center_flag"].to(device).long()
            center = batch["center"].to(device).float()
            scale = batch["scale"].to(device).float()
            torch.cuda.synchronize()
            start = time.perf_counter()
            if model.voxel_coordinate_space == "metric":
                sampled, ov = metric_voxel_sample(
                    (points * scale[sid, None]).contiguous(),
                    ov,
                    data["pre_downsample_voxel_size"],
                )
            else:
                sampled, ov = voxel_sample(
                    points, ov, data["pre_downsample_voxel_size"]
                )
            points, vid, sid, flag = [
                x.index_select(0, sampled) for x in [points, vid, sid, flag]
            ]
            counts = torch.diff(ov, prepend=ov.new_zeros(1))
            osample = (counts[0::2] + counts[1::2]).cumsum(0)
            key = (
                batch["scene_name"][0],
                int(batch["frag_id0"][0]),
                int(batch["frag_id1"][0]),
            )
            candidates = []
            prefix_accepted = False
            if args.reuse_prefix:
                candidates = [dict(c) for c in prefix[key]["candidates"]]
                prefix_choice, prefix_accepted = select_policy(
                    candidates, args.metric, args.threshold, args.start_threshold
                )
                if prefix_accepted:
                    candidates = candidates[: prefix_choice + 1]
            reused_count = len(candidates)
            identity_elapsed = 0.0
            remaining = [] if prefix_accepted else args.angles[len(candidates) :]
            for degrees in remaining:
                rotation = candidate_rotation(degrees, device, points.dtype)
                augmented = (points @ rotation.T).contiguous()
                with autocast(device_type="cuda", enabled=True, dtype=torch.float16):
                    output = model(augmented, ov, osample, flag, sid, scale)
                new_passes += 1
                ix = output["idx_ds"]
                xyz = points[ix]
                pred = output["pred_all"].float()
                src = vid[ix] == 0
                err_s = fit_residual(xyz[src], pred[src])
                err_t = fit_residual(xyz[~src], pred[~src])
                rmse = float(torch.sqrt((err_s.square() + err_t.square()) / 2))
                worst = float(torch.maximum(err_s, err_t))
                assert np.isfinite(rmse) and np.isfinite(worst)
                world = xyz * scale[sid[ix], None] + center[sid[ix]]
                outcounts = torch.diff(
                    output["offset_view_ds"], prepend=ov.new_zeros(1)
                )
                so, to = (outcounts[0::2].cumsum(0), outcounts[1::2].cumsum(0))
                si, ti = mutual_nearest_neighbors(pred[src], pred[~src], so, to)
                cb = torch.zeros(len(si), device=device, dtype=torch.long)
                transform, _ = estimate_transform(
                    world[src][si], world[~src][ti], cb, 1
                )
                candidates.append(
                    dict(
                        angle=degrees,
                        rmse=rmse,
                        worst=worst,
                        source_rmse=float(err_s),
                        target_rmse=float(err_t),
                        transform=transform[0].cpu().numpy().tolist(),
                    )
                )
                torch.cuda.synchronize()
                candidates[-1]["elapsed_seconds"] = time.perf_counter() - start
                if len(candidates) == 1:
                    identity_elapsed = candidates[-1]["elapsed_seconds"]
                if (
                    not args.collect_all
                    and select_policy(
                        candidates, args.metric, args.threshold, args.start_threshold
                    )[1]
                ):
                    break
            choice, accepted = select_policy(
                candidates, args.metric, args.threshold, args.start_threshold
            )
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            cuda_ms += elapsed * 1000
            identity_ms += identity_elapsed * 1000
            scene = batch["scene_name"][0]
            pair = (int(batch["frag_id0"][0]), int(batch["frag_id1"][0]))
            gi = gt[scene]["pair_to_index"][pair]
            truth = gt[scene]["logs"][gi]["transform"]
            covariance = gt[scene]["infos"][gi]["covariance"]
            for c in candidates:
                c["gt_error"] = float(
                    compute_transform_error(
                        truth, covariance, np.array(c["transform"], dtype=np.float32)
                    )
                )
            good = _record_result(
                stats,
                scene,
                truth,
                covariance,
                np.array(candidates[choice]["transform"], dtype=np.float32),
                test["rmse_threshold"] ** 2,
            )
            original = _record_result(
                base_stats,
                scene,
                truth,
                covariance,
                np.array(candidates[0]["transform"], dtype=np.float32),
                test["rmse_threshold"] ** 2,
            )
            rescue += int(good and (not original))
            harm += int(original and (not good))
            accepted_bad += int(accepted and (not good))
            total_passes += len(candidates)
            record = dict(
                benchmark=benchmark,
                scene=scene,
                frag_id0=pair[0],
                frag_id1=pair[1],
                candidates=candidates,
                choice=choice,
                accepted=accepted,
                success=good,
                baseline_success=original,
                compute_seconds=elapsed,
                identity_with_check_seconds=identity_elapsed,
                reused_candidates=reused_count,
            )
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
            if (pair_index + 1) % 100 == 0 or pair_index == 0:
                print(
                    f"{benchmark} {pair_index + 1}/{len(indices)} "
                    f"passes={total_passes / (pair_index + 1):.3f} "
                    f"rescue={rescue} harm={harm}",
                    flush=True,
                )
    summary = _summarize_method("early_exit", stats, gt)
    baseline = _summarize_method("identity", base_stats, gt)
    report = dict(
        benchmark=benchmark,
        checkpoint=Path(checkpoint).name,
        checkpoint_sha256=args.checkpoint_sha256,
        official_complete=len(indices) == official_count,
        evaluated_pairs=len(indices),
        official_pairs=official_count,
        angles=args.angles,
        metric=args.metric,
        fps_n=model.fps_n,
        reused_prefix=Path(args.reuse_prefix).name if args.reuse_prefix else None,
        start_threshold=args.start_threshold,
        rotation_set=args.rotation_set,
        timing_is_cache_assembly=bool(args.reuse_prefix),
        mean_new_forward_passes=new_passes / len(indices),
        threshold=args.threshold,
        collect_all=args.collect_all,
        rr=summary["rr_scene_unweighted"] * 100,
        baseline_rr=baseline["rr_scene_unweighted"] * 100,
        rre_deg=summary["mean_rre_succ_scene_unweighted"],
        rte_m=summary["mean_rte_succ_scene_unweighted"],
        baseline_rre_deg=baseline["mean_rre_succ_scene_unweighted"],
        baseline_rte_m=baseline["mean_rte_succ_scene_unweighted"],
        success=summary["total_success"],
        baseline_success=baseline["total_success"],
        rescue=rescue,
        harm=harm,
        accepted_failures=accepted_bad,
        mean_passes=total_passes / len(indices),
        mean_compute_ms=cuda_ms / len(indices),
        mean_identity_with_check_ms=identity_ms / len(indices),
        wall_seconds=time.perf_counter() - wall_start,
        per_scene=summary["per_scene_rows"],
    )
    (Path(args.save_dir) / (benchmark + "_summary.json")).write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    return report


def _parse_fps_n(value):
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip().lower()
        if text == "all":
            return "all"
        value = int(text)
    else:
        value = int(value)
    if value <= 0:
        raise ValueError(f"--fps-n must be a positive integer or 'all', got {value!r}")
    return value


def main():
    parser = argparse.ArgumentParser(description="Run rigidity-guided TTA for R2.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--save-dir", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument(
        "--fps-n",
        type=_parse_fps_n,
        default=None,
        help="Override FPS anchor count per view (positive integer or 'all').",
    )
    parser.add_argument(
        "--rotation-set",
        choices=["progressive32"],
        default="progressive32",
        help="Fixed progressive XYZ rotation sequence.",
    )
    parser.add_argument(
        "--reuse-prefix",
        help="Reuse cached candidates. Timing includes cache assembly.",
    )
    parser.add_argument(
        "--max-passes",
        type=int,
        default=33,
        help="Maximum number of forward passes including the identity pass.",
    )
    parser.add_argument("--metric", choices=["rmse", "worst"], default="worst")
    parser.add_argument("--threshold", type=float, default=0.015)
    parser.add_argument(
        "--start-threshold",
        type=float,
        default=0.02,
        help="Keep the identity prediction at or below this residual (default 0.02).",
    )
    parser.add_argument("--collect-all", action="store_true")
    parser.add_argument("--max-pairs", type=int)
    args = parser.parse_args()
    if args.start_threshold is None:
        args.start_threshold = args.threshold
    if (
        not np.isfinite([args.threshold, args.start_threshold]).all()
        or not 0 <= args.threshold <= args.start_threshold
    ):
        parser.error("Require finite 0 <= threshold <= start-threshold")
    if args.collect_all and args.reuse_prefix:
        parser.error("collect-all cannot reuse an early-stopped cache")
    if args.rotation_set:
        args.angles = progressive32()
    if args.max_passes is not None:
        if not 1 <= args.max_passes <= len(args.angles):
            parser.error("--max-passes must be between 1 and the number of angles")
        args.angles = args.angles[: args.max_passes]
    assert args.angles[0] in [0, (0, 0, 0)] and args.threshold >= 0
    assert len(set(args.angles)) == len(args.angles), "Duplicate rotation candidates"
    config = load_config(os.path.abspath(args.config), model_cls=R2)
    dataset = get_dataset_type(config)
    if dataset != "3dmatch":
        parser.error(
            f"`python -m r2.tta` only supports 3DMatch/3DLoMatch configs (got {dataset!r}). "
            "For KITTI TTA, run `python evaluate.py --config configs/r2_kitti.py --tta`."
        )
    if args.data_root:
        config["data"]["dataset_root"] = args.data_root
    if args.checkpoint:
        config["test"]["checkpoint"]["path"] = args.checkpoint
    if args.fps_n is not None:
        config["test"]["fps_n_override"] = args.fps_n
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda")
    self_check(device)
    path = checkpoint_path(config["test"])
    args.checkpoint_sha256 = checkpoint_sha256(path)
    model, _ = load_model(path, config, device)
    fps_override = config["test"].get("fps_n_override")
    if fps_override is not None:
        parsed_fps = _parse_fps_n(fps_override)
        model.fps_n = None if parsed_fps == "all" else parsed_fps
    for bc in config["test"]["benchmarks"]:
        configure_runtime(config["runtime"])
        evaluate(model, config, bc, args, device, path)


if __name__ == "__main__":
    main()
