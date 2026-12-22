"""Coordinate-regression and cross-view angular geometric coupling losses."""

from __future__ import annotations

from typing import Mapping, Optional

import torch
import torch.nn.functional as F

from r2.ops import knn_query


def _deadzone_sq(residual: torch.Tensor, res_tol: float) -> torch.Tensor:
    if res_tol is None or float(res_tol) <= 0:
        return residual.pow(2)
    return F.relu(residual.abs() - float(res_tol)).pow(2)


def cross_view_angle_loss(
    target: torch.Tensor,
    prediction: torch.Tensor,
    knn_index: torch.Tensor,
    is_target: torch.Tensor,
    radius: Optional[float] = None,
    eps: float = 1e-12,
    min_edge_len: float = 0.05,
    res_tol: float = 0.001,
) -> torch.Tensor:
    """Cross-view angular geometric coupling loss (L_coup)."""
    index = knn_index.long()
    valid = index >= 0
    safe_index = index.clamp_min(0)
    cross = is_target[:, None] != is_target[safe_index]
    target_neighbor = target[safe_index]
    target_length = torch.linalg.norm(target[:, None, :] - target_neighbor, dim=-1)
    mask = valid & cross
    if radius is not None and float(radius) > 0:
        mask &= target_length < float(radius)
    if min_edge_len is not None and float(min_edge_len) > 0:
        mask &= target_length >= float(min_edge_len)
    num_points, k = index.shape
    if k < 2:
        return torch.zeros((), device=target.device, dtype=target.dtype)
    random_score = torch.rand(
        (num_points, k), device=target.device, dtype=target.dtype
    ).masked_fill(~mask, -1.0)
    top_two = torch.topk(random_score, k=2, dim=1).indices
    first_column, second_column = (top_two[:, 0], top_two[:, 1])
    row = torch.arange(num_points, device=target.device)
    picked = mask[row, first_column] & mask[row, second_column]
    if not picked.any():
        return torch.zeros((), device=target.device, dtype=target.dtype)
    first = safe_index[row, first_column]
    second = safe_index[row, second_column]
    target_first = target[first] - target[row]
    target_second = target[second] - target[row]
    prediction_first = prediction[first] - prediction[row]
    prediction_second = prediction[second] - prediction[row]
    first_length = torch.linalg.norm(target_first, dim=-1)
    second_length = torch.linalg.norm(target_second, dim=-1)
    if min_edge_len is not None and float(min_edge_len) > 0:
        picked &= (first_length >= float(min_edge_len)) & (
            second_length >= float(min_edge_len)
        )
        if not picked.any():
            return torch.zeros((), device=target.device, dtype=target.dtype)
    target_cosine = (target_first * target_second).sum(-1) / (
        torch.linalg.norm(target_first, dim=-1)
        * torch.linalg.norm(target_second, dim=-1)
        + eps
    )
    prediction_cosine = (prediction_first * prediction_second).sum(-1) / (
        torch.linalg.norm(prediction_first, dim=-1)
        * torch.linalg.norm(prediction_second, dim=-1)
        + eps
    )
    loss = _deadzone_sq(target_cosine - prediction_cosine, res_tol)
    return loss[picked].mean()


@torch.no_grad()
def packed_coordinate_knn(
    points: torch.Tensor, offsets: torch.Tensor, k: int
) -> torch.Tensor:
    """Build a packed KNN graph without crossing sample boundaries."""
    k = int(k)
    if k < 1:
        raise ValueError("k must be positive")
    counts = torch.diff(offsets, prepend=offsets.new_zeros(1))
    if counts.numel() == 0 or int(counts.min().item()) < 1:
        raise ValueError("Every packed sample must contain at least one point")
    effective_k = min(k, int(counts.min().item()))
    indices, _ = knn_query(
        effective_k,
        points.contiguous(),
        offsets.contiguous(),
        points.contiguous(),
        offsets.contiguous(),
    )
    return indices.long()


def deep_supervision_stage_coordinate_losses(
    prediction: torch.Tensor,
    target: torch.Tensor,
    offset_sample: torch.Tensor,
    view_id: torch.Tensor,
    config: Mapping[str, object],
    union_knn: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """MSE (L_reg) and cross-view angular coupling (L_coup) for one prediction stage."""
    prediction = prediction.float()
    target = target.float()
    mse = F.mse_loss(prediction, target, reduction="mean")
    union_angle = torch.zeros((), device=target.device, dtype=torch.float32)
    angle_weight = float(config["lambda_union_angle"])
    if angle_weight != 0.0:
        if union_knn is None:
            union_knn = packed_coordinate_knn(
                target, offset_sample, int(config["union_k"])
            )
        is_target = (view_id == 1).long()
        radius = float(config["union_radius"])
        radius = None if radius <= 0 else radius
        min_edge_len = float(config.get("union_min_edge", 0.05))
        res_tol = float(config.get("union_angle_tol", 0.001))
        union_angle = cross_view_angle_loss(
            target,
            prediction,
            union_knn.long(),
            is_target,
            radius=radius,
            min_edge_len=min_edge_len,
            res_tol=res_tol,
        )
    total = float(config["lambda_mse"]) * mse + angle_weight * union_angle
    return {"total": total, "mse": mse, "u_angle": union_angle}


def coordinate_regression_losses(
    prediction: torch.Tensor,
    target: torch.Tensor,
    offset_sample: torch.Tensor,
    view_id: torch.Tensor,
    config: Mapping[str, object],
    union_knn: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Final-head L_reg + L_coup objective; same formulation as auxiliary heads."""
    return deep_supervision_stage_coordinate_losses(
        prediction, target, offset_sample, view_id, config, union_knn=union_knn
    )


def build_stage_supervision_targets(
    target: torch.Tensor, num_stages: int
) -> list[torch.Tensor]:
    """All auxiliary heads regress the same exact canonical target."""
    exact = target.detach().float()
    return [exact for _ in range(num_stages)]
