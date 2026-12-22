"""Thin wrappers around the pointops CUDA kernels used by R2."""

from __future__ import annotations
import torch
from torch.autograd import Function
from torch_scatter import segment_min_csr
from pointops._C import farthest_point_sampling_cuda, knn_query_cuda


@torch.inference_mode()
def offset2bincount(offset: torch.Tensor) -> torch.Tensor:
    """Convert cumulative group offsets to group sizes."""
    return torch.diff(
        offset, prepend=torch.tensor([0], device=offset.device, dtype=offset.dtype)
    )


@torch.inference_mode()
def offset2batch(offset: torch.Tensor) -> torch.Tensor:
    """Expand cumulative group offsets into a per-point group index."""
    counts = offset2bincount(offset)
    return torch.arange(
        len(counts), device=offset.device, dtype=torch.long
    ).repeat_interleave(counts)


@torch.inference_mode()
def metric_voxel_coordinates(
    points: torch.Tensor, offset: torch.Tensor, voxel_size: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize metric points on a shared lattice and shift each view to index zero."""
    batch = offset2batch(offset)
    xyz_global = torch.floor(points / float(voxel_size)).to(torch.int64)
    grid_min = torch.full(
        (len(offset), 3),
        torch.iinfo(torch.int64).max,
        device=points.device,
        dtype=torch.int64,
    )
    grid_min.scatter_reduce_(
        0, batch[:, None].expand(-1, 3), xyz_global, reduce="amin", include_self=True
    )
    xyz = xyz_global - grid_min.index_select(0, batch)
    coordinates = (
        torch.stack([batch, xyz[:, 2], xyz[:, 1], xyz[:, 0]], dim=1)
        .to(torch.int32)
        .contiguous()
    )
    origins = grid_min.to(points.dtype) * float(voxel_size)
    return (coordinates, origins)


def _coordinate_keys(coordinates: torch.Tensor) -> torch.Tensor:
    values = coordinates.to(torch.int64)
    batch, z, y, x = values.unbind(dim=1)
    z_size, y_size, x_size = values[:, 1:].max(dim=0).values + 1
    return ((batch * z_size + z) * y_size + y) * x_size + x


@torch.inference_mode()
def metric_voxel_sample(
    points: torch.Tensor, offset: torch.Tensor, voxel_size: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select one input point per fixed metric voxel for every packed view."""
    coordinates, origins = metric_voxel_coordinates(points, offset, voxel_size)
    keys = _coordinate_keys(coordinates)
    order = torch.argsort(keys, stable=True)
    _, counts = torch.unique_consecutive(
        keys.index_select(0, order), return_counts=True
    )
    pointers = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
    batch = coordinates[:, 0].long()
    local = points - origins.index_select(0, batch)
    residual = torch.remainder(local, float(voxel_size)).square().sum(1)
    _, selected_in_order = segment_min_csr(residual.index_select(0, order), pointers)
    selected = order.index_select(0, selected_in_order).long()
    selected_batch = batch.index_select(0, selected)
    selected_order = torch.argsort(selected_batch, stable=True)
    selected = selected.index_select(0, selected_order)
    selected_batch = selected_batch.index_select(0, selected_order)
    new_offset = selected_batch.bincount(minlength=len(offset)).cumsum(0).long()
    return (selected.contiguous(), new_offset.contiguous())


class _KNNQuery(Function):

    @staticmethod
    def forward(
        ctx,
        nsample: int,
        xyz: torch.Tensor,
        offset: torch.Tensor,
        new_xyz: torch.Tensor | None = None,
        new_offset: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if new_xyz is None or new_offset is None:
            new_xyz = xyz
            new_offset = offset
        num_queries = int(new_xyz.shape[0])
        idx = torch.zeros((num_queries, nsample), device=xyz.device, dtype=torch.int32)
        dist2 = torch.zeros(
            (num_queries, nsample), device=xyz.device, dtype=torch.float32
        )
        knn_query_cuda(
            num_queries,
            nsample,
            xyz,
            new_xyz,
            offset.int(),
            new_offset.int(),
            idx,
            dist2,
        )
        return (idx, torch.sqrt(dist2))


def knn_query(
    nsample: int,
    xyz: torch.Tensor,
    offset: torch.Tensor,
    new_xyz: torch.Tensor | None = None,
    new_offset: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run within-group CUDA KNN and return indices plus Euclidean distances."""
    return _KNNQuery.apply(nsample, xyz, offset, new_xyz, new_offset)


class _FarthestPointSampling(Function):

    @staticmethod
    def forward(
        ctx, xyz: torch.Tensor, offset: torch.Tensor, new_offset: torch.Tensor
    ) -> torch.Tensor:
        num_points = int(xyz.shape[0])
        num_groups = int(offset.shape[0])
        max_points = offset2bincount(offset).max()
        sampled_idx = torch.zeros(
            int(new_offset[num_groups - 1].item()), dtype=torch.int32, device=xyz.device
        )
        workspace = (
            torch.ones(num_points, dtype=torch.float32, device=xyz.device)
            * 10000000000.0
        )
        farthest_point_sampling_cuda(
            num_groups,
            max_points,
            xyz,
            offset.int(),
            new_offset.int(),
            workspace,
            sampled_idx,
        )
        return sampled_idx


farthest_point_sampling = _FarthestPointSampling.apply
__all__ = [
    "farthest_point_sampling",
    "knn_query",
    "metric_voxel_coordinates",
    "metric_voxel_sample",
    "offset2batch",
    "offset2bincount",
]
