"""Sparse-convolution geometry encoder used by R2."""

from __future__ import annotations
from dataclasses import dataclass
import torch
import torch.nn as nn
import spconv.pytorch as spconv
from r2.ops import knn_query, metric_voxel_coordinates, offset2batch


@dataclass(frozen=True)
class SparseEncoding:
    """Voxel features and their representative input points."""

    features: torch.Tensor
    points: torch.Tensor
    offsets: torch.Tensor


def _voxel_coordinates(
    points: torch.Tensor, offsets: torch.Tensor, voxel_size: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build spconv ``(batch, z, y, x)`` coordinates per view."""
    num_views = int(offsets.numel())
    batch = offset2batch(offsets).to(torch.int32)
    batch_long = batch.to(torch.long)
    point_min = torch.full(
        (num_views, 3), 1000000000.0, device=points.device, dtype=points.dtype
    )
    point_min.scatter_reduce_(
        0, batch_long[:, None].expand(-1, 3), points, reduce="amin", include_self=True
    )
    shifted = points - point_min.index_select(0, batch_long)
    xyz = torch.floor(shifted / float(voxel_size)).to(torch.int32)
    coordinates = torch.stack(
        [batch, xyz[:, 2], xyz[:, 1], xyz[:, 0]], dim=1
    ).contiguous()
    return (coordinates, point_min)


def _ravel_coordinates(coords: torch.Tensor) -> torch.Tensor:
    """Create a sortable key for ``(batch, z, y, x)`` coordinates."""
    values = coords.to(torch.int64)
    batch, z, y, x = values.unbind(dim=1)
    z_max, y_max, x_max = values[:, 1:].max(dim=0).values
    return ((batch * (z_max + 1) + z) * (y_max + 1) + y) * (x_max + 1) + x


class SparseBNReLU(spconv.SparseModule):

    def __init__(self, channels: int):
        super().__init__()
        self.bn = nn.BatchNorm1d(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: spconv.SparseConvTensor) -> spconv.SparseConvTensor:
        return x.replace_feature(self.act(self.bn(x.features)))


class SparseResBlock(spconv.SparseModule):

    def __init__(self, channels: int, indice_key: str):
        super().__init__()
        self.conv1 = spconv.SubMConv3d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            bias=False,
            indice_key=indice_key,
        )
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = spconv.SubMConv3d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            bias=False,
            indice_key=indice_key,
        )
        self.bn2 = nn.BatchNorm1d(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: spconv.SparseConvTensor) -> spconv.SparseConvTensor:
        identity = x.features
        out = self.conv1(x)
        out = out.replace_feature(self.act(self.bn1(out.features)))
        out = self.conv2(out)
        return out.replace_feature(self.act(self.bn2(out.features) + identity))


class SparseDownsampleEncoder(nn.Module):
    """Extract sparse voxel features and representative points for each view."""

    def __init__(
        self, base_channels: int, voxel_size_in: float, voxel_coordinate_space: str
    ):
        super().__init__()
        self.voxel_size_in = float(voxel_size_in)
        self.voxel_coordinate_space = voxel_coordinate_space
        self.k_knn = 64
        self.stride_total = 8
        channels = (32, 64, 128, base_channels // 2)
        strides = (2, 2, 2)
        stem_channels = channels[0]
        self.stem = nn.Sequential(
            nn.Linear(3, stem_channels),
            nn.ReLU(inplace=True),
            nn.Linear(stem_channels, stem_channels),
            nn.ReLU(inplace=True),
        )
        layers: list[nn.Module] = []
        for block_index in range(2):
            layers.append(
                SparseResBlock(stem_channels, indice_key=f"stage0_res{block_index}")
            )
        for stage_index, stride in enumerate(strides):
            in_dim = channels[stage_index]
            out_dim = channels[stage_index + 1]
            layers.extend(
                [
                    spconv.SparseConv3d(
                        in_dim,
                        out_dim,
                        kernel_size=3,
                        stride=stride,
                        padding=1,
                        bias=False,
                        indice_key=f"down{stage_index}",
                    ),
                    SparseBNReLU(out_dim),
                ]
            )
            for block_index in range(2):
                layers.append(
                    SparseResBlock(
                        out_dim, indice_key=f"stage{stage_index + 1}_res{block_index}"
                    )
                )
        self.net = spconv.SparseSequential(*layers)

    @staticmethod
    @torch.inference_mode()
    def _offsets_from_coordinates(
        coordinates: torch.Tensor, num_views: int
    ) -> torch.Tensor:
        counts = torch.bincount(coordinates[:, 0].to(torch.long), minlength=num_views)
        return torch.cumsum(counts, dim=0).long()

    def forward(
        self,
        points: torch.Tensor,
        offsets: torch.Tensor,
        point_features: torch.Tensor,
        voxel_size_in: float | None = None,
    ) -> SparseEncoding:
        num_views = int(offsets.numel())
        active_voxel_size = (
            self.voxel_size_in if voxel_size_in is None else float(voxel_size_in)
        )
        if active_voxel_size <= 0:
            raise ValueError("voxel_size_in must be positive")
        coordinate_fn = (
            metric_voxel_coordinates
            if self.voxel_coordinate_space == "metric"
            else _voxel_coordinates
        )
        coordinates, point_min = coordinate_fn(points, offsets, active_voxel_size)
        features = self.stem(point_features).contiguous()
        spatial_shape = (coordinates[:, 1:].max(dim=0).values + 1).tolist()
        sparse = spconv.SparseConvTensor(
            features=features,
            indices=coordinates,
            spatial_shape=spatial_shape,
            batch_size=num_views,
        )
        if self.training:
            encoded = self.net(sparse)
        else:
            sparse = sparse.replace_feature(sparse.features.float())
            with torch.amp.autocast(
                device_type=sparse.features.device.type, enabled=False
            ):
                encoded = self.net(sparse)
        output_coords = encoded.indices
        output_features = encoded.features.contiguous()
        order = torch.argsort(_ravel_coordinates(output_coords), stable=True)
        output_coords = output_coords.index_select(0, order)
        output_features = output_features.index_select(0, order)
        output_offsets = self._offsets_from_coordinates(output_coords, num_views)
        voxel_size_out = active_voxel_size * float(self.stride_total)
        batch = output_coords[:, 0].to(torch.long)
        xyz = output_coords[:, 1:].to(dtype=points.dtype)[:, [2, 1, 0]]
        centers = (
            point_min.index_select(0, batch) + (xyz + 0.5) * voxel_size_out
        ).contiguous()
        nearest, _ = knn_query(
            1,
            points.contiguous(),
            offsets.contiguous(),
            centers,
            output_offsets.contiguous(),
        )
        representative_idx = nearest[:, 0].to(torch.long).clamp(min=0)
        representative_points = points.index_select(0, representative_idx).contiguous()
        return SparseEncoding(
            features=output_features,
            points=representative_points,
            offsets=output_offsets,
        )


__all__ = ["SparseDownsampleEncoder", "SparseEncoding"]
