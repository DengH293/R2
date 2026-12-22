"""R2 coordinate regression for point cloud registration."""

from __future__ import annotations
import torch
import torch.nn as nn
from .layers import ArchetypeHeadSingle, create_linear_block1d
from r2.ops import farthest_point_sampling, knn_query, metric_voxel_sample
from .sparse_encoder import SparseDownsampleEncoder, SparseEncoding
from .transformer import AlternatingTransformer


class R2(nn.Module):
    """Regress symmetric archetype coordinates from a packed pair of point clouds.

    Set fps_n=None to use all voxelized points during evaluation.
    """

    def __init__(
        self,
        base_channels: int = 512,
        nhead: int = 8,
        dim_feedforward: int = 512,
        transformer_layers: int = 16,
        dropout: float = 0.0,
        dec_hidden_dim: int = 512,
        voxel_size_in: float = 0.00625,
        voxel_coordinate_space: str = "normalized",
        fps_n: int | None = 1500,
        attention_sampling: str = "fps",
        attention_voxel_size: float = 0.05,
        deep_supervision_layers: tuple[int, ...] | list[int] = (4, 8, 12),
        local_backbone: str = "spconv",
    ):
        super().__init__()
        if voxel_coordinate_space not in {"normalized", "metric"}:
            raise ValueError("voxel_coordinate_space must be 'normalized' or 'metric'")
        if attention_sampling not in {"fps", "metric_voxel"}:
            raise ValueError("attention_sampling must be 'fps' or 'metric_voxel'")
        if float(attention_voxel_size) <= 0:
            raise ValueError("attention_voxel_size must be positive")
        if local_backbone != "spconv":
            raise ValueError("Set local_backbone to spconv.")
        deep_supervision_layers = tuple(
            (int(layer) for layer in deep_supervision_layers)
        )
        if tuple(sorted(set(deep_supervision_layers))) != deep_supervision_layers:
            raise ValueError("deep_supervision_layers must be sorted and unique")
        if any(
            (
                layer < 1 or layer >= int(transformer_layers)
                for layer in deep_supervision_layers
            )
        ):
            raise ValueError(
                "deep_supervision_layers must be positive and precede the final Transformer layer"
            )
        self.fps_n = fps_n
        self.voxel_coordinate_space = voxel_coordinate_space
        self.attention_sampling = attention_sampling
        self.attention_voxel_size = float(attention_voxel_size)
        self.deep_supervision_layers = deep_supervision_layers
        self.local_backbone = local_backbone
        self.backbone = nn.Sequential(
            create_linear_block1d(3, 64), create_linear_block1d(64, base_channels // 2)
        )
        self.local_geom = SparseDownsampleEncoder(
            base_channels=base_channels,
            voxel_size_in=voxel_size_in,
            voxel_coordinate_space=voxel_coordinate_space,
        )
        self.proj = nn.Linear(base_channels, base_channels)
        self.center_frame_emb = nn.Embedding(2, base_channels)
        self.transformer = AlternatingTransformer(
            d_model=base_channels,
            nhead=nhead,
            num_layers=transformer_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )
        self.head = ArchetypeHeadSingle(
            in_channels=base_channels, hidden_dim=dec_hidden_dim
        )
        self.deep_supervision_heads = nn.ModuleDict(
            {
                str(layer): ArchetypeHeadSingle(
                    in_channels=base_channels, hidden_dim=dec_hidden_dim
                )
                for layer in self.deep_supervision_layers
            }
        )

    def _add_center_embedding(self, features, center_mask):
        return features + self.center_frame_emb(center_mask.long())

    @staticmethod
    @torch.no_grad()
    def _build_sample_grouping(
        sample_id: torch.Tensor, num_samples: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sample_id = sample_id.to(torch.long)
        num_points = int(sample_id.numel())
        permutation = torch.argsort(sample_id, stable=True)
        inverse = torch.empty_like(permutation)
        inverse[permutation] = torch.arange(
            num_points, device=sample_id.device, dtype=torch.long
        )
        sorted_sample_id = sample_id.index_select(0, permutation)
        counts = sorted_sample_id.bincount(minlength=num_samples)
        offsets = torch.cumsum(counts, dim=0).long()
        return (permutation, inverse, offsets)

    @staticmethod
    @torch.no_grad()
    def _capped_offsets(offsets: torch.Tensor, max_points: int) -> torch.Tensor:
        counts = torch.diff(offsets, prepend=offsets.new_zeros(1))
        return counts.clamp_max(max_points).cumsum(0).long()

    def _sample_points(
        self,
        points: torch.Tensor,
        offsets: torch.Tensor,
        metric_points: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.attention_sampling == "metric_voxel":
            if metric_points is None:
                raise RuntimeError(
                    "metric_points are required for metric-voxel attention sampling"
                )
            sampled_idx, sampled_offsets = metric_voxel_sample(
                metric_points.contiguous(),
                offsets.contiguous(),
                self.attention_voxel_size,
            )
            sampled_idx = sampled_idx.long()
            return (
                points.index_select(0, sampled_idx).contiguous(),
                sampled_idx,
                sampled_offsets.long(),
            )
        if self.fps_n is None:
            sampled_offsets = offsets.clone()
            sampled_idx = torch.arange(
                points.shape[0], device=points.device, dtype=torch.long
            )
            return (points.contiguous(), sampled_idx, sampled_offsets)
        sampled_offsets = self._capped_offsets(offsets, self.fps_n)
        sampled_idx = farthest_point_sampling(
            points.contiguous(), offsets.contiguous(), sampled_offsets.contiguous()
        ).long()
        return (
            points.index_select(0, sampled_idx).contiguous(),
            sampled_idx,
            sampled_offsets,
        )

    def _assign_sparse_features(
        self,
        encoding: SparseEncoding,
        sampled_points: torch.Tensor,
        sampled_offsets: torch.Tensor,
    ) -> torch.Tensor:
        nearest, _ = knn_query(
            1,
            encoding.points.contiguous(),
            encoding.offsets.contiguous(),
            sampled_points.contiguous(),
            sampled_offsets.contiguous(),
        )
        nearest = nearest[:, 0].long()
        return encoding.features.index_select(0, nearest)

    def forward(
        self,
        P_all: torch.Tensor,
        offset_view: torch.Tensor,
        offset_sample: torch.Tensor,
        center_flag: torch.Tensor,
        sample_id: torch.Tensor,
        scale: torch.Tensor,
        voxel_size_in: float | None = None,
        return_deep_supervision_predictions: bool = False,
    ) -> dict[str, object]:
        device = P_all.device
        offset_view = offset_view.to(device=device, dtype=torch.long)
        sample_id = sample_id.to(device=device, dtype=torch.long)
        metric_points = None
        if (
            self.voxel_coordinate_space == "metric"
            or self.attention_sampling == "metric_voxel"
        ):
            metric_points = (
                P_all * scale.to(device=device).index_select(0, sample_id)[:, None]
            ).contiguous()
        geometry_points = P_all
        if self.voxel_coordinate_space == "metric":
            geometry_points = metric_points
        sparse_encoding = self.local_geom(
            geometry_points,
            offset_view,
            point_features=P_all,
            voxel_size_in=voxel_size_in,
        )
        sampled_points, sampled_idx, sampled_offsets = self._sample_points(
            P_all, offset_view, metric_points
        )
        sparse_features = self._assign_sparse_features(
            sparse_encoding,
            geometry_points.index_select(0, sampled_idx).contiguous(),
            sampled_offsets,
        )
        sampled_sample_id = sample_id.index_select(0, sampled_idx)
        permutation, inverse, sampled_sample_offsets = self._build_sample_grouping(
            sampled_sample_id, int(offset_sample.numel())
        )
        coordinate_embedding = self.backbone(
            P_all.index_select(0, sampled_idx).contiguous()
        )
        features = self.proj(torch.cat([sparse_features, coordinate_embedding], dim=-1))
        sampled_center = center_flag.index_select(0, sampled_idx) > 0
        features = self._add_center_embedding(features, sampled_center)
        capture_layers = (
            self.deep_supervision_layers
            if self.training or return_deep_supervision_predictions
            else None
        )
        transformer_output = self.transformer(
            features,
            sampled_offsets,
            sampled_sample_offsets,
            permutation,
            inverse,
            capture_layers=capture_layers,
        )
        stage_features = None
        if capture_layers:
            features, stage_features = transformer_output
        else:
            features = transformer_output
        prediction = self.head(features)
        output = {
            "pred_all": prediction,
            "P_ds": sampled_points,
            "idx_ds": sampled_idx,
            "offset_view_ds": sampled_offsets,
            "offset_sample_ds": sampled_sample_offsets,
        }
        if stage_features is not None:
            output["deep_supervision_pred_all"] = {
                layer: self.deep_supervision_heads[str(layer)](stage_features[layer])
                for layer in self.deep_supervision_layers
            }
        return output


__all__ = ["R2"]
