"""Normalization and coordinate prediction layers for R2."""

from __future__ import annotations
import torch
import torch.nn as nn


class PointBatchNorm(nn.Module):

    def __init__(self, embed_channels: int):
        super().__init__()
        self.norm = nn.BatchNorm1d(embed_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x)


def create_linear_block1d(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_channels, out_channels),
        PointBatchNorm(out_channels),
        nn.ReLU(inplace=True),
    )


class ArchetypeHeadSingle(nn.Module):
    """Regress one three-dimensional archetype coordinate per point."""

    def __init__(self, in_channels: int, hidden_dim: int = 128):
        super().__init__()
        self.dec = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 3, bias=False),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(features.device.type, enabled=False):
            return self.dec(features.float())


__all__ = ["ArchetypeHeadSingle", "PointBatchNorm", "create_linear_block1d"]
