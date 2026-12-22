"""Variable-length local/global FlashAttention stack for R2."""

from __future__ import annotations
import torch
import torch.nn as nn
from torch import Tensor
from flash_attn import flash_attn_varlen_qkvpacked_func


class LayerScale(nn.Module):

    def __init__(self, dim: int, init_value: float = 0.01):
        super().__init__()
        self.gamma = nn.Parameter(init_value * torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        return x * self.gamma


class Mlp(nn.Module):

    def __init__(self, channels: int, hidden_channels: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(channels, hidden_channels)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_channels, channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        x = self.drop(self.act(self.fc1(x)))
        return self.drop(self.fc2(x))


_SequenceLayout = tuple[Tensor, int]


def _offset_to_cu_seqlens(offset: Tensor) -> _SequenceLayout:
    lengths = torch.diff(
        torch.cat([torch.zeros(1, dtype=offset.dtype, device=offset.device), offset])
    ).to(torch.int32)
    cumulative = torch.zeros(
        lengths.numel() + 1, dtype=torch.int32, device=offset.device
    )
    cumulative[1:] = torch.cumsum(lengths, dim=0)
    return (cumulative, int(lengths.max().item()))


class FlashMHAVarLen(nn.Module):
    """Packed variable-length self-attention."""

    def __init__(self, d_model: int, nhead: int, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout = float(dropout)
        self.W_qkv = nn.Linear(d_model, 3 * d_model, bias=True)
        self.W_out = nn.Linear(d_model, d_model, bias=True)
        self.q_norm = nn.LayerNorm(self.head_dim, eps=1e-06)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=1e-06)

    def forward(self, x: Tensor, offset: Tensor | _SequenceLayout) -> Tensor:
        num_tokens, channels = x.shape
        # Avoid in-place slice updates and preserve the projection dtype before packing.
        q, k, v = self.W_qkv(x).view(num_tokens, 3, self.nhead, self.head_dim).unbind(1)
        qkv = torch.stack(
            (self.q_norm(q).to(v.dtype), self.k_norm(k).to(v.dtype), v), dim=1
        )
        cumulative, max_length = (
            offset if isinstance(offset, tuple) else _offset_to_cu_seqlens(offset)
        )
        qkv = qkv.to(
            torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        )
        output = flash_attn_varlen_qkvpacked_func(
            qkv,
            cumulative,
            max_seqlen=max_length,
            dropout_p=self.dropout if self.training else 0.0,
            softmax_scale=None,
            causal=False,
        )
        output = output.reshape(num_tokens, channels).contiguous().to(x.dtype)
        return self.W_out(output)


class TransformerBlock(nn.Module):
    """One view-local attention block followed by sample-global attention."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 256,
        dropout: float = 0.0,
        layer_scale_init: float = 0.01,
    ):
        super().__init__()
        self.local_attn = FlashMHAVarLen(d_model, nhead, dropout)
        self.local_norm1 = nn.LayerNorm(d_model, eps=1e-06)
        self.local_ls1 = LayerScale(d_model, layer_scale_init)
        self.local_ffn = Mlp(d_model, dim_feedforward, dropout)
        self.local_norm2 = nn.LayerNorm(d_model, eps=1e-06)
        self.local_ls2 = LayerScale(d_model, layer_scale_init)
        self.local_drop = nn.Dropout(dropout)
        self.global_attn = FlashMHAVarLen(d_model, nhead, dropout)
        self.global_norm1 = nn.LayerNorm(d_model, eps=1e-06)
        self.global_ls1 = LayerScale(d_model, layer_scale_init)
        self.global_ffn = Mlp(d_model, dim_feedforward, dropout)
        self.global_norm2 = nn.LayerNorm(d_model, eps=1e-06)
        self.global_ls2 = LayerScale(d_model, layer_scale_init)
        self.global_drop = nn.Dropout(dropout)

    @staticmethod
    def _cast_for_flash(x: torch.Tensor) -> torch.Tensor:
        if x.dtype in (torch.float16, torch.bfloat16):
            return x
        if x.is_cuda and torch.cuda.is_bf16_supported():
            return x.to(torch.bfloat16)
        return x.to(torch.float16)

    def forward(
        self,
        x: torch.Tensor,
        offset_view: Tensor | _SequenceLayout,
        offset_sample: Tensor | _SequenceLayout,
        perm_sample: Tensor | None,
        inv_perm_sample: Tensor | None,
    ) -> torch.Tensor:
        attended = self.local_attn(
            self._cast_for_flash(self.local_norm1(x)), offset_view
        ).to(x.dtype)
        x = x + self.local_drop(self.local_ls1(attended))
        x = x + self.local_drop(self.local_ls2(self.local_ffn(self.local_norm2(x))))
        if perm_sample is not None:
            x = x.index_select(0, perm_sample)
        attended = self.global_attn(
            self._cast_for_flash(self.global_norm1(x)), offset_sample
        ).to(x.dtype)
        x = x + self.global_drop(self.global_ls1(attended))
        x = x + self.global_drop(self.global_ls2(self.global_ffn(self.global_norm2(x))))
        if inv_perm_sample is not None:
            x = x.index_select(0, inv_perm_sample)
        return x


class AlternatingTransformer(nn.Module):

    def __init__(
        self,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        offset_view: torch.Tensor,
        offset_sample: torch.Tensor,
        perm_sample: torch.Tensor,
        inv_perm_sample: torch.Tensor,
        capture_layers: tuple[int, ...] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[int, torch.Tensor]]:
        requested = None if capture_layers is None else frozenset(capture_layers)
        captured = {}
        # All layers see the same packed tokens within this forward pass.
        view_layout = _offset_to_cu_seqlens(offset_view)
        sample_layout = _offset_to_cu_seqlens(offset_sample)
        identity = torch.arange(x.shape[0], device=x.device)
        if torch.equal(perm_sample, identity) and torch.equal(inv_perm_sample, identity):
            perm_sample = inv_perm_sample = None
        for layer_number, block in enumerate(self.layers, start=1):
            x = block(x, view_layout, sample_layout, perm_sample, inv_perm_sample)
            if requested is not None and layer_number in requested:
                captured[layer_number] = x
        if requested is None:
            return x
        missing = requested.difference(captured)
        if missing:
            raise ValueError(
                f"Requested Transformer layers do not exist: {sorted(missing)}"
            )
        return (x, captured)


__all__ = ["AlternatingTransformer"]
