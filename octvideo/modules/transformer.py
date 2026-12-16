from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

from octvideo.modules.attention import (
    AttentionMode,
    build_sparse_video_attention,
)
from octvideo.modules.norm import LayerNormFP32
from octvideo.representations.sparse_video import SparseVideoInputMeta


class FeedForwardNet(nn.Module):

    def __init__(self, channels: int, mlp_ratio: float = 4.0):
        super().__init__()
        hidden = int(channels * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class DropPath(nn.Module):
    """Stochastic depth for sparse-video residual branches."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        if not 0.0 <= float(drop_prob) < 1.0:
            raise ValueError(f"drop_prob must be in [0, 1), got {drop_prob}.")
        self.drop_prob = float(drop_prob)

    def forward(
        self,
        x: torch.Tensor,
        meta: SparseVideoInputMeta | None = None,
    ) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training or x.numel() == 0:
            return x

        keep_prob = 1.0 - self.drop_prob
        if meta is not None and meta.batch_id.numel() == x.shape[0]:
            bsz = int(meta.batch_n_token.shape[0])
            mask = x.new_empty((bsz, 1)).bernoulli_(keep_prob).div_(keep_prob)
            return x * mask[meta.batch_id[:, 0].long()]

        shape = (x.shape[0], ) + (1, ) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep_prob).div_(keep_prob)
        return x * mask


class SparseVideoTransformerBlock(nn.Module):
    """Pre-LN transformer block aligned with trellis2 ``SparseTransformerBlock`` (non-modulated)."""

    def __init__(self,
                 channels: int,
                 patch_size: int,
                 num_heads: int,
                 mlp_ratio: float = 4.0,
                 attn_mode: AttentionMode = 'patch',
                 use_checkpoint: bool = False,
                 use_rope: bool = False,
                 rope_freq: Tuple[float, float] = (1.0, 10000.0),
                 qk_rms_norm: bool = False,
                 qkv_bias: bool = True,
                 attn_drop: float = 0.0,
                 proj_drop: float = 0.0,
                 ln_affine: bool = True,
                 drop_path: float = 0.0):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.norm1 = LayerNormFP32(channels,
                                   elementwise_affine=ln_affine,
                                   eps=1e-06)
        self.norm2 = LayerNormFP32(channels,
                                   elementwise_affine=ln_affine,
                                   eps=1e-06)
        self.attn = build_sparse_video_attention(dim=channels,
                                                 patch_size=patch_size,
                                                 num_heads=num_heads,
                                                 qkv_bias=qkv_bias,
                                                 attn_drop=attn_drop,
                                                 proj_drop=proj_drop,
                                                 attn_mode=attn_mode,
                                                 use_rope=use_rope,
                                                 rope_freq=rope_freq,
                                                 qk_rms_norm=qk_rms_norm)
        self.mlp = FeedForwardNet(channels, mlp_ratio=mlp_ratio)
        self.drop_path = DropPath(
            drop_path) if drop_path > 0.0 else nn.Identity()

    def _drop_residual(self, x: torch.Tensor,
                       meta: SparseVideoInputMeta) -> torch.Tensor:
        if isinstance(self.drop_path, DropPath):
            return self.drop_path(x, meta)
        return self.drop_path(x)

    def _forward(
        self,
        x: torch.Tensor,
        meta: SparseVideoInputMeta,
        rope_phases: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.norm1(x)
        h = self.attn(h, meta, rope_phases=rope_phases)
        x = x + self._drop_residual(h, meta)
        h = self.norm2(x)
        h = self.mlp(h)
        x = x + self._drop_residual(h, meta)
        return x

    def forward(
        self,
        x: torch.Tensor,
        meta: SparseVideoInputMeta,
        rope_phases: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.use_checkpoint:
            return torch.utils.checkpoint.checkpoint(self._forward,
                                                     x,
                                                     meta,
                                                     rope_phases,
                                                     use_reentrant=False)
        return self._forward(x, meta, rope_phases)
