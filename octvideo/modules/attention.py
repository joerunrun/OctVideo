from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from octvideo.modules.attention_patch import (
    patch_chunked_varlen_self_attention, )
from octvideo.representations.sparse_video import SparseVideoInputMeta

AttentionMode = Literal["patch"]

__all__ = [
    "AttentionMode",
    "PatchSparseVideoAttention",
    "build_sparse_video_attention",
    "MultiHeadRMSNorm",
    "PackedRotaryPositionEmbedder",
]


class MultiHeadRMSNorm(nn.Module):
    """Dense equivalent of trellis2 SparseMultiHeadRMSNorm on ``(N, H, D)``."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(heads, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_dtype = x.dtype
        x = x.float()
        x = F.normalize(x, dim=-1) * self.gamma * self.scale
        return x.to(x_dtype)


class PackedRotaryPositionEmbedder(nn.Module):
    """Packed 3D RoPE phase layout for integer ``(t, h, w)`` coordinates."""

    def __init__(
            self,
            head_dim: int,
            rope_freq: Tuple[float, float] = (1.0, 10000.0),
    ):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("Head dim must be divisible by 2")
        self.head_dim = head_dim
        self.dim = 3
        self.rope_freq = rope_freq
        self.freq_dim = max(head_dim // 2 // self.dim, 1)
        freqs = torch.arange(self.freq_dim, dtype=torch.float32) / float(
            self.freq_dim)
        self.register_buffer(
            "_freqs_base",
            rope_freq[0] / (rope_freq[1]**freqs),
            persistent=False,
        )

    def _get_phases(self, indices: torch.Tensor) -> torch.Tensor:
        freqs = self._freqs_base.to(indices.device)
        phases = torch.outer(indices, freqs)
        return torch.polar(torch.ones_like(phases), phases)

    @staticmethod
    def apply_rotary_embedding(x: torch.Tensor,
                               phases: torch.Tensor) -> torch.Tensor:
        x_complex = torch.view_as_complex(x.float().reshape(
            *x.shape[:-1], -1, 2))
        x_rotated = x_complex * phases.unsqueeze(-2)
        return torch.view_as_real(x_rotated).reshape(*x_rotated.shape[:-1],
                                                     -1).to(x.dtype)

    def forward_phases(self, coord_hwt: torch.LongTensor) -> torch.Tensor:
        if coord_hwt.ndim != 2 or coord_hwt.shape[1] != 3:
            raise ValueError(
                f"coord_hwt must be (N, 3) for 3D RoPE, got shape={tuple(coord_hwt.shape)}."
            )
        coords = coord_hwt.to(dtype=torch.float32)
        phases = self._get_phases(coords.reshape(-1)).reshape(
            coords.shape[0], -1)
        need = self.head_dim // 2
        if phases.shape[-1] > need:
            phases = phases[..., :need]
        elif phases.shape[-1] < need:
            padn = need - phases.shape[-1]
            phases = torch.cat(
                [
                    phases,
                    torch.polar(
                        torch.ones(
                            *phases.shape[:-1], padn, device=phases.device),
                        torch.zeros(
                            *phases.shape[:-1], padn, device=phases.device),
                    ),
                ],
                dim=-1,
            )
        return phases


def _require_coord_meta(meta: SparseVideoInputMeta) -> None:
    if meta.coord_hwt.numel() == 0:
        return
    if meta.coord_hwt.dtype != torch.long:
        raise ValueError("meta.coord_hwt must be torch.long.")
    if meta.coord_hwt.ndim != 2 or meta.coord_hwt.shape[1] != 3:
        raise ValueError("meta.coord_hwt must be (N, 3).")


class _SparseVideoAttentionBase(nn.Module, ABC):
    """QKV projection and RoPE for packed patch attention."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        qkv_bias: bool = True,
        qk_scale: Optional[float] = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        use_rope: bool = False,
        rope_freq: Tuple[float, float] = (1.0, 10000.0),
        qk_rms_norm: bool = False,
    ) -> None:
        super().__init__()
        if num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {num_heads}.")
        if dim % num_heads != 0:
            raise ValueError(
                f"dim must be divisible by num_heads, got dim={dim}, num_heads={num_heads}."
            )

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = qk_scale or (self.head_dim**-0.5)
        self.use_rope = use_rope
        self.qk_rms_norm = qk_rms_norm

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(
            proj_drop) if proj_drop > 0 else nn.Identity()

        if qk_rms_norm:
            self.q_rms_norm = MultiHeadRMSNorm(self.head_dim, num_heads)
            self.k_rms_norm = MultiHeadRMSNorm(self.head_dim, num_heads)
        else:
            self.q_rms_norm = None
            self.k_rms_norm = None

        if use_rope:
            self.rope = PackedRotaryPositionEmbedder(self.head_dim,
                                                     rope_freq=rope_freq)
        else:
            self.rope = None

    @property
    def requires_coord_meta(self) -> bool:
        return self.use_rope

    def _prepare_qkv(
        self,
        data: torch.Tensor,
        meta: SparseVideoInputMeta,
        rope_phases: torch.Tensor | None = None,
    ) -> torch.Tensor:
        qkv = self.qkv(data).reshape(-1, 3, self.num_heads, self.head_dim)

        if not (self.qk_rms_norm or self.use_rope):
            return qkv

        q, k, v = qkv.unbind(dim=1)
        if self.q_rms_norm is not None:
            q = self.q_rms_norm(q)
            k = self.k_rms_norm(k)
        if self.rope is not None:
            phases = (rope_phases if rope_phases is not None else
                      self.rope.forward_phases(meta.coord_hwt))
            q = PackedRotaryPositionEmbedder.apply_rotary_embedding(q, phases)
            k = PackedRotaryPositionEmbedder.apply_rotary_embedding(k, phases)
        return torch.stack([q, k, v], dim=1)

    @abstractmethod
    def _apply_attention(
        self,
        qkv: torch.Tensor,
        meta: SparseVideoInputMeta,
        device: torch.device,
    ) -> torch.Tensor:
        raise NotImplementedError

    def forward(
        self,
        data: torch.Tensor,
        meta: SparseVideoInputMeta,
        rope_phases: torch.Tensor | None = None,
    ) -> torch.Tensor:
        data = data.view(-1, self.dim)
        if data.shape[0] == 0:
            return data

        if int(meta.batch_n_token.sum().item()) != data.shape[0]:
            raise ValueError(
                "sum(meta.batch_n_token) must match number of input tokens "
                f"({int(meta.batch_n_token.sum().item())} != {data.shape[0]})."
            )

        if self.requires_coord_meta:
            _require_coord_meta(meta)

        qkv = self._prepare_qkv(data, meta, rope_phases)
        out = self._apply_attention(qkv, meta, data.device)
        out = out.reshape(-1, self.dim)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out


class PatchSparseVideoAttention(_SparseVideoAttentionBase):
    """Patch-chunked sparse self-attention on the flattened packed token stream."""

    def __init__(self,
                 dim: int,
                 patch_size: int,
                 num_heads: int,
                 *,
                 qkv_bias: bool = True,
                 qk_scale: Optional[float] = None,
                 attn_drop: float = 0.0,
                 proj_drop: float = 0.0,
                 use_rope: bool = False,
                 rope_freq: Tuple[float, float] = (1.0, 10000.0),
                 qk_rms_norm: bool = False) -> None:
        if patch_size <= 0:
            raise ValueError(f'patch_size must be positive, got {patch_size}.')
        super().__init__(dim,
                         num_heads,
                         qkv_bias=qkv_bias,
                         qk_scale=qk_scale,
                         attn_drop=attn_drop,
                         proj_drop=proj_drop,
                         use_rope=use_rope,
                         rope_freq=rope_freq,
                         qk_rms_norm=qk_rms_norm)
        self.attention_type: AttentionMode = 'patch'
        self.patch_size = patch_size

    def _apply_attention(self, qkv: torch.Tensor, meta: SparseVideoInputMeta,
                         device: torch.device) -> torch.Tensor:
        return patch_chunked_varlen_self_attention(qkv, meta.batch_n_token,
                                                   self.patch_size,
                                                   self.attn_drop, self.scale,
                                                   device)


def build_sparse_video_attention(
        *,
        dim: int,
        num_heads: int,
        patch_size: Optional[int] = None,
        attn_mode: AttentionMode = 'patch',
        qkv_bias: bool = True,
        qk_scale: Optional[float] = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        use_rope: bool = False,
        rope_freq: Tuple[float, float] = (1.0, 10000.0),
        qk_rms_norm: bool = False) -> _SparseVideoAttentionBase:
    if attn_mode != 'patch':
        raise ValueError(
            "The released classifier supports attn_mode='patch' only.")
    if patch_size is None:
        raise ValueError('patch_size is required for patch attention.')
    common_kwargs = dict(dim=dim,
                         num_heads=num_heads,
                         qkv_bias=qkv_bias,
                         qk_scale=qk_scale,
                         attn_drop=attn_drop,
                         proj_drop=proj_drop,
                         use_rope=use_rope,
                         rope_freq=rope_freq,
                         qk_rms_norm=qk_rms_norm)
    return PatchSparseVideoAttention(patch_size=patch_size, **common_kwargs)
