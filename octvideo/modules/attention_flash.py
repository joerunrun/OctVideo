from __future__ import annotations

import torch


class _MissingFlashAttention:
    def flash_attn_varlen_qkvpacked_func(self, *args, **kwargs):
        raise ImportError(
            "FlashAttention is required for OctVideo attention. "
            "Install the classification dependencies from the source checkout; see docs/training.md."
        )


try:
    import flash_attn
except ImportError:
    flash_attn = _MissingFlashAttention()


def _flash_varlen_qkvpacked(
    qkv: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    dropout_p: float,
    softmax_scale: float,
) -> torch.Tensor:
    cu_seqlens = cu_seqlens.to(device=qkv.device, dtype=torch.int32)
    return flash_attn.flash_attn_varlen_qkvpacked_func(
        qkv, cu_seqlens, max_seqlen, dropout_p, softmax_scale
    )
