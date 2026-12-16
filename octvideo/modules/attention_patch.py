from __future__ import annotations

import torch

from octvideo.modules.attention_flash import _flash_varlen_qkvpacked


def _validate_batch_n_token(batch_n_token: torch.LongTensor,
                            device: torch.device) -> torch.IntTensor:
    if batch_n_token.numel() == 0:
        return torch.zeros(0, dtype=torch.int32, device=device)
    batch_nnum = batch_n_token.view(-1).to(device=device, dtype=torch.int32)
    if (batch_nnum < 0).any():
        raise ValueError("batch_n_token must be non-negative.")
    if (batch_nnum == 0).any():
        raise ValueError("batch_n_token contains empty batch instance.")
    return batch_nnum


def get_patch_segment_lengths(batch_n_token: torch.LongTensor, patch_size: int,
                              device: torch.device):
    """Original strategy: split at both global patch and batch boundaries."""
    if patch_size <= 0:
        raise ValueError(f'patch_size must be positive, got {patch_size}.')
    batch_nnum = _validate_batch_n_token(batch_n_token, device)
    if batch_nnum.numel() == 0:
        return (torch.zeros(1, dtype=torch.int32, device=device), 0)
    total_nodes = int(batch_nnum.sum().item())
    batch_boundaries = batch_nnum.cumsum(0, dtype=torch.int32)
    num_total_patches = (total_nodes + patch_size - 1) // patch_size
    patch_boundaries = torch.arange(
        1, num_total_patches + 1, device=device,
        dtype=torch.int32) * int(patch_size)
    combined = torch.cat([batch_boundaries, patch_boundaries])
    all_split_points = torch.unique(
        combined[combined <= total_nodes]).sort()[0]
    cu_seqlens = torch.zeros(int(all_split_points.numel()) + 1,
                             dtype=torch.int32,
                             device=device)
    cu_seqlens[1:] = all_split_points
    seqlens = cu_seqlens[1:] - cu_seqlens[:-1]
    max_seq_len = int(seqlens.max().item()) if seqlens.numel() > 0 else 0
    return (cu_seqlens.to(dtype=torch.int32), max_seq_len)


def patch_chunked_varlen_self_attention(qkv: torch.Tensor,
                                        batch_n_token: torch.LongTensor,
                                        patch_size: int, dropout_p: float,
                                        softmax_scale: float,
                                        device: torch.device) -> torch.Tensor:
    """Patch segments split at both video and fixed-size chunk boundaries."""
    cu_seqlens, max_seq_len = get_patch_segment_lengths(
        batch_n_token, patch_size, device)
    return _flash_varlen_qkvpacked(qkv, cu_seqlens, max_seq_len, dropout_p,
                                   softmax_scale)
