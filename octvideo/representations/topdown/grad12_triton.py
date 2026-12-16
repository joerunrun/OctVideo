from __future__ import annotations

from typing import Literal

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - exercised on CUDA benchmark hosts
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _fit_error_cell_kernel(
        blocks,
        features,
        cell_errors,
        candidate_count,
        PT: tl.constexpr,
        PH: tl.constexpr,
        PW: tl.constexpr,
        SPAN: tl.constexpr,
        MSE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        program = tl.program_id(0)
        cells_per_candidate = PT * PH * PW
        candidate = program // cells_per_candidate
        cell = program % cells_per_candidate
        cell_t = cell // (PH * PW)
        cell_h = (cell // PW) % PH
        cell_w = cell % PW

        offsets = tl.arange(0, BLOCK)
        samples_per_channel = SPAN * SPAN * SPAN
        sample_count = 3 * samples_per_channel
        mask = offsets < sample_count
        channel = offsets // samples_per_channel
        local = offsets % samples_per_channel
        local_t = local // (SPAN * SPAN)
        local_h = (local // SPAN) % SPAN
        local_w = local % SPAN

        time_size = PT * SPAN
        height_size = PH * SPAN
        width_size = PW * SPAN
        time = cell_t * SPAN + local_t
        height = cell_h * SPAN + local_h
        width = cell_w * SPAN + local_w
        block_offset = (
            ((candidate * 3 + channel) * time_size + time) * height_size
            + height
        ) * width_size + width
        values = tl.load(blocks + block_offset, mask=mask, other=0.0).to(tl.float32)

        coord_t = -0.5 + local_t.to(tl.float32) / (SPAN - 1)
        coord_h = -0.5 + local_h.to(tl.float32) / (SPAN - 1)
        coord_w = -0.5 + local_w.to(tl.float32) / (SPAN - 1)
        volume = SPAN * SPAN * SPAN
        coord_denom = 0.0
        for index in range(SPAN):
            coord = -0.5 + index / (SPAN - 1)
            coord_denom += coord * coord
        coord_denom *= SPAN * SPAN

        channel_mask_0 = mask & (channel == 0)
        channel_mask_1 = mask & (channel == 1)
        channel_mask_2 = mask & (channel == 2)
        base_0 = tl.sum(tl.where(channel_mask_0, values, 0.0), axis=0) / volume
        base_1 = tl.sum(tl.where(channel_mask_1, values, 0.0), axis=0) / volume
        base_2 = tl.sum(tl.where(channel_mask_2, values, 0.0), axis=0) / volume
        grad_t_0 = tl.sum(tl.where(channel_mask_0, values * coord_t, 0.0), axis=0) / coord_denom
        grad_t_1 = tl.sum(tl.where(channel_mask_1, values * coord_t, 0.0), axis=0) / coord_denom
        grad_t_2 = tl.sum(tl.where(channel_mask_2, values * coord_t, 0.0), axis=0) / coord_denom
        grad_h_0 = tl.sum(tl.where(channel_mask_0, values * coord_h, 0.0), axis=0) / coord_denom
        grad_h_1 = tl.sum(tl.where(channel_mask_1, values * coord_h, 0.0), axis=0) / coord_denom
        grad_h_2 = tl.sum(tl.where(channel_mask_2, values * coord_h, 0.0), axis=0) / coord_denom
        grad_w_0 = tl.sum(tl.where(channel_mask_0, values * coord_w, 0.0), axis=0) / coord_denom
        grad_w_1 = tl.sum(tl.where(channel_mask_1, values * coord_w, 0.0), axis=0) / coord_denom
        grad_w_2 = tl.sum(tl.where(channel_mask_2, values * coord_w, 0.0), axis=0) / coord_denom

        base = tl.where(channel == 0, base_0, tl.where(channel == 1, base_1, base_2))
        grad_t = tl.where(
            channel == 0, grad_t_0, tl.where(channel == 1, grad_t_1, grad_t_2)
        )
        grad_h = tl.where(
            channel == 0, grad_h_0, tl.where(channel == 1, grad_h_1, grad_h_2)
        )
        grad_w = tl.where(
            channel == 0, grad_w_0, tl.where(channel == 1, grad_w_1, grad_w_2)
        )
        residual = values - (
            base + grad_t * coord_t + grad_h * coord_h + grad_w * coord_w
        )
        if MSE:
            cell_error = tl.sum(
                tl.where(mask, residual * residual, 0.0), axis=0
            ) / sample_count
        else:
            cell_error = tl.max(
                tl.where(mask, tl.abs(residual), -float("inf")), axis=0
            )

        feature_base = candidate * 12 * cells_per_candidate + cell
        tl.store(features + feature_base + 0 * cells_per_candidate, base_0)
        tl.store(features + feature_base + 1 * cells_per_candidate, base_1)
        tl.store(features + feature_base + 2 * cells_per_candidate, base_2)
        tl.store(features + feature_base + 3 * cells_per_candidate, grad_t_0)
        tl.store(features + feature_base + 4 * cells_per_candidate, grad_t_1)
        tl.store(features + feature_base + 5 * cells_per_candidate, grad_t_2)
        tl.store(features + feature_base + 6 * cells_per_candidate, grad_h_0)
        tl.store(features + feature_base + 7 * cells_per_candidate, grad_h_1)
        tl.store(features + feature_base + 8 * cells_per_candidate, grad_h_2)
        tl.store(features + feature_base + 9 * cells_per_candidate, grad_w_0)
        tl.store(features + feature_base + 10 * cells_per_candidate, grad_w_1)
        tl.store(features + feature_base + 11 * cells_per_candidate, grad_w_2)
        tl.store(cell_errors + program, cell_error)


def triton_fit_rgb_grad12_patch_span_with_error(
    blocks: torch.Tensor,
    span: int,
    error_norm: Literal["mse", "max"],
) -> tuple[torch.Tensor, torch.Tensor]:
    if triton is None:
        raise ImportError("Triton candidate fitting requires the triton package.")
    if not blocks.is_cuda:
        raise ValueError("Triton candidate fitting requires CUDA blocks.")
    if blocks.ndim != 5 or int(blocks.shape[1]) != 3:
        raise ValueError(f"expected blocks (P,3,T,H,W), got {tuple(blocks.shape)}.")
    span = int(span)
    if span <= 1:
        raise ValueError(f"Triton candidate fitting requires span > 1, got {span}.")
    candidate_count, _, t, h, w = (int(value) for value in blocks.shape)
    if t % span or h % span or w % span:
        raise ValueError(f"block shape {(t, h, w)} is not divisible by span={span}.")
    pt, ph, pw = t // span, h // span, w // span
    features = torch.empty(
        candidate_count,
        12,
        pt,
        ph,
        pw,
        device=blocks.device,
        dtype=blocks.dtype,
    )
    cell_errors = torch.empty(
        candidate_count,
        pt * ph * pw,
        device=blocks.device,
        dtype=torch.float32,
    )
    block_size = triton.next_power_of_2(3 * span * span * span)
    _fit_error_cell_kernel[(candidate_count * pt * ph * pw,)](
        blocks.contiguous(),
        features,
        cell_errors,
        candidate_count,
        PT=pt,
        PH=ph,
        PW=pw,
        SPAN=span,
        MSE=error_norm == "mse",
        BLOCK=block_size,
    )
    errors = (
        cell_errors.mean(dim=1)
        if error_norm == "mse"
        else cell_errors.amax(dim=1)
    )
    return features, errors.to(dtype=blocks.dtype)
