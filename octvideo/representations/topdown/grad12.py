from __future__ import annotations

from typing import Callable, Literal

import torch


_LOCAL_COORD_CACHE: dict[tuple[str, torch.dtype, int], torch.Tensor] = {}
_LOCAL_COORD_DENOM_CACHE: dict[tuple[str, torch.dtype, int], torch.Tensor] = {}
_COMPILED_FIT_ERROR_CACHE: dict[
    tuple[int, str, str], Callable[..., tuple[torch.Tensor, torch.Tensor]]
] = {}


def finite_difference(x: torch.Tensor, dim: int) -> torch.Tensor:
    grad = torch.zeros_like(x)
    size = x.shape[dim]
    if size <= 1:
        return grad

    sl_mid = [slice(None)] * x.ndim
    sl_prev = [slice(None)] * x.ndim
    sl_next = [slice(None)] * x.ndim
    sl_mid[dim] = slice(1, size - 1)
    sl_prev[dim] = slice(0, size - 2)
    sl_next[dim] = slice(2, size)
    if size > 2:
        grad[tuple(sl_mid)] = (x[tuple(sl_next)] - x[tuple(sl_prev)]) * 0.5

    sl0 = [slice(None)] * x.ndim
    sl1 = [slice(None)] * x.ndim
    sl0[dim] = 0
    sl1[dim] = 1
    grad[tuple(sl0)] = x[tuple(sl1)] - x[tuple(sl0)]

    sln = [slice(None)] * x.ndim
    sln1 = [slice(None)] * x.ndim
    sln[dim] = size - 1
    sln1[dim] = size - 2
    grad[tuple(sln)] = x[tuple(sln)] - x[tuple(sln1)]
    return grad


def rgb_to_grad12_volume(rgb: torch.Tensor) -> torch.Tensor:
    if rgb.ndim != 4 or rgb.shape[0] != 3:
        raise ValueError(f"expected RGB video with shape (3,T,H,W), got {tuple(rgb.shape)}.")
    grad_t = finite_difference(rgb, dim=1)
    grad_h = finite_difference(rgb, dim=2)
    grad_w = finite_difference(rgb, dim=3)
    return torch.cat([rgb, grad_t, grad_h, grad_w], dim=0)


def local_coords(span: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if span <= 0:
        raise ValueError(f"span must be positive, got {span}.")
    cache_key = (str(device), dtype, int(span))
    cached = _LOCAL_COORD_CACHE.get(cache_key)
    if cached is not None:
        return cached
    coords = (
        torch.zeros(1, device=device, dtype=dtype)
        if span == 1
        else torch.linspace(-0.5, 0.5, steps=span, device=device, dtype=dtype)
    )
    _LOCAL_COORD_CACHE[cache_key] = coords
    return coords


def _local_coord_denom(
    span: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    cache_key = (str(device), dtype, int(span))
    cached = _LOCAL_COORD_DENOM_CACHE.get(cache_key)
    if cached is not None:
        return cached
    coords = local_coords(span, device=device, dtype=dtype)
    denom = (coords.square().sum() * float(span * span)).clamp_min(
        torch.finfo(dtype).eps
    )
    _LOCAL_COORD_DENOM_CACHE[cache_key] = denom
    return denom


def decode_rgb_grad12_patch(feat: torch.Tensor, span: int) -> torch.Tensor:
    if feat.ndim != 5 or feat.shape[1] != 12:
        raise ValueError(f"expected features with shape (P,12,pt,ph,pw), got {tuple(feat.shape)}.")
    base = feat[:, 0:3]
    grad_t = feat[:, 3:6]
    grad_h = feat[:, 6:9]
    grad_w = feat[:, 9:12]
    coords = local_coords(span, device=feat.device, dtype=feat.dtype)

    rgb = (
        base[:, :, :, None, :, None, :, None]
        + grad_t[:, :, :, None, :, None, :, None]
        * coords.view(1, 1, 1, span, 1, 1, 1, 1)
        + grad_h[:, :, :, None, :, None, :, None]
        * coords.view(1, 1, 1, 1, 1, span, 1, 1)
        + grad_w[:, :, :, None, :, None, :, None]
        * coords.view(1, 1, 1, 1, 1, 1, 1, span)
    )
    p_b, _, pt, _, ph, _, pw, _ = rgb.shape
    return rgb.contiguous().view(p_b, 3, pt * span, ph * span, pw * span)


def fit_rgb_grad12_patch_span(blocks: torch.Tensor, span: int) -> torch.Tensor:
    """Least-squares fit RGB+gradient cells to dense RGB blocks.

    Args:
        blocks: Tensor with shape ``(P, 3, span*pt, span*ph, span*pw)``.
        span: Number of finest samples represented by each stored patch cell.

    Returns:
        Tensor with shape ``(P, 12, pt, ph, pw)``.
    """
    if blocks.ndim != 5 or blocks.shape[1] != 3:
        raise ValueError(f"expected blocks with shape (P,3,T,H,W), got {tuple(blocks.shape)}.")
    if span <= 0:
        raise ValueError(f"span must be positive, got {span}.")

    p_b, _, t, h, w = blocks.shape
    if t % span != 0 or h % span != 0 or w % span != 0:
        raise ValueError(
            f"block dimensions {(t, h, w)} must be divisible by span={span}."
        )
    pt, ph, pw = t // span, h // span, w // span
    cells = blocks.contiguous().view(p_b, 3, pt, span, ph, span, pw, span)
    base = cells.mean(dim=(3, 5, 7))

    if span == 1:
        zeros = torch.zeros_like(base)
        return torch.cat([base, zeros, zeros, zeros], dim=1)

    coords = local_coords(span, device=blocks.device, dtype=blocks.dtype)
    denom = _local_coord_denom(
        span,
        device=blocks.device,
        dtype=blocks.dtype,
    )

    grad_t = (
        cells * coords.view(1, 1, 1, span, 1, 1, 1, 1)
    ).sum(dim=(3, 5, 7)) / denom
    grad_h = (
        cells * coords.view(1, 1, 1, 1, 1, span, 1, 1)
    ).sum(dim=(3, 5, 7)) / denom
    grad_w = (
        cells * coords.view(1, 1, 1, 1, 1, 1, 1, span)
    ).sum(dim=(3, 5, 7)) / denom
    return torch.cat([base, grad_t, grad_h, grad_w], dim=1)


def fit_rgb_grad12_patch_span_with_error(
    blocks: torch.Tensor,
    span: int,
    error_norm: Literal["mse", "max"],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return fitted features and reconstruction error in one compilable graph."""
    feat = fit_rgb_grad12_patch_span(blocks, span=span)
    recon = decode_rgb_grad12_patch(feat, span=span)
    residual = blocks - recon
    if error_norm == "max":
        error = residual.abs().flatten(1).amax(dim=1)
    elif error_norm == "mse":
        error = residual.square().flatten(1).mean(dim=1)
    else:
        raise ValueError(f"error_norm must be 'max' or 'mse', got {error_norm!r}.")
    return feat, error


def _fit_error_tensor_core(
    blocks: torch.Tensor,
    coords: torch.Tensor,
    denom: torch.Tensor,
    *,
    span: int,
    error_norm: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    p_b, _, t, h, w = blocks.shape
    pt, ph, pw = t // span, h // span, w // span
    cells = blocks.contiguous().view(p_b, 3, pt, span, ph, span, pw, span)
    base = cells.mean(dim=(3, 5, 7))
    grad_t = (
        cells * coords.view(1, 1, 1, span, 1, 1, 1, 1)
    ).sum(dim=(3, 5, 7)) / denom
    grad_h = (
        cells * coords.view(1, 1, 1, 1, 1, span, 1, 1)
    ).sum(dim=(3, 5, 7)) / denom
    grad_w = (
        cells * coords.view(1, 1, 1, 1, 1, 1, 1, span)
    ).sum(dim=(3, 5, 7)) / denom
    feat = torch.cat([base, grad_t, grad_h, grad_w], dim=1)
    recon = (
        base[:, :, :, None, :, None, :, None]
        + grad_t[:, :, :, None, :, None, :, None]
        * coords.view(1, 1, 1, span, 1, 1, 1, 1)
        + grad_h[:, :, :, None, :, None, :, None]
        * coords.view(1, 1, 1, 1, 1, span, 1, 1)
        + grad_w[:, :, :, None, :, None, :, None]
        * coords.view(1, 1, 1, 1, 1, 1, 1, span)
    ).reshape(p_b, 3, t, h, w)
    residual = blocks - recon
    error = (
        residual.abs().flatten(1).amax(dim=1)
        if error_norm == "max"
        else residual.square().flatten(1).mean(dim=1)
    )
    return feat, error


def candidate_fit_error_function(
    *,
    span: int,
    error_norm: Literal["mse", "max"],
    compile_mode: str | None,
) -> Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Create or reuse a span-specialized candidate fitting function."""
    span = int(span)
    error_norm = str(error_norm)

    def eager(blocks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return fit_rgb_grad12_patch_span_with_error(
            blocks,
            span=span,
            error_norm=error_norm,
        )

    if compile_mode is None:
        return eager
    if not hasattr(torch, "compile"):
        raise RuntimeError("compiled candidate fitting requires torch.compile support.")
    key = (span, error_norm, str(compile_mode))
    compiled = _COMPILED_FIT_ERROR_CACHE.get(key)
    if compiled is None:
        def tensor_core(
            blocks: torch.Tensor,
            coords: torch.Tensor,
            denom: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return _fit_error_tensor_core(
                blocks,
                coords,
                denom,
                span=span,
                error_norm=error_norm,
            )

        compiled = torch.compile(
            tensor_core,
            mode=str(compile_mode),
            dynamic=True,
            fullgraph=True,
        )
        _COMPILED_FIT_ERROR_CACHE[key] = compiled

    def run_compiled(blocks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coords = local_coords(span, device=blocks.device, dtype=blocks.dtype)
        denom = _local_coord_denom(
            span,
            device=blocks.device,
            dtype=blocks.dtype,
        )
        return compiled(blocks, coords, denom)

    return run_compiled
