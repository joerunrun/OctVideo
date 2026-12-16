from __future__ import annotations

import torch


def denormalize_imagenet_video(x: torch.Tensor) -> torch.Tensor:
    """Convert ImageNet-normalized RGB video tensors to clamped RGB in [0, 1]."""
    if x.ndim != 5 or x.shape[1] != 3:
        raise ValueError(
            f"expected video tensor with shape (B,3,T,H,W), got {tuple(x.shape)}."
        )
    mean = x.new_tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1, 1)
    std = x.new_tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1, 1)
    return ((x.float() * std + mean) / 255.0).clamp(0.0, 1.0)


def rgb01_psnr(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Average per-sample PSNR after converting normalized RGB to [0, 1]."""
    if reconstruction.shape != target.shape:
        raise ValueError(
            f"reconstruction and target shapes must match, got "
            f"{tuple(reconstruction.shape)} and {tuple(target.shape)}.")
    rec = denormalize_imagenet_video(reconstruction)
    tgt = denormalize_imagenet_video(target)
    mse = (rec - tgt).square().flatten(1).mean(dim=1)
    return (-10.0 * torch.log10(mse.clamp_min(float(eps)))).mean()


def rgb01_mae(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Average per-sample MAE after converting normalized RGB to [0, 1]."""
    if reconstruction.shape != target.shape:
        raise ValueError(
            f"reconstruction and target shapes must match, got "
            f"{tuple(reconstruction.shape)} and {tuple(target.shape)}.")
    rec = denormalize_imagenet_video(reconstruction)
    tgt = denormalize_imagenet_video(target)
    return (rec - tgt).abs().flatten(1).mean(dim=1).mean()


def gaussian_kl_loss(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Mean KL divergence from a diagonal Gaussian to the unit Gaussian."""
    if mu.shape != logvar.shape:
        raise ValueError(
            f"mu and logvar shapes must match, got {tuple(mu.shape)} and "
            f"{tuple(logvar.shape)}.")
    return 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar).mean()
