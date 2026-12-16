"""Evaluate an OctVideo VAE checkpoint on Kinetics-400 validation clips."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity
from torch.utils.data import DataLoader


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _import_class(name: str):
    module_name, _, attribute = name.rpartition(".")
    if not module_name:
        raise ValueError(f"expected a fully qualified class name, got {name!r}")
    return getattr(importlib.import_module(module_name), attribute)


def _dtype(name: str, device: torch.device) -> torch.dtype:
    value = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }[name]
    return torch.float32 if device.type == "cpu" else value


def _collate(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return items


def _preprocess(video: torch.Tensor, dataset, device: torch.device) -> torch.Tensor:
    if video.ndim != 4 or int(video.shape[0]) != 3:
        raise ValueError(f"expected (3,T,H,W), got {tuple(video.shape)}")
    target_h, target_w = (int(dataset.thw[1]), int(dataset.thw[2]))
    x = video.to(device=device, dtype=torch.float32, non_blocking=True)
    x = x.permute(1, 0, 2, 3).contiguous()
    short_side = int(
        getattr(
            dataset,
            "train_val_resize_short_side",
            math.ceil(max(target_h, target_w) * 256 / 224),
        )
    )
    scale = short_side / max(1, min(int(x.shape[-2]), int(x.shape[-1])))
    height = max(target_h, int(round(int(x.shape[-2]) * scale)))
    width = max(target_w, int(round(int(x.shape[-1]) * scale)))
    x = F.interpolate(x, size=(height, width), mode="bilinear", align_corners=False)
    top = (height - target_h) // 2
    left = (width - target_w) // 2
    x = x[:, :, top : top + target_h, left : left + target_w]
    x = x.permute(1, 0, 2, 3).contiguous()
    mean = x.new_tensor([123.675, 116.28, 103.53]).view(3, 1, 1, 1)
    std = x.new_tensor([58.395, 57.12, 57.375]).view(3, 1, 1, 1)
    return (x - mean) / std


def _validate_alignment(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if a.shape != b.shape:
        raise ValueError(f"target and reconstruction shapes differ: {tuple(a.shape)} vs {tuple(b.shape)}")
    return a, b


def _lpips_clip(model, target: torch.Tensor, reconstruction: torch.Tensor, batch_size: int) -> float:
    target_frames = target.permute(0, 2, 1, 3, 4).flatten(0, 1).mul(2.0).sub(1.0)
    reconstruction_frames = (
        reconstruction.permute(0, 2, 1, 3, 4).flatten(0, 1).mul(2.0).sub(1.0)
    )
    values = []
    for start in range(0, int(target_frames.shape[0]), batch_size):
        end = min(int(target_frames.shape[0]), start + batch_size)
        values.append(model(target_frames[start:end], reconstruction_frames[start:end]).reshape(-1))
    return float(torch.cat(values).mean().item())


def _ssim_clip(target: torch.Tensor, reconstruction: torch.Tensor) -> float:
    target_np = target[0].permute(1, 2, 3, 0).detach().cpu().numpy()
    reconstruction_np = reconstruction[0].permute(1, 2, 3, 0).detach().cpu().numpy()
    values = [
        structural_similarity(target_np[i], reconstruction_np[i], channel_axis=2, data_range=1.0)
        for i in range(int(target_np.shape[0]))
    ]
    return float(np.mean(values))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/vae/k400.json")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--take", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("fp16", "bf16", "fp32"), default="bf16")
    parser.add_argument("--lpips-frame-batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.take == 0 or args.take < -1:
        parser.error("--take must be -1 or positive")
    if args.batch_size <= 0 or args.lpips_frame_batch_size <= 0:
        parser.error("batch sizes must be positive")

    config_path = args.config.expanduser().resolve()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    device = torch.device(args.device)
    amp_dtype = _dtype(args.dtype, device)

    dataset_cfg = config.get("val_dataset", config["dataset"])
    dataset_args = dict(dataset_cfg.get("args", {}))
    dataset_args.update(root=str(args.data_root.expanduser().resolve()), split="val", take=args.take)
    dataset = _import_class(dataset_cfg["name"])(**dataset_args)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=_collate,
    )

    from lpips import LPIPS
    from VAE.pretrained import load_vae
    from VAE.losses import denormalize_imagenet_video

    runtime = load_vae(checkpoint_path, config=config_path, device=device, dtype=amp_dtype)
    lpips_model = LPIPS(net="alex").eval().requires_grad_(False).to(device)
    sums = {name: 0.0 for name in ("mse", "mae", "psnr", "ssim", "lpips", "tokens")}
    count = 0

    print(f"[1/3] loaded model and {len(dataset)} validation clips", flush=True)
    with torch.inference_mode():
        for step, items in enumerate(loader, start=1):
            videos = [_preprocess(item["image"], dataset, device) for item in items]
            target = torch.stack(videos, dim=0)
            precompute = runtime.begin(target)
            sparse_input = runtime.builder(target)
            _, reconstruction = runtime.vae(target, sparse_input, precompute=precompute)
            target_rgb, reconstruction_rgb = _validate_alignment(
                denormalize_imagenet_video(target),
                denormalize_imagenet_video(reconstruction),
            )
            for index in range(int(target_rgb.shape[0])):
                target_clip = target_rgb[index : index + 1]
                reconstruction_clip = reconstruction_rgb[index : index + 1]
                diff = reconstruction_clip - target_clip
                mse = float(diff.square().mean().item())
                sums["mse"] += mse
                sums["mae"] += float(diff.abs().mean().item())
                sums["psnr"] += -10.0 * math.log10(max(mse, 1e-12))
                sums["ssim"] += _ssim_clip(target_clip, reconstruction_clip)
                sums["lpips"] += _lpips_clip(
                    lpips_model,
                    target_clip,
                    reconstruction_clip,
                    args.lpips_frame_batch_size,
                )
                sums["tokens"] += float(sparse_input.meta.batch_n_token[index, 0].item())
                count += 1
            print(f"[2/3] evaluated {count}/{len(dataset)} clips", flush=True)

    metrics = {
        "num_samples": count,
        "quality": {name: sums[name] / max(count, 1) for name in ("mse", "mae", "psnr", "ssim", "lpips")},
        "token_count": {"mean": sums["tokens"] / max(count, 1)},
        "protocol": {
            "sparse_build_variant": "morton_static",
            "compiled_rgb_head": runtime.model.decoder._compiled_rgb_head is not None,
            "split": "val",
            "lpips": "AlexNet, all aligned frames",
            "checkpoint": checkpoint_path.name,
            "config": config_path.name,
        },
    }
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "metrics.json"
    output_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"[3/3] wrote {output_path}", flush=True)


if __name__ == "__main__":
    main()
