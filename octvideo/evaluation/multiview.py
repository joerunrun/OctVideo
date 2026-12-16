from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.distributed as dist
import torch.nn.functional as F

from octvideo.representations.sparse_video import (
    SparseVideo, )


@dataclass(frozen=True)
class SparseEvalConfig:
    patch_size: tuple[int, int, int]
    depth: int
    full_depth: int
    error_threshold: float | Sequence[float]
    error_norm: str
    feature_mode: str
    build_mode: str
    token_order: str = "hierarchical"
    build_dtype: torch.dtype | None = None
    merge_eval_chunk_size: int | None = None


def _topk_correct(logits: torch.Tensor, label: torch.Tensor, k: int) -> int:
    k = min(int(k), int(logits.shape[1]))
    pred = logits.topk(k, dim=1).indices
    return int(pred.eq(label.view(-1, 1)).any(dim=1).sum().item())


def _mean_view_probabilities(view_logits: torch.Tensor) -> torch.Tensor:
    if view_logits.ndim != 3:
        raise ValueError("view_logits must have shape (B, V, C), "
                         f"got {tuple(view_logits.shape)}.")
    return view_logits.float().softmax(dim=-1).mean(dim=1)


def _batch_token_counts(image) -> torch.Tensor | None:
    batch_n_token = getattr(getattr(image, "meta", None), "batch_n_token",
                            None)
    if batch_n_token is None:
        return None
    return batch_n_token.reshape(-1).float()


def _resize_short_side(x: torch.Tensor, short_side: int,
                       min_hw: tuple[int, int]) -> torch.Tensor:
    _, _, height, width = x.shape
    scale = float(short_side) / float(max(1, min(int(height), int(width))))
    new_h = max(int(min_hw[0]), int(round(float(height) * scale)))
    new_w = max(int(min_hw[1]), int(round(float(width) * scale)))
    return F.interpolate(x,
                         size=(new_h, new_w),
                         mode="bilinear",
                         align_corners=False)


def _three_crop_boxes(height: int, width: int, crop_h: int,
                      crop_w: int) -> list[tuple[int, int]]:
    if height < crop_h or width < crop_w:
        raise ValueError(
            f"cannot three-crop frame size {(height, width)} with crop size {(crop_h, crop_w)}."
        )
    if width >= height:
        top = (height - crop_h) // 2
        return [(top, 0), (top, (width - crop_w) // 2), (top, width - crop_w)]
    left = (width - crop_w) // 2
    return [(0, left), ((height - crop_h) // 2, left), (height - crop_h, left)]


def _normalize_video(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor([123.675, 116.28, 103.53],
                        device=x.device,
                        dtype=x.dtype).view(3, 1, 1, 1)
    std = torch.tensor([58.395, 57.12, 57.375], device=x.device,
                       dtype=x.dtype).view(3, 1, 1, 1)
    return (x - mean) / std


def _label_text(index: int, label_names: Sequence[str] | None) -> str:
    if label_names is None or not 0 <= int(index) < len(label_names):
        return str(int(index))
    return f"{int(index)} ({label_names[int(index)]})"


def _write_error_video(path: Path, clip: torch.Tensor, fps: float) -> None:
    import imageio.v2 as imageio

    clip = clip.detach().float().cpu()
    mean = clip.new_tensor([123.675, 116.28, 103.53]).view(3, 1, 1, 1)
    std = clip.new_tensor([58.395, 57.12, 57.375]).view(3, 1, 1, 1)
    frames = ((clip * std + mean).clamp(0.0,
                                        255.0).round().to(torch.uint8).permute(
                                            1, 2, 3, 0).numpy())
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(path, frames, fps=max(float(fps), 1.0))


def _save_error_examples(
    probabilities: torch.Tensor,
    labels: torch.Tensor,
    videos: list[torch.Tensor],
    *,
    views_per_sample: int,
    output_dir: Path,
    label_names: Sequence[str] | None,
    sample_offset: int,
    already_saved: int,
    max_errors: int,
    fps: float,
) -> int:
    wrong = (probabilities.argmax(dim=1) != labels).nonzero(as_tuple=True)[0]
    report_lines = []
    saved = int(already_saved)
    for sample_idx in wrong.tolist():
        if saved >= int(max_errors):
            break
        saved += 1
        probs = probabilities[sample_idx].float()
        top_prob, top_label = probs.topk(min(5, int(probs.numel())))
        video_name = f"error_{saved:02d}.mp4"
        _write_error_video(
            output_dir / video_name,
            videos[int(sample_idx) * int(views_per_sample)],
            fps,
        )
        report_lines.extend([
            f"[error {saved}]",
            f"video: {video_name}",
            f"evaluation_index: {int(sample_offset) + int(sample_idx)}",
            f"ground_truth: {_label_text(int(labels[sample_idx].item()), label_names)}",
            f"predicted: {_label_text(int(top_label[0].item()), label_names)}",
            "top5: " + ", ".join(
                f"{_label_text(int(label.item()), label_names)}={float(prob.item()):.6f}"
                for label, prob in zip(top_label, top_prob)),
            "",
        ])
    if report_lines:
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "errors.txt").open("a", encoding="utf-8") as f:
            f.write("\n".join(report_lines) + "\n")
    return saved


def _decode_only_test_views(
    clip: torch.Tensor,
    *,
    dataset,
    device: torch.device,
) -> list[torch.Tensor]:
    if clip.ndim != 4 or int(clip.shape[0]) != 3:
        raise ValueError(
            f"expected decoded clip shape (C,T,H,W), got {tuple(clip.shape)}.")

    target_h, target_w = tuple(int(v) for v in getattr(dataset, "hw"))
    short_side = int(
        getattr(dataset, "test_resize_short_side", max(target_h, target_w)))

    x = clip.to(device=device, non_blocking=True)
    x = x.permute(1, 0, 2, 3).contiguous()
    if x.dtype != torch.float32:
        x = x.to(dtype=torch.float32)
    x = _resize_short_side(x, short_side, (target_h, target_w))

    _, _, height, width = x.shape
    views = []
    for top, left in _three_crop_boxes(int(height), int(width), target_h,
                                       target_w):
        crop = x[:, :, top:top + target_h, left:left + target_w]
        crop = crop.permute(1, 0, 2, 3).contiguous()
        views.append(_normalize_video(crop))
    return views


def _decode_only_val_view(
    clip: torch.Tensor,
    *,
    dataset,
    device: torch.device,
) -> torch.Tensor:
    if clip.ndim != 4 or int(clip.shape[0]) != 3:
        raise ValueError(
            f"expected decoded clip shape (C,T,H,W), got {tuple(clip.shape)}.")

    target_h, target_w = tuple(int(v) for v in getattr(dataset, "hw"))
    short_side = int(
        getattr(
            dataset,
            "train_val_resize_short_side",
            max(target_h, target_w),
        ))
    x = clip.to(device=device, non_blocking=True)
    x = x.permute(1, 0, 2, 3).contiguous()
    if x.dtype != torch.float32:
        x = x.to(dtype=torch.float32)
    x = _resize_short_side(x, short_side, (target_h, target_w))
    _, _, height, width = x.shape
    top = max(0, (int(height) - target_h) // 2)
    left = max(0, (int(width) - target_w) // 2)
    x = x[:, :, top:top + target_h, left:left + target_w]
    return _normalize_video(x.permute(1, 0, 2, 3).contiguous())


def _flatten_batch_views(
    image: torch.Tensor,
    *,
    dataset,
    device: torch.device,
) -> tuple[list[torch.Tensor], int, int]:
    decode_only = bool(getattr(dataset, "mp4_decode_only", False))
    materializes_spatial_views = bool(
        getattr(dataset, "materializes_spatial_views", False))

    if image.ndim == 4:
        image = image.unsqueeze(0).unsqueeze(0)
    elif image.ndim == 5:
        image = image.unsqueeze(0)
    elif image.ndim != 6:
        raise ValueError(
            "expected image shape (B,V,C,T,H,W), (V,C,T,H,W), or (C,T,H,W), "
            f"got {tuple(image.shape)}.")

    batch_size = int(image.shape[0])
    input_views = int(image.shape[1])
    videos: list[torch.Tensor] = []

    if decode_only and not materializes_spatial_views:
        test_protocol = str(getattr(dataset, "split", "test")) == "test"
        for sample in image.unbind(0):
            for clip in sample.unbind(0):
                if test_protocol:
                    videos.extend(
                        _decode_only_test_views(clip,
                                                dataset=dataset,
                                                device=device))
                else:
                    videos.append(
                        _decode_only_val_view(clip,
                                              dataset=dataset,
                                              device=device))
        views_per_sample = input_views * (3 if test_protocol else 1)
    else:
        for sample in image.unbind(0):
            for view in sample.unbind(0):
                videos.append(view)
        views_per_sample = input_views

    return videos, batch_size, views_per_sample


def _build_sparse_input(videos: list[torch.Tensor], *, device: torch.device,
                        sparse_cfg: SparseEvalConfig):
    if sparse_cfg.build_dtype is not None:
        videos = [
            v.to(device=device,
                 dtype=sparse_cfg.build_dtype,
                 non_blocking=True) for v in videos
        ]
    else:
        videos = [v.to(device=device, non_blocking=True) for v in videos]
    device_ctx = torch.cuda.device(
        device) if device.type == 'cuda' else nullcontext()
    autocast_ctx = torch.autocast(
        device_type='cuda',
        enabled=False) if device.type == 'cuda' else nullcontext()
    with torch.no_grad(), device_ctx, autocast_ctx:
        sparse = SparseVideo.from_videos(
            videos,
            patch_size=sparse_cfg.patch_size,
            depth=sparse_cfg.depth,
            full_depth=sparse_cfg.full_depth,
            error_threshold=sparse_cfg.error_threshold,
            error_norm=sparse_cfg.error_norm,
            feature_mode=sparse_cfg.feature_mode,
            build_mode=sparse_cfg.build_mode,
            device=str(device),
            merge_eval_chunk_size=sparse_cfg.merge_eval_chunk_size)
        model_input = sparse.build_model_input(
            token_order=sparse_cfg.token_order)
    return model_input


def _forward_views(
    model: torch.nn.Module,
    videos: list[torch.Tensor],
    *,
    device: torch.device,
    sparse_cfg: SparseEvalConfig,
    mix_precision_mode: str | None,
    mix_precision_dtype: torch.dtype,
    view_batch_size: int,
) -> tuple[torch.Tensor, float, int, list[float]]:
    if view_batch_size <= 0:
        view_batch_size = len(videos)

    logits_chunks = []
    token_sum = 0.0
    token_count = 0
    stage_token_sums = [0.0] * len(getattr(model, "stage_depths", []))
    for start in range(0, len(videos), view_batch_size):
        model_input = _build_sparse_input(
            videos[start:start + view_batch_size],
            device=device,
            sparse_cfg=sparse_cfg,
        )
        token_counts = _batch_token_counts(model_input)
        if token_counts is not None:
            token_sum += float(token_counts.sum().item())
            token_count += int(token_counts.numel())
        amp_ctx = (torch.autocast(device_type="cuda",
                                  dtype=mix_precision_dtype)
                   if mix_precision_mode == "amp" and device.type == "cuda"
                   else nullcontext())
        with torch.no_grad(), amp_ctx:
            view_chunk = videos[start:start + view_batch_size]
            if bool(getattr(model, "requires_dense_video", False)):
                logits_chunks.append(
                    model(model_input, video=torch.stack(view_chunk, dim=0)))
            else:
                logits_chunks.append(model(model_input))
        if stage_token_sums:
            stage_counts = list(getattr(model, "last_stage_token_counts", []))
            if len(stage_counts) != len(stage_token_sums):
                raise RuntimeError(
                    "model stage-token accounting mismatch: "
                    f"expected {len(stage_token_sums)}, got {stage_counts}.")
            for index, count in enumerate(stage_counts):
                stage_token_sums[index] += float(count)
    return torch.cat(logits_chunks,
                     dim=0), token_sum, token_count, stage_token_sums


@torch.no_grad()
def evaluate_multiview(
    model: torch.nn.Module,
    dataloader,
    *,
    dataset,
    device: torch.device | str,
    sparse_cfg: SparseEvalConfig,
    mix_precision_mode: str | None = None,
    mix_precision_dtype: torch.dtype = torch.bfloat16,
    view_batch_size: int = 0,
    log_interval: int = 20,
    rank: int = 0,
    error_output_dir: str | Path | None = None,
    max_saved_errors: int = 0,
    label_names: Sequence[str] | None = None,
    error_video_fps: float = 8.0,
) -> dict[str, Any]:
    device = torch.device(device)
    model.eval()

    correct1 = 0
    correct5 = 0
    total = 0
    loss_sum = 0.0
    token_sum = 0.0
    token_count = 0
    stage_token_sums = [0.0] * len(getattr(model, "stage_depths", []))
    saved_errors = 0
    error_dir = None if error_output_dir is None else Path(error_output_dir)
    if rank == 0 and error_dir is not None and max_saved_errors > 0:
        error_dir.mkdir(parents=True, exist_ok=True)
        (error_dir / "errors.txt").write_text("", encoding="utf-8")

    for step, batch in enumerate(dataloader, start=1):
        labels = batch["label"].to(device=device, non_blocking=True).view(-1)
        videos, batch_size, views_per_sample = _flatten_batch_views(
            batch["image"],
            dataset=dataset,
            device=device,
        )
        if len(videos) != batch_size * views_per_sample:
            raise RuntimeError(
                f"internal view accounting mismatch: videos={len(videos)}, "
                f"batch={batch_size}, views_per_sample={views_per_sample}.")

        (
            view_logits,
            batch_token_sum,
            batch_token_count,
            batch_stage_token_sums,
        ) = _forward_views(
            model,
            videos,
            device=device,
            sparse_cfg=sparse_cfg,
            mix_precision_mode=mix_precision_mode,
            mix_precision_dtype=mix_precision_dtype,
            view_batch_size=view_batch_size,
        )
        view_logits = view_logits.view(batch_size, views_per_sample, -1)
        probabilities = _mean_view_probabilities(view_logits)
        if views_per_sample == 1:
            batch_loss = F.cross_entropy(
                view_logits[:, 0].float(),
                labels,
                reduction="sum",
            )
        else:
            batch_loss = F.nll_loss(
                probabilities.clamp_min(1.0e-12).log(),
                labels,
                reduction="sum",
            )
        loss_sum += float(batch_loss.item())
        if (rank == 0 and error_dir is not None
                and saved_errors < int(max_saved_errors)):
            saved_errors = _save_error_examples(
                probabilities,
                labels,
                videos,
                views_per_sample=views_per_sample,
                output_dir=error_dir,
                label_names=label_names,
                sample_offset=total,
                already_saved=saved_errors,
                max_errors=max_saved_errors,
                fps=error_video_fps,
            )
        correct1 += _topk_correct(probabilities, labels, 1)
        correct5 += _topk_correct(probabilities, labels, 5)
        total += int(labels.numel())
        token_sum += batch_token_sum
        token_count += batch_token_count
        if len(batch_stage_token_sums) != len(stage_token_sums):
            raise RuntimeError(
                "inconsistent stage-token accounting across evaluation batches."
            )
        for index, count in enumerate(batch_stage_token_sums):
            stage_token_sums[index] += float(count)

        if log_interval > 0 and rank == 0 and step % log_interval == 0:
            acc = correct1 / max(total, 1)
            print(f"[test] batches={step} samples={total} top1={acc:.4f}",
                  flush=True)

    stats = torch.tensor(
        [
            correct1,
            correct5,
            total,
            loss_sum,
            token_sum,
            token_count,
            *stage_token_sums,
        ],
        device=device,
        dtype=torch.float64,
    )
    if dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    (
        correct1_f,
        correct5_f,
        total_f,
        loss_sum_f,
        token_sum_f,
        token_count_f,
    ) = stats[:6].tolist()
    global_stage_token_sums = stats[6:].tolist()
    top1 = correct1_f / total_f if total_f > 0 else 0.0
    top5 = correct5_f / total_f if total_f > 0 else 0.0
    avg_tokens = token_sum_f / token_count_f if token_count_f > 0 else math.nan
    return {
        "top1":
        float(top1),
        "top5":
        float(top5),
        "loss":
        float(loss_sum_f / total_f if total_f > 0 else 0.0),
        "correct1":
        float(correct1_f),
        "correct5":
        float(correct5_f),
        "total":
        float(total_f),
        "avg_tokens":
        float(avg_tokens),
        "avg_stage_tokens": [
            float(value / token_count_f) if token_count_f > 0 else math.nan
            for value in global_stage_token_sums
        ],
    }
