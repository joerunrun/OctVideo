from __future__ import annotations

from contextlib import nullcontext
from time import perf_counter
from typing import Literal, Sequence, Tuple

import torch

from octvideo.representations.sparse_video import SparseVideoModelInput
from octvideo.representations.static_builder import build_static_topdown_rgb_grad12_model_input
from octvideo.trainers.sparse_video_classifier import (
    SparseVideoClassifierTrainer,
    _sync_if_cuda,
)

from .config import (
    DEFAULT_SPARSE_DEPTH,
    DEFAULT_SPARSE_FULL_DEPTH,
    DEFAULT_SPARSE_PATCH_SIZE,
)


class SparseVideoReconstructionTrainer(SparseVideoClassifierTrainer):
    """Shared dense preprocessing and OctVideo input construction for the VAE."""

    def __init__(self,
                 *args,
                 sparse_patch_size: Tuple[int, int,
                                          int] = DEFAULT_SPARSE_PATCH_SIZE,
                 sparse_depth: int = DEFAULT_SPARSE_DEPTH,
                 sparse_full_depth: int = DEFAULT_SPARSE_FULL_DEPTH,
                 sparse_error_threshold: float | Sequence[float] = (0.7, 0.8,
                                                                    1.0),
                 sparse_error_norm: Literal['max', 'mse'] = 'max',
                 sparse_feature_mode: str = 'rgb_grad12',
                 sparse_build_mode: str = 'top_down',
                 sparse_build_variant: str = 'morton_static',
                 sparse_merge_eval_chunk_size: int | None = None,
                 sparse_token_order: str = 'morton',
                 sparse_include_fit_error: bool = False,
                 sparse_build_dtype: str | torch.dtype | None = 'fp16',
                 sparse_profile_interval: int = 0,
                 dense_preprocess_on_gpu: bool = True,
                 **kwargs) -> None:
        if sparse_build_variant != "morton_static" or sparse_token_order != "morton" or sparse_include_fit_error or sparse_feature_mode != "rgb_grad12" or sparse_build_mode != "top_down":
            raise ValueError("The VAE requires static Morton RGB-gradient inputs.")
        super().__init__(
            *args,
            sparse_patch_size=sparse_patch_size,
            sparse_depth=sparse_depth,
            sparse_full_depth=sparse_full_depth,
            sparse_error_threshold=sparse_error_threshold,
            sparse_error_norm=sparse_error_norm,
            sparse_feature_mode=sparse_feature_mode,
            sparse_build_mode=sparse_build_mode,
            sparse_merge_eval_chunk_size=sparse_merge_eval_chunk_size,
            sparse_token_order=sparse_token_order,
            sparse_include_fit_error=sparse_include_fit_error,
            sparse_build_dtype=sparse_build_dtype,
            sparse_profile_interval=sparse_profile_interval,
            dense_preprocess_on_gpu=dense_preprocess_on_gpu,
            **kwargs)

    def _build_sparse_model_input(
        self,
        videos: list[torch.Tensor],
        device: torch.device,
    ) -> SparseVideoModelInput:
        """Build the sparse batch locally for VAE trainers."""
        return build_static_topdown_rgb_grad12_model_input(
            videos, patch_size=self.sparse_patch_size, depth=self.sparse_depth,
            full_depth=self.sparse_full_depth, error_threshold=self.sparse_error_threshold,
            error_norm=self.sparse_error_norm, device=str(device), build_parent_grid_map=True,
        )

    def _prepare_dense_target_and_sparse(
        self,
        image: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, SparseVideoModelInput]:
        device = torch.device(self.device)
        _sync_if_cuda(device)
        if device.type == "cuda":
            torch.cuda.set_device(device)
            torch.cuda.reset_peak_memory_stats(device)

        if torch.is_tensor(image) and image.ndim == 4:
            videos = [image.detach()]
        elif torch.is_tensor(image) and image.ndim == 5:
            videos = [x.detach() for x in image.unbind(0)]
        elif isinstance(image, (list, tuple)):
            if not image:
                raise ValueError("received an empty dense video batch")
            if any(not torch.is_tensor(video) or video.ndim != 4
                   for video in image):
                shapes = [
                    tuple(video.shape)
                    if torch.is_tensor(video) else type(video).__name__
                    for video in image
                ]
                raise ValueError(
                    f"expected a list of (C,T,H,W) videos, got {shapes}")
            videos = [video.detach() for video in image]
        else:
            raise ValueError(
                "expected dense video input as (C,T,H,W), (B,C,T,H,W), or a list of videos, "
                f"got {type(image).__name__}.")

        t_pre = perf_counter()
        if self.dense_preprocess_on_gpu:
            train = bool(self.models["model"].training)
            videos = [
                self._gpu_preprocess_dense_video(v, train=train)
                for v in videos
            ]
        else:
            videos = [v.to(device=device, non_blocking=True) for v in videos]
        target = torch.stack(
            [v.to(device=device, dtype=torch.float32) for v in videos], dim=0)
        self._last_dense_preprocess_s = perf_counter() - t_pre
        self._memory_profile_stage("after_dense_preprocess")

        sparse_videos = videos
        if self.sparse_build_dtype is not None:
            sparse_videos = [
                v.to(device=device, dtype=self.sparse_build_dtype)
                for v in sparse_videos
            ]

        t_sparse = perf_counter()
        device_ctx = torch.cuda.device(
            device) if device.type == "cuda" else nullcontext()
        autocast_ctx = (torch.autocast(device_type="cuda", enabled=False)
                        if device.type == "cuda" else nullcontext())
        with torch.no_grad(), device_ctx, autocast_ctx:
            model_input = self._build_sparse_model_input(sparse_videos, device)
        _sync_if_cuda(device)
        self._last_sparse_build_s = perf_counter() - t_sparse
        self._memory_profile_stage("after_sparse_build")

        if (self.sparse_profile_interval > 0
                and self.step % self.sparse_profile_interval == 0
                and device.type == "cuda" and self.is_master):
            tokens = int(model_input.meta.batch_n_token.sum().item())
            alloc = torch.cuda.memory_allocated(device) / (1024**2)
            peak = torch.cuda.max_memory_allocated(device) / (1024**2)
            reserved = torch.cuda.memory_reserved(device) / (1024**2)
            print(
                f"[sparse build] step={self.step} tokens={tokens} "
                f"alloc={alloc:.1f}MiB peak={peak:.1f}MiB reserved={reserved:.1f}MiB",
                flush=True,
            )
        return target, model_input

    def run_snapshot(self, num_samples, batch_size=4, verbose=False, **kwargs):
        return {}

    def on_training_start(self):
        return

    def on_training_end(self):
        self.evaluate()
