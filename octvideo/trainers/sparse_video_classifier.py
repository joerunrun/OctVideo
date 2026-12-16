from __future__ import annotations

import math
import random
from contextlib import nullcontext
from functools import partial
from time import perf_counter
from typing import Literal, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torchvision.transforms import InterpolationMode, RandAugment

from octvideo.representations.sparse_video import SparseVideo, SparseVideoModelInput
from playground.trainers.classifier import ClassifierTrainer, _topk_acc


def _dtype_from_name(name: str | None) -> torch.dtype | None:
    if name is None:
        return None
    if isinstance(name, torch.dtype):
        return name
    vals = {
        "fp32": torch.float32,
        "float32": torch.float32,
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
    }
    if name not in vals:
        raise ValueError(f"unsupported sparse_build_dtype={name!r}.")
    return vals[name]


def _batch_token_counts(image: SparseVideoModelInput) -> torch.Tensor | None:
    batch_n_token = getattr(getattr(image, "meta", None), "batch_n_token", None)
    if batch_n_token is None:
        return None
    return batch_n_token.reshape(-1).float()


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class SparseVideoClassifierTrainer(ClassifierTrainer):
    """Build sparse video inputs on the rank-local GPU, outside DataLoader workers."""

    def __init__(
        self,
        *args,
        sparse_patch_size: Tuple[int, int, int],
        sparse_depth: int,
        sparse_full_depth: int = 1,
        sparse_error_threshold: float | Sequence[float] = 0.0,
        sparse_error_norm: Literal["max", "mse"] = "max",
        sparse_feature_mode: str = "rgb_grad12",
        sparse_build_mode: str = "top_down",
        sparse_merge_eval_chunk_size: int | None = None,
        sparse_token_order: str = "hierarchical",
        sparse_include_fit_error: bool = False,
        sparse_build_dtype: str | torch.dtype | None = None,
        sparse_profile_interval: int = 0,
        learned_residual_delay_epochs: int = 5,
        dense_preprocess_on_gpu: bool = False,
        label_smoothing: float = 0.0,
        gpu_color_jitter_prob: float = 0.0,
        gpu_color_jitter_brightness: float = 0.0,
        gpu_color_jitter_contrast: float = 0.0,
        gpu_color_jitter_saturation: float = 0.0,
        gpu_random_erasing_prob: float = 0.0,
        train_aug_repeats: int = 1,
        gpu_rand_augment: bool = False,
        gpu_rand_augment_num_ops: int = 4,
        gpu_rand_augment_magnitude: int = 7,
        test_style_train_prob: float = 0.0,
        eval_view_batch_size: int = 4,
        mixup_alpha: float = 0.0,
        cutmix_alpha: float = 0.0,
        mixup_prob: float = 0.0,
        mixup_switch_prob: float = 0.5,
        num_classes: int = 400,
        **kwargs,
    ) -> None:
        self.sparse_patch_size = tuple(int(v) for v in sparse_patch_size)
        self.sparse_depth = int(sparse_depth)
        self.sparse_full_depth = int(sparse_full_depth)
        self.sparse_error_threshold = sparse_error_threshold
        self.sparse_error_norm = sparse_error_norm
        self.sparse_feature_mode = sparse_feature_mode
        self.sparse_build_mode = sparse_build_mode
        self.sparse_merge_eval_chunk_size = (
            None if sparse_merge_eval_chunk_size is None else int(sparse_merge_eval_chunk_size)
        )
        self.sparse_token_order = sparse_token_order
        self.sparse_include_fit_error = bool(sparse_include_fit_error)
        self.sparse_build_dtype = _dtype_from_name(sparse_build_dtype)
        self.sparse_profile_interval = int(sparse_profile_interval)
        self.learned_residual_delay_epochs = int(learned_residual_delay_epochs)
        if self.learned_residual_delay_epochs < 0:
            raise ValueError(
                "learned_residual_delay_epochs must be non-negative, "
                f"got {learned_residual_delay_epochs}."
            )
        self.dense_preprocess_on_gpu = bool(dense_preprocess_on_gpu)
        self.label_smoothing = float(label_smoothing)
        self.gpu_color_jitter_prob = float(gpu_color_jitter_prob)
        self.gpu_color_jitter_brightness = float(gpu_color_jitter_brightness)
        self.gpu_color_jitter_contrast = float(gpu_color_jitter_contrast)
        self.gpu_color_jitter_saturation = float(gpu_color_jitter_saturation)
        self.gpu_random_erasing_prob = float(gpu_random_erasing_prob)
        self.train_aug_repeats = int(train_aug_repeats)
        self.gpu_rand_augment = bool(gpu_rand_augment)
        self.eval_view_batch_size = int(eval_view_batch_size)
        self.test_style_train_prob = float(test_style_train_prob)
        self.mixup_alpha = float(mixup_alpha)
        self.cutmix_alpha = float(cutmix_alpha)
        self.mixup_prob = float(mixup_prob)
        self.mixup_switch_prob = float(mixup_switch_prob)
        self.num_classes = int(num_classes)
        self._rand_augment = RandAugment(
            num_ops=int(gpu_rand_augment_num_ops),
            magnitude=int(gpu_rand_augment_magnitude),
            interpolation=InterpolationMode.BILINEAR,
        )
        if self.train_aug_repeats < 1:
            raise ValueError("train_aug_repeats must be at least 1.")
        if self.eval_view_batch_size < 1:
            raise ValueError("eval_view_batch_size must be at least 1.")
        if self.num_classes < 2:
            raise ValueError("num_classes must be at least 2.")
        if not 0.0 <= self.label_smoothing <= 1.0:
            raise ValueError(f"label_smoothing must be in [0, 1], got {self.label_smoothing}.")
        for name in (
            "gpu_color_jitter_prob",
            "gpu_random_erasing_prob",
            "test_style_train_prob",
            "mixup_prob",
            "mixup_switch_prob",
        ):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}.")
        for name in (
            "gpu_color_jitter_brightness",
            "gpu_color_jitter_contrast",
            "gpu_color_jitter_saturation",
        ):
            value = getattr(self, name)
            if value < 0.0:
                raise ValueError(f"{name} must be non-negative, got {value}.")
        super().__init__(*args, **kwargs)
        self._initialize_dense_token_activation()

    def _smooth_one_hot(self, label: torch.Tensor) -> torch.Tensor:
        off = self.label_smoothing / self.num_classes
        on = 1.0 - self.label_smoothing + off
        return torch.full(
            (label.shape[0], self.num_classes),
            off,
            device=label.device,
            dtype=torch.float32,
        ).scatter_(1, label.long().view(-1, 1), on)

    def _mix_dense_batch(
        self,
        videos: torch.Tensor,
        labels: torch.Tensor,
        eligible_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        targets = self._smooth_one_hot(labels)

        # Keep deterministic test-style views clean when mixed preprocessing is used.
        if eligible_mask is not None:
            eligible_mask = eligible_mask.to(device=videos.device, dtype=torch.bool).reshape(-1)
            if eligible_mask.numel() != videos.shape[0]:
                raise ValueError(
                    "eligible_mask length must match the dense batch size: "
                    f"{eligible_mask.numel()} vs {videos.shape[0]}"
                )
            eligible_indices = eligible_mask.nonzero(as_tuple=False).flatten()
            if eligible_indices.numel() < 2:
                return videos, targets
            mixed_videos, mixed_targets = self._mix_dense_batch(
                videos.index_select(0, eligible_indices),
                labels.index_select(0, eligible_indices),
            )
            videos = videos.clone()
            targets = targets.clone()
            videos.index_copy_(0, eligible_indices, mixed_videos)
            targets.index_copy_(0, eligible_indices, mixed_targets)
            return videos, targets

        if self.mixup_prob <= 0.0 or random.random() >= self.mixup_prob:
            return videos, targets
        use_cutmix = self.cutmix_alpha > 0.0 and (
            self.mixup_alpha <= 0.0 or random.random() < self.mixup_switch_prob
        )
        alpha = self.cutmix_alpha if use_cutmix else self.mixup_alpha
        if alpha <= 0.0:
            return videos, targets
        lam = float(torch.distributions.Beta(alpha, alpha).sample().item())
        paired_videos = videos.flip(0)
        paired_targets = targets.flip(0)
        if use_cutmix:
            height, width = videos.shape[-2:]
            ratio = math.sqrt(max(0.0, 1.0 - lam))
            cut_h, cut_w = int(height * ratio), int(width * ratio)
            center_y = random.randrange(height)
            center_x = random.randrange(width)
            y0 = max(0, center_y - cut_h // 2)
            y1 = min(height, center_y + cut_h // 2)
            x0 = max(0, center_x - cut_w // 2)
            x1 = min(width, center_x + cut_w // 2)
            videos = videos.clone()
            videos[..., y0:y1, x0:x1] = paired_videos[..., y0:y1, x0:x1]
            lam = 1.0 - ((y1 - y0) * (x1 - x0)) / float(height * width)
        else:
            videos = videos * lam + paired_videos * (1.0 - lam)
        return videos, targets * lam + paired_targets * (1.0 - lam)

    def _status_keys_for_log_detail(self):
        core = {
            "acc",
            "top5_acc",
            "lr",
            "grad_norm",
            "avg_tokens",
            "tokens/stage0",
            "tokens/stage1",
            "tokens/stage2",
            "learned_residual_active",
            "learned_residual_activation_epoch",
            "test_style_fraction",
        }
        timing = core | {
            "time_load_data",
            "time_training_losses",
            "time_backward",
            "time_optimizer",
            "time_optimizer_muon",
            "time_optimizer_adamw",
            "dense_preprocess_s",
            "sparse_build_s",
            "sparse_forward_s",
        }
        if self.log_detail == "core":
            return core
        if self.log_detail == "timing":
            return timing
        return None

    def _state_dicts_to_master_params(self, master_params, state_dicts):
        merged_state_dicts = {}
        for model_name, state_dict in state_dicts.items():
            model = self.models[model_name]
            current = model.state_dict()
            unexpected = set(state_dict) - set(current)
            if unexpected:
                raise RuntimeError(
                    f"checkpoint for {model_name!r} has unexpected keys: "
                    f"{sorted(unexpected)}."
                )
            mismatched = [
                key
                for key in set(current) & set(state_dict)
                if current[key].shape != state_dict[key].shape
            ]
            if mismatched:
                raise RuntimeError(
                    f"checkpoint for {model_name!r} has shape-mismatched keys: "
                    f"{sorted(mismatched)}."
                )
            missing = set(current) - set(state_dict)
            allowed = all(
                key == "dense_token_activation_epoch"
                or key.startswith("dense_token_encoder.")
                for key in missing
            )
            if missing and not allowed:
                raise RuntimeError(
                    f"checkpoint for {model_name!r} is missing non-residual keys: "
                    f"{sorted(missing)}."
                )
            merged = dict(current)
            merged.update(state_dict)
            merged_state_dicts[model_name] = merged
        return super()._state_dicts_to_master_params(master_params, merged_state_dicts)

    def _dense_preprocess_dataset(self, train: bool):
        if train or self.val_dataset is None:
            return self.dataset
        return self.val_dataset

    def _dense_target_hw(self, train: bool) -> tuple[int, int]:
        ds = self._dense_preprocess_dataset(train)
        hw = getattr(ds, "hw", None)
        if hw is None:
            raise ValueError("dense_preprocess_on_gpu requires dataset.hw to infer target spatial size.")
        return (int(hw[0]), int(hw[1]))

    def _dense_resize_short_side(self, train: bool) -> int:
        ds = self._dense_preprocess_dataset(train)
        fallback = max(1, int(math.ceil(max(self._dense_target_hw(train)) * 256 / 224)))
        return int(getattr(ds, "train_val_resize_short_side", fallback))

    def _random_resized_crop_params(
        self,
        height: int,
        width: int,
        *,
        scale: tuple[float, float] = (0.08, 1.0),
        ratio: tuple[float, float] = (3.0 / 4.0, 4.0 / 3.0),
    ) -> tuple[int, int, int, int]:
        area = float(height * width)
        log_ratio = (math.log(ratio[0]), math.log(ratio[1]))
        for _ in range(10):
            target_area = area * random.uniform(scale[0], scale[1])
            aspect = math.exp(random.uniform(log_ratio[0], log_ratio[1]))
            crop_w = int(round(math.sqrt(target_area * aspect)))
            crop_h = int(round(math.sqrt(target_area / aspect)))
            if 0 < crop_h <= height and 0 < crop_w <= width:
                top = random.randint(0, height - crop_h)
                left = random.randint(0, width - crop_w)
                return top, left, crop_h, crop_w

        in_ratio = width / height
        if in_ratio < ratio[0]:
            crop_w = width
            crop_h = int(round(crop_w / ratio[0]))
        elif in_ratio > ratio[1]:
            crop_h = height
            crop_w = int(round(crop_h * ratio[1]))
        else:
            crop_h = height
            crop_w = width
        top = (height - crop_h) // 2
        left = (width - crop_w) // 2
        return top, left, crop_h, crop_w

    @staticmethod
    def _jitter_factor(strength: float) -> float:
        strength = max(0.0, float(strength))
        return random.uniform(max(0.0, 1.0 - strength), 1.0 + strength)

    def _gpu_color_jitter(self, x: torch.Tensor) -> torch.Tensor:
        if self.gpu_color_jitter_prob <= 0.0 or random.random() >= self.gpu_color_jitter_prob:
            return x

        transforms = []
        if self.gpu_color_jitter_brightness > 0.0:
            transforms.append("brightness")
        if self.gpu_color_jitter_contrast > 0.0:
            transforms.append("contrast")
        if self.gpu_color_jitter_saturation > 0.0:
            transforms.append("saturation")
        random.shuffle(transforms)

        for transform in transforms:
            if transform == "brightness":
                x = x * self._jitter_factor(self.gpu_color_jitter_brightness)
            elif transform == "contrast":
                mean = x.mean(dim=(0, 1, 2, 3), keepdim=True)
                x = (x - mean) * self._jitter_factor(self.gpu_color_jitter_contrast) + mean
            elif transform == "saturation":
                gray = (
                    0.2989 * x[:, 0:1]
                    + 0.5870 * x[:, 1:2]
                    + 0.1140 * x[:, 2:3]
                )
                x = (x - gray) * self._jitter_factor(self.gpu_color_jitter_saturation) + gray
        return x.clamp_(0.0, 255.0)

    def _gpu_random_erasing(self, x: torch.Tensor) -> torch.Tensor:
        if self.gpu_random_erasing_prob <= 0.0 or random.random() >= self.gpu_random_erasing_prob:
            return x

        _, _, height, width = x.shape
        area = float(height * width)
        erase_scale = (0.02, 0.33)
        erase_ratio = (0.3, 3.3)
        log_ratio = (math.log(erase_ratio[0]), math.log(erase_ratio[1]))
        for _ in range(10):
            target_area = area * random.uniform(erase_scale[0], erase_scale[1])
            aspect = math.exp(random.uniform(log_ratio[0], log_ratio[1]))
            erase_h = int(round(math.sqrt(target_area / aspect)))
            erase_w = int(round(math.sqrt(target_area * aspect)))
            if 0 < erase_h < height and 0 < erase_w < width:
                top = random.randint(0, height - erase_h)
                left = random.randint(0, width - erase_w)
                mean = x.new_tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)
                std = x.new_tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)
                fill = (
                    torch.randn(
                        (x.shape[0], 3, erase_h, erase_w),
                        device=x.device,
                        dtype=x.dtype,
                    )
                    * std
                    + mean
                ).clamp_(0.0, 255.0)
                x[:, :, top : top + erase_h, left : left + erase_w] = fill
                break
        return x

    def _gpu_preprocess_dense_video(self, video: torch.Tensor, *, train: bool) -> torch.Tensor:
        device = torch.device(self.device)
        target_h, target_w = self._dense_target_hw(train)
        if video.ndim != 4:
            raise ValueError(f"expected dense video with shape (C,T,H,W), got {tuple(video.shape)}.")
        if int(video.shape[0]) != 3:
            raise ValueError(f"expected RGB dense video with C=3, got shape {tuple(video.shape)}.")

        x = video.to(device=device, non_blocking=True)
        x = x.permute(1, 0, 2, 3).contiguous()
        if train and self.gpu_rand_augment:
            if x.dtype != torch.uint8:
                x = x.clamp(0, 255).to(dtype=torch.uint8)
            x = self._rand_augment(x)
        if x.dtype != torch.float32:
            x = x.to(dtype=torch.float32)
        _, _, height, width = x.shape

        if train:
            top, left, crop_h, crop_w = self._random_resized_crop_params(
                int(height),
                int(width),
            )
            x = x[:, :, top : top + crop_h, left : left + crop_w]
            x = F.interpolate(x, size=(target_h, target_w), mode="bilinear", align_corners=False)
            if random.random() < 0.5:
                x = torch.flip(x, dims=(-1,))
            x = self._gpu_color_jitter(x)
            x = self._gpu_random_erasing(x)
        else:
            resize_short = self._dense_resize_short_side(train)
            scale = float(resize_short) / float(max(1, min(int(height), int(width))))
            new_h = max(target_h, int(round(float(height) * scale)))
            new_w = max(target_w, int(round(float(width) * scale)))
            x = F.interpolate(x, size=(new_h, new_w), mode="bilinear", align_corners=False)
            top = max(0, (new_h - target_h) // 2)
            left = max(0, (new_w - target_w) // 2)
            x = x[:, :, top : top + target_h, left : left + target_w]

        x = x.permute(1, 0, 2, 3).contiguous()
        mean = torch.tensor([123.675, 116.28, 103.53], device=device, dtype=x.dtype).view(3, 1, 1, 1)
        std = torch.tensor([58.395, 57.12, 57.375], device=device, dtype=x.dtype).view(3, 1, 1, 1)
        return (x - mean) / std

    def _build_sparse_model_input(
        self,
        videos: list[torch.Tensor],
        device: torch.device,
    ) -> SparseVideoModelInput:
        sparse = SparseVideo.from_videos(
            videos,
            patch_size=self.sparse_patch_size,
            depth=self.sparse_depth,
            full_depth=self.sparse_full_depth,
            error_threshold=self.sparse_error_threshold,
            error_norm=self.sparse_error_norm,
            feature_mode=self.sparse_feature_mode,
            build_mode=self.sparse_build_mode,
            device=str(device),
            merge_eval_chunk_size=self.sparse_merge_eval_chunk_size,
        )
        try:
            return sparse.build_model_input(
                token_order=self.sparse_token_order,
                include_fit_error=self.sparse_include_fit_error,
            )
        finally:
            del sparse

    def _set_model_input_batch_context(self, batch: dict) -> None:
        """Optional hook for token builders that need non-model batch metadata."""

    def _clear_model_input_batch_context(self) -> None:
        """Clear metadata installed by :meth:`_set_model_input_batch_context`."""

    def _dense_to_sparse_model_input_and_videos(
        self,
        image: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
        label: torch.Tensor | None = None,
        *,
        apply_preprocess: bool = True,
    ) -> tuple[SparseVideoModelInput, list[torch.Tensor], torch.Tensor | None, torch.Tensor | None]:
        device = torch.device(self.device)
        _sync_if_cuda(device)
        if device.type == "cuda":
            torch.cuda.set_device(device)
            torch.cuda.reset_peak_memory_stats(device)

        if torch.is_tensor(image):
            if image.ndim == 4:
                videos = [image.detach()]
            elif image.ndim == 5:
                videos = [x.detach() for x in image.unbind(0)]
            else:
                raise ValueError(
                    f"expected dense video image with shape (C,T,H,W) or (B,C,T,H,W), got {tuple(image.shape)}."
                )
        elif isinstance(image, (list, tuple)):
            if not image:
                raise ValueError("received an empty dense video batch.")
            if any(not torch.is_tensor(video) or video.ndim != 4 for video in image):
                raise ValueError(
                    "expected a list of dense videos with shape (C,T,H,W), "
                    f"got {[tuple(video.shape) if torch.is_tensor(video) else type(video).__name__ for video in image]}"
                )
            videos = [video.detach() for video in image]
        else:
            raise TypeError(
                "expected dense video batch as a tensor or list of tensors, "
                f"got {type(image).__name__}."
            )

        train = bool(self.models["model"].training)
        hard_labels = label
        if train and self.train_aug_repeats > 1:
            videos = [video for video in videos for _ in range(self.train_aug_repeats)]
            if label is not None:
                hard_labels = label.repeat_interleave(self.train_aug_repeats)

        test_style_mask = None
        if train and self.test_style_train_prob > 0.0:
            test_style_mask = [
                random.random() < self.test_style_train_prob for _ in videos
            ]

        t_pre = perf_counter()
        if self.dense_preprocess_on_gpu and apply_preprocess:
            preprocess_train_flags = [
                train
                if test_style_mask is None
                else train and not bool(test_style_mask[index])
                for index in range(len(videos))
            ]
            videos = [
                self._gpu_preprocess_dense_video(
                    v,
                    train=preprocess_train_flags[index],
                )
                for index, v in enumerate(videos)
            ]
        dense_videos = [v.to(device=device, dtype=torch.float32) for v in videos]
        targets = None
        if train and hard_labels is not None and (self.mixup_alpha > 0.0 or self.cutmix_alpha > 0.0):
            dense_batch, targets = self._mix_dense_batch(
                torch.stack(dense_videos, dim=0),
                hard_labels,
                eligible_mask=(
                    None
                    if test_style_mask is None
                    else torch.tensor(
                        [not value for value in test_style_mask],
                        device=device,
                        dtype=torch.bool,
                    )
                ),
            )
            dense_videos = list(dense_batch.unbind(0))
        self._last_test_style_fraction = (
            float(sum(test_style_mask)) / len(test_style_mask)
            if test_style_mask
            else 0.0
        )
        self._last_dense_preprocess_s = perf_counter() - t_pre

        if self.sparse_build_dtype is not None:
            videos = [v.to(device=device, dtype=self.sparse_build_dtype) for v in dense_videos]
        else:
            videos = dense_videos

        t_sparse = perf_counter()
        device_ctx = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
        autocast_ctx = (
            torch.autocast(device_type="cuda", enabled=False)
            if device.type == "cuda"
            else nullcontext()
        )
        with torch.no_grad(), device_ctx, autocast_ctx:
            model_input = self._build_sparse_model_input(videos, device)
        _sync_if_cuda(device)
        self._last_sparse_build_s = perf_counter() - t_sparse

        if (
            self.sparse_profile_interval > 0
            and self.step % self.sparse_profile_interval == 0
            and device.type == "cuda"
            and self.is_master
        ):
            tokens = int(model_input.meta.batch_n_token.sum().item())
            alloc = torch.cuda.memory_allocated(device) / (1024**2)
            peak = torch.cuda.max_memory_allocated(device) / (1024**2)
            reserved = torch.cuda.memory_reserved(device) / (1024**2)
            print(
                f"[sparse build] step={self.step} tokens={tokens} "
                f"alloc={alloc:.1f}MiB peak={peak:.1f}MiB reserved={reserved:.1f}MiB",
                flush=True,
            )
        return model_input, dense_videos, targets, hard_labels

    @staticmethod
    def _base_model(model):
        return model.module if hasattr(model, "module") else model

    def _initialize_dense_token_activation(self) -> None:
        model = self.models["model"]
        if not bool(getattr(model, "requires_dense_video", False)):
            return
        activation = int(model.dense_token_activation_epoch.item())
        if activation < 0:
            current_epoch = int(self.epoch or 0)
            model.set_dense_token_activation_epoch(
                current_epoch + self.learned_residual_delay_epochs
            )
        model.set_current_epoch(int(self.epoch or 0))

    def _forward_classifier(
        self,
        model,
        sparse_input: SparseVideoModelInput,
        dense_videos: list[torch.Tensor],
    ) -> torch.Tensor:
        base_model = self._base_model(model)
        setter = getattr(base_model, "set_current_epoch", None)
        if callable(setter):
            setter(int(self.epoch or 0))
        if bool(getattr(base_model, "requires_dense_video", False)):
            return model(sparse_input, video=torch.stack(dense_videos, dim=0))
        return model(sparse_input)

    def training_losses(
        self,
        image: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
        label: torch.Tensor,
    ):
        image, videos, targets, hard_labels = self._dense_to_sparse_model_input_and_videos(
            image, label
        )
        model = self.training_models["model"]
        device = torch.device(self.device)
        _sync_if_cuda(device)
        t0 = perf_counter()
        logits = self._forward_classifier(model, image, videos)
        _sync_if_cuda(device)
        self._last_sparse_forward_s = perf_counter() - t0
        if targets is None:
            loss = F.cross_entropy(logits, hard_labels, label_smoothing=self.label_smoothing)
        else:
            loss = -(targets.to(dtype=logits.dtype) * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
        acc = (logits.argmax(1) == hard_labels).float().mean()
        status = {
            "acc": acc,
            "top5_acc": _topk_acc(logits, hard_labels, 5),
            "test_style_fraction": getattr(self, "_last_test_style_fraction", 0.0),
            "dense_preprocess_s": getattr(self, "_last_dense_preprocess_s", 0.0),
            "sparse_build_s": getattr(self, "_last_sparse_build_s", 0.0),
            "sparse_forward_s": getattr(self, "_last_sparse_forward_s", 0.0),
        }
        base_model = model.module if hasattr(model, "module") else model
        if bool(getattr(base_model, "requires_dense_video", False)):
            status["learned_residual_active"] = float(
                base_model.dense_token_residual_is_active()
            )
            status["learned_residual_activation_epoch"] = float(
                base_model.dense_token_activation_epoch.item()
            )
        stage_counts = getattr(base_model, "last_stage_token_counts", None)
        if stage_counts is not None:
            for i, count in enumerate(stage_counts[:3]):
                status[f"tokens/stage{i}"] = float(count)
        token_counts = _batch_token_counts(image)
        if token_counts is not None:
            status["avg_tokens"] = token_counts.mean()
        return {"loss": loss}, status

    @torch.no_grad()
    def evaluate(self, **kwargs):
        if self.val_dataset is None or not hasattr(self, "val_dataloader"):
            return
        model = self.models["model"]
        model.eval()
        correct1 = correct5 = total = 0
        loss_sum = 0.0
        token_sum = 0.0
        token_count = 0
        amp_context = (
            partial(torch.autocast, device_type="cuda", dtype=self.mix_precision_dtype)
            if self.mix_precision_mode == "amp"
            else nullcontext
        )
        with amp_context():
            for batch in self.val_dataloader:
                image = batch["image"]
                if torch.is_tensor(image):
                    image = image.to(self.device, non_blocking=True)
                else:
                    image = [video.to(self.device, non_blocking=True) for video in image]
                label = batch["label"].to(self.device, non_blocking=True)
                multi_view = torch.is_tensor(image) and image.ndim == 6
                expanded_sample_index = None
                if multi_view:
                    batch_size, num_views = int(image.shape[0]), int(image.shape[1])
                    if label.ndim != 1 or int(label.shape[0]) != batch_size:
                        raise ValueError(
                            "multi-view UCF101 labels must have shape (batch,), "
                            f"got image={tuple(image.shape)}, label={tuple(label.shape)}"
                        )
                    image = image.reshape(batch_size * num_views, *image.shape[2:]).contiguous()
                    if torch.is_tensor(batch.get("sample_index")):
                        # Give each view a stable expanded sample index.
                        sample_index = batch["sample_index"].to(dtype=torch.long).reshape(-1, 1)
                        view_index = torch.arange(
                            num_views,
                            dtype=torch.long,
                            device=sample_index.device,
                        ).view(1, -1)
                        expanded_sample_index = (
                            sample_index * num_views + view_index
                        ).reshape(-1)

                logits_parts = []
                if multi_view:
                    view_ranges = range(
                        0,
                        batch_size * num_views,
                        self.eval_view_batch_size,
                    )
                else:
                    view_ranges = (0,)
                for view_start in view_ranges:
                    view_end = (
                        min(batch_size * num_views, view_start + self.eval_view_batch_size)
                        if multi_view
                        else None
                    )
                    view_image = image[view_start:view_end] if multi_view else image
                    context_batch = batch
                    if multi_view and expanded_sample_index is not None:
                        context_batch = dict(batch)
                        context_batch["sample_index"] = expanded_sample_index[view_start:view_end]
                    self._set_model_input_batch_context(context_batch)
                    try:
                        view_input, videos, _, _ = self._dense_to_sparse_model_input_and_videos(
                            view_image,
                            apply_preprocess=not multi_view,
                        )
                    finally:
                        self._clear_model_input_batch_context()
                    logits_parts.append(self._forward_classifier(model, view_input, videos))
                    token_counts = _batch_token_counts(view_input)
                    if token_counts is not None:
                        token_sum += token_counts.sum().item()
                        token_count += token_counts.numel()
                    del view_input, videos, view_image

                logits = torch.cat(logits_parts, dim=0) if multi_view else logits_parts[0]
                if multi_view:
                    if int(logits.shape[0]) != batch_size * num_views:
                        raise RuntimeError(
                            "multi-view classifier output has an unexpected batch size: "
                            f"{logits.shape[0]} vs {batch_size * num_views}"
                        )
                    # Match Video Swin's average_clips='prob': aggregate class
                    # probabilities, not logits, across temporal/spatial views.
                    view_probabilities = logits.float().softmax(dim=1).reshape(
                        batch_size, num_views, -1
                    )
                    scores = view_probabilities.mean(dim=1)
                    loss = F.nll_loss(scores.clamp_min(1e-12).log(), label)
                else:
                    scores = logits
                    loss = F.cross_entropy(scores, label)
                loss_sum += float(loss.item()) * label.size(0)
                pred = scores.argmax(1)
                correct1 += (pred == label).sum().item()
                correct5 += scores.topk(min(5, scores.shape[1]), dim=1).indices.eq(
                    label.view(-1, 1)
                ).any(dim=1).sum().item()
                total += label.size(0)
        model.train()

        stats = torch.tensor(
            [loss_sum, correct1, correct5, total, token_sum, token_count],
            device=self.device,
            dtype=torch.float64,
        )
        if dist.is_initialized():
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)

        loss_sum, correct1, correct5, total, token_sum, token_count = stats.tolist()
        val_loss = loss_sum / total if total > 0 else 0.0
        acc = correct1 / total if total > 0 else 0.0
        top5_acc = correct5 / total if total > 0 else 0.0
        avg_tokens = token_sum / token_count if token_count > 0 else None
        if self.is_master:
            msg = (
                f"\n[Step {self.step}] Val Accuracy: loss={val_loss:.6f}, "
                f"top1={acc:.4f}, "
                f"top5={top5_acc:.4f} ({int(correct1)}/{int(total)})"
            )
            if avg_tokens is not None:
                msg += f", avg_tokens={avg_tokens:.1f}"
            print(msg)
            self.writer.add_scalar("val/loss", val_loss, self.step)
            self.writer.add_scalar("val/accuracy", acc, self.step)
            self.writer.add_scalar("val/top5_acc", top5_acc, self.step)
            if avg_tokens is not None:
                self.writer.add_scalar("val/avg_tokens", avg_tokens, self.step)
