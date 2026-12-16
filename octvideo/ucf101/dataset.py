"""MMAction2-backed UCF101 video dataset used by OctVideo experiments."""

from __future__ import annotations

import math
import os.path as osp
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

def _normalize_thw(thw: Any) -> tuple[int, int, int]:
    if not isinstance(thw, (list, tuple)) or len(thw) != 3:
        raise ValueError(f"expected thw=(T,H,W), got {thw!r}")
    values = tuple(int(value) for value in thw)
    if min(values) <= 0:
        raise ValueError(f"thw values must be positive, got {values}")
    return values


def _to_mmaction_wh(hw: tuple[int, int]) -> tuple[int, int]:
    return (int(hw[1]), int(hw[0]))


def _build_video_dataset(dataset_cfg: dict[str, Any]) -> Dataset:
    from mmaction.registry import DATASETS
    from mmengine.registry import init_default_scope

    init_default_scope("mmaction")
    return DATASETS.build(dataset_cfg)


class UCF101TorchDataset(Dataset):
    """Read an official UCF101 recognition split from compressed AVI videos."""

    def __init__(
        self,
        root: str,
        *,
        take: int = -1,
        split: str = "train",
        official_split: int = 1,
        thw: tuple[int, int, int] = (32, 256, 256),
        reduce_mode: str = "mean",
        frame_interval: int = 2,
        train_num_clips: int = 1,
        val_num_clips: int = 1,
        test_num_clips: int = 4,
        file_client_io_backend: str = "disk",
        mp4_decode_only: bool = True,
        return_views: bool = False,
    ) -> None:
        super().__init__()
        split = str(split).lower()
        if split not in {"train", "val", "test"}:
            raise ValueError(f"unsupported UCF101 split: {split!r}")
        if int(official_split) not in {1, 2, 3}:
            raise ValueError(f"official_split must be 1, 2, or 3, got {official_split}")
        if int(frame_interval) <= 0:
            raise ValueError(f"frame_interval must be positive, got {frame_interval}")
        if min(int(train_num_clips), int(val_num_clips), int(test_num_clips)) <= 0:
            raise ValueError("train_num_clips, val_num_clips, and test_num_clips must be positive")

        self.root = osp.abspath(str(root))
        self.split = split
        self.official_split = int(official_split)
        self.thw = _normalize_thw(thw)
        self.clip_len = int(self.thw[0])
        self.hw = (int(self.thw[1]), int(self.thw[2]))
        self.reduce_mode = str(reduce_mode)
        self.frame_interval = int(frame_interval)
        self.train_num_clips = int(train_num_clips)
        self.val_num_clips = int(val_num_clips)
        self.test_num_clips = int(test_num_clips)
        self.mp4_decode_only = bool(mp4_decode_only)
        self.return_views = bool(return_views)
        # The decode-only test pipeline materializes Resize + ThreeCrop before
        # returning the sample.  The generic evaluator uses this flag to avoid
        # applying the spatial view transform a second time.
        self.materializes_spatial_views = bool(
            self.mp4_decode_only and split != "train" and self.return_views
        )
        self.take = int(take)
        self._mmaction_hw = _to_mmaction_wh(self.hw)
        self.train_val_resize_short_side = max(
            1, int(math.ceil(max(self.hw) * 256 / 224))
        )
        self.test_resize_short_side = int(max(self.hw))

        video_root = osp.join(self.root, "UCF-101")
        annotation_kind = "train" if split == "train" else "val"
        annotation_file = osp.join(
            self.root, "annotations", f"{annotation_kind}_split{self.official_split}.txt"
        )
        missing = [path for path in (video_root, annotation_file) if not osp.exists(path)]
        if missing:
            formatted = "\n".join(f"  - {path}" for path in missing)
            raise FileNotFoundError(
                f"UCF101 is not prepared; missing:\n{formatted}\n"
                "Run `python -m octvideo.ucf101.prepare` first."
            )

        if split == "train":
            sample = dict(
                type="SampleFrames",
                clip_len=self.clip_len,
                frame_interval=self.frame_interval,
                num_clips=self.train_num_clips,
                out_of_bound_opt="loop",
            )
        else:
            num_clips = self.val_num_clips if split == "val" else self.test_num_clips
            sample = dict(
                type="SampleFrames",
                clip_len=self.clip_len,
                frame_interval=self.frame_interval,
                num_clips=num_clips,
                out_of_bound_opt="loop",
                test_mode=True,
            )

        file_client_args = dict(io_backend=file_client_io_backend)
        if self.mp4_decode_only:
            if split != "train" and self.return_views:
                # Keep the decoded values in uint8 so the dataset remains a
                # decode-only source, but materialize the deterministic test
                # views before normalization in __getitem__.
                pipeline = [
                    dict(type="DecordInit", **file_client_args),
                    sample,
                    dict(type="DecordDecode"),
                    dict(type="Resize", scale=(-1, self.test_resize_short_side)),
                    dict(type="ThreeCrop", crop_size=self._mmaction_hw),
                    dict(type="FormatShape", input_format="NCTHW"),
                    dict(type="PackActionInputs"),
                ]
            else:
                pipeline = [
                    dict(type="DecordInit", **file_client_args),
                    sample,
                    dict(type="DecordDecode"),
                    dict(type="FormatShape", input_format="NCTHW"),
                    dict(type="PackActionInputs"),
                ]
        elif split == "train":
            pipeline = [
                dict(type="DecordInit", **file_client_args),
                sample,
                dict(type="DecordDecode"),
                dict(type="Resize", scale=(-1, self.train_val_resize_short_side)),
                dict(type="RandomResizedCrop"),
                dict(type="Resize", scale=self._mmaction_hw, keep_ratio=False),
                dict(type="Flip", flip_ratio=0.5),
                dict(type="FormatShape", input_format="NCTHW"),
                dict(type="PackActionInputs"),
            ]
        elif split == "val":
            pipeline = [
                dict(type="DecordInit", **file_client_args),
                sample,
                dict(type="DecordDecode"),
                dict(type="Resize", scale=(-1, self.train_val_resize_short_side)),
                dict(type="CenterCrop", crop_size=self._mmaction_hw),
                dict(type="FormatShape", input_format="NCTHW"),
                dict(type="PackActionInputs"),
            ]
        else:
            pipeline = [
                dict(type="DecordInit", **file_client_args),
                sample,
                dict(type="DecordDecode"),
                dict(type="Resize", scale=(-1, self.test_resize_short_side)),
                dict(type="ThreeCrop", crop_size=self._mmaction_hw),
                dict(type="FormatShape", input_format="NCTHW"),
                dict(type="PackActionInputs"),
            ]

        dataset_cfg = dict(
            type="VideoDataset",
            ann_file=annotation_file,
            data_prefix=dict(video=video_root),
            pipeline=pipeline,
            test_mode=split != "train",
        )
        self._inner = _build_video_dataset(dataset_cfg)
        if self.take != -1:
            if self.take < 0:
                raise ValueError(f"take must be -1 or non-negative, got {self.take}")
            self._inner = torch.utils.data.Subset(
                self._inner, range(min(self.take, len(self._inner)))
            )

        self._mean = torch.tensor([123.675, 116.28, 103.53], dtype=torch.float32)
        self._std = torch.tensor([58.395, 57.12, 57.375], dtype=torch.float32)

    def __len__(self) -> int:
        return len(self._inner)

    def __str__(self) -> str:
        return (
            f"{self.__class__.__name__}(root={self.root!r}, split={self.split!r}, "
            f"official_split={self.official_split}, thw={self.thw}, "
            f"frame_interval={self.frame_interval}, mp4_decode_only={self.mp4_decode_only}, "
            f"length={len(self)})"
        )

    def _normalize_inputs(self, inputs: torch.Tensor) -> torch.Tensor:
        inputs = inputs.to(dtype=torch.float32)
        if inputs.ndim == 5:
            mean = self._mean.view(1, 3, 1, 1, 1)
            std = self._std.view(1, 3, 1, 1, 1)
        elif inputs.ndim == 4:
            mean = self._mean.view(3, 1, 1, 1)
            std = self._std.view(3, 1, 1, 1)
        else:
            raise ValueError(f"expected a 4D or 5D video tensor, got {tuple(inputs.shape)}")
        return (inputs - mean.to(inputs.device)) / std.to(inputs.device)

    def _reduce_to_single_clip(self, image: torch.Tensor) -> torch.Tensor:
        if image.ndim == 4:
            return image
        if image.ndim != 5:
            raise ValueError(f"expected (C,T,H,W) or (N,C,T,H,W), got {tuple(image.shape)}")
        if self.reduce_mode == "mean":
            if image.shape[0] == 1:
                return image[0]
            return image.float().mean(dim=0)
        if self.reduce_mode == "squeeze":
            if image.shape[0] != 1:
                raise ValueError('reduce_mode="squeeze" requires one view')
            return image[0]
        raise ValueError(f"unsupported reduce_mode: {self.reduce_mode!r}")

    @staticmethod
    def _extract_label(data_samples: Any) -> int:
        gt_label = getattr(data_samples, "gt_label", None)
        if gt_label is None and isinstance(data_samples, dict):
            gt_label = data_samples.get("gt_label")
        if gt_label is None:
            raise KeyError("cannot find gt_label in MMAction data_samples")
        if hasattr(gt_label, "item"):
            try:
                return int(gt_label.item())
            except (RuntimeError, ValueError):
                pass
        tensor = torch.as_tensor(gt_label).reshape(-1)
        return int(tensor.item()) if tensor.numel() == 1 else int(tensor.argmax().item())

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self._inner[int(idx)]
        if "inputs" not in item or "data_samples" not in item:
            raise KeyError(f"unexpected MMAction output keys: {list(item)}")
        inputs = item["inputs"]
        if self.mp4_decode_only:
            if not self.return_views:
                inputs = self._reduce_to_single_clip(inputs)
            else:
                # Multi-view evaluation receives raw uint8 crops from the
                # decode-only pipeline; normalize each crop independently.
                inputs = self._normalize_inputs(inputs)
            inputs = inputs.contiguous().clone()
        else:
            inputs = self._normalize_inputs(inputs)
            if not self.return_views:
                inputs = self._reduce_to_single_clip(inputs)
        return {
            "image": inputs,
            "label": self._extract_label(item["data_samples"]),
        }

    def collate_fn(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        if not batch:
            raise ValueError("cannot collate an empty UCF101 batch")
        images = [item["image"].contiguous().clone() for item in batch]
        if all(image.ndim == 5 for image in images):
            views, channels, frames = images[0].shape[:3]
            if any(image.shape[:3] != (views, channels, frames) for image in images):
                raise ValueError(
                    "UCF101 multi-view batch has inconsistent view, channel, "
                    "or temporal dimensions"
                )
            return {
                "image": torch.stack(images, dim=0),
                "label": torch.tensor([int(item["label"]) for item in batch], dtype=torch.long),
            }
        if any(image.ndim != 4 for image in images):
            raise ValueError(
                "expected each UCF101 image to be (C,T,H,W) or "
                f"(views,C,T,H,W), got {[tuple(x.shape) for x in images]}"
            )
        channels, frames = images[0].shape[:2]
        if any(image.shape[:2] != (channels, frames) for image in images):
            raise ValueError("UCF101 batch has inconsistent channel or temporal dimensions")
        return {
            "image": images,
            "label": torch.tensor([int(item["label"]) for item in batch], dtype=torch.long),
        }
