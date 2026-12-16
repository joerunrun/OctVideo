import math
import os
import os.path as osp
import json
from textwrap import indent
from typing import Any, Dict, List, Optional, Tuple
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from octvideo.representations.sparse_video import SparseVideo


def _parse_ann_line(line: str) -> Tuple[str, int]:
    rel_path, label = line.strip().rsplit(maxsplit=1)
    return rel_path, int(label)


def _read_ann_records(ann_file: str) -> List[Tuple[str, int]]:
    records: List[Tuple[str, int]] = []
    with open(ann_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(_parse_ann_line(line))
    return records


def _cache_rel_path(rel_video_path: str) -> str:
    return str(os.path.splitext(rel_video_path)[0] + ".pt")


def _read_mmap_index(index_file: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(index_file, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            required = {
                "rel_path",
                "label",
                "byte_offset",
                "num_frames",
                "height",
                "width",
                "channels",
                "num_bytes",
            }
            missing = sorted(required.difference(record))
            if missing:
                raise ValueError(
                    f"mmap index record {line_no} in {index_file!r} is missing keys: {missing}"
                )
            records.append(record)
    return records


def _init_mmaction_default_scope() -> None:
    """Init mmaction's default scope so DATASETS.build works."""
    # Import locally to avoid import-time overhead / dependency issues.
    from mmengine.registry import init_default_scope

    # `mmaction2` uses the `mmaction` package name.
    init_default_scope('mmaction')


def _build_video_dataset(dataset_cfg: Dict[str, Any]) -> Dataset:
    """Build a mmaction2 dataset from a config dict."""
    from mmaction.registry import DATASETS

    _init_mmaction_default_scope()
    # DATASETS.build expects mmengine-style dataset cfg.
    return DATASETS.build(dataset_cfg)


def _normalize_hw(hw: Any) -> Tuple[int, int]:
    """Normalize dataset-facing spatial size to `(H, W)` ints."""
    if isinstance(hw, int):
        h = int(hw)
        w = int(hw)
    elif isinstance(hw, (list, tuple)) and len(hw) == 2:
        h = int(hw[0])
        w = int(hw[1])
    else:
        raise ValueError(
            f'Expected `hw` to be an int or a length-2 sequence, got {hw!r}.'
        )

    if h <= 0 or w <= 0:
        raise ValueError(f'Expected positive `hw`, got {(h, w)}.')

    return (h, w)


def _normalize_thw(thw: Any) -> Tuple[int, int, int]:
    """Normalize dataset-facing temporal/spatial size to `(T, H, W)` ints."""
    if not isinstance(thw, (list, tuple)) or len(thw) != 3:
        raise ValueError(
            f'Expected `thw` to be a length-3 sequence `(T, H, W)`, got {thw!r}.'
        )

    t = int(thw[0])
    h = int(thw[1])
    w = int(thw[2])
    if t <= 0:
        raise ValueError(f'Expected positive `thw[0]` (clip_len), got {t}.')
    _normalize_hw((h, w))
    return (t, h, w)


def _to_mmaction_wh(hw: Tuple[int, int]) -> Tuple[int, int]:
    """Convert dataset `(H, W)` to mmaction `(W, H)`."""
    return (int(hw[1]), int(hw[0]))


class Kinetics400TorchDataset(Dataset):
    """Kinetics-400 torch dataset wrapper based on mmaction2 VideoDataset.

    It aligns preprocessing with `mmaction2/configs/recognition/swin/
    swin-tiny-p244-w877_in1k-pre_8xb8-amp-32x2x1-30e_kinetics400-rgb.py`
    (VideoSwin) for the given split.

    Args:
        kinetics400_path: Path to `.../data/kinetics400/` (not the `OctVideo/` root).
        split: One of {'train', 'val', 'test'}.
        thw: Final clip/input size exposed to configs, using `(T, H, W)` semantics.
        reduce_mode: How to reduce mmaction2 packed inputs (M crops/clips) to
            a single tensor. Supported: 'mean' (default) or 'squeeze' (only if M==1).
        file_client_io_backend: Passed into mmaction2 pipeline (e.g. io_backend='disk').
    """

    def __init__(
        self,
        root: str,
        *,
        take: int = -1,
        split: str = 'train',
        thw: Tuple[int, int, int] = (32, 224, 224),
        reduce_mode: str = 'mean',
        frame_interval: int = 4,
        train_num_clips: int = 1,
        val_num_clips: int = 1,
        test_num_clips: int = 4,
        file_client_io_backend: str = 'disk',
        cache_root: Optional[str] = None,
        cache_mmap_root: Optional[str] = None,
        cache_mmap_index: str = "index.jsonl",
        cache_mmap_data: str = "frames.bin",
        cache_mmap_read_mode: str = "window",
        cache_filter_missing: bool = True,
        mp4_decode_only: bool = False,
        return_views: bool = False,
        profile_getitem: bool = False,
        train_eval_mode: bool = False,
    ) -> None:
        super().__init__()
        split = split.lower()
        if split not in {'train', 'val', 'test'}:
            raise ValueError(f'Unsupported split: {split}')

        self.kinetics400_path = root
        self.split = split
        self.thw = _normalize_thw(thw)
        self.clip_len = int(self.thw[0])
        self.hw = (int(self.thw[1]), int(self.thw[2]))
        self.reduce_mode = reduce_mode
        self.frame_interval = int(frame_interval)
        self.train_num_clips = int(train_num_clips)
        self.val_num_clips = int(val_num_clips)
        self.test_num_clips = int(test_num_clips)
        self.cache_root = None if cache_root is None else osp.abspath(str(cache_root))
        self.cache_mmap_root = None if cache_mmap_root is None else osp.abspath(str(cache_mmap_root))
        if self.cache_root is not None and self.cache_mmap_root is not None:
            raise ValueError("cache_root and cache_mmap_root are mutually exclusive.")
        self.cache_mmap_index = str(cache_mmap_index)
        self.cache_mmap_data = str(cache_mmap_data)
        self.cache_mmap_read_mode = str(cache_mmap_read_mode)
        if self.cache_mmap_read_mode not in {"window", "frames"}:
            raise ValueError(
                "cache_mmap_read_mode must be either 'window' or 'frames', "
                f"got {self.cache_mmap_read_mode!r}."
            )
        self._mmap_index_path = (
            None if self.cache_mmap_root is None else osp.join(self.cache_mmap_root, self.cache_mmap_index)
        )
        self._mmap_data_path = (
            None if self.cache_mmap_root is None else osp.join(self.cache_mmap_root, self.cache_mmap_data)
        )
        self._mmap_handle = None
        self.cache_filter_missing = bool(cache_filter_missing)
        self.mp4_decode_only = bool(mp4_decode_only)
        self.return_views = bool(return_views)
        self.train_eval_mode = bool(train_eval_mode)
        if self.train_eval_mode and split != 'train':
            raise ValueError('train_eval_mode is only valid with split="train".')
        if self.frame_interval <= 0:
            raise ValueError(f'frame_interval must be positive, got {self.frame_interval}.')
        if min(self.train_num_clips, self.val_num_clips, self.test_num_clips) <= 0:
            raise ValueError(
                'train_num_clips, val_num_clips, and test_num_clips must be positive.'
            )
        self.take = int(take)
        self.file_client_io_backend = file_client_io_backend
        self.profile_getitem = bool(profile_getitem)
        self._mmaction_hw = _to_mmaction_wh(self.hw)
        self.train_val_resize_short_side = max(
            1,
            int(math.ceil(max(self.hw) * 256 / 224)),
        )
        self.test_resize_short_side = int(max(self.hw))

        if split == 'test' and self.hw[0] != self.hw[1]:
            raise ValueError(
                'Kinetics400TorchDataset split="test" currently requires square spatial '
                f'`thw[1:]` for ThreeCrop, got thw={self.thw}.'
            )

        data_root = osp.join(root, 'videos_train')
        data_root_val = osp.join(root, 'videos_val')
        ann_file_train = osp.join(root, 'kinetics400_train_list_videos.txt')
        ann_file_val = osp.join(root, 'kinetics400_val_list_videos.txt')
        ann_file_test = ann_file_val  # mmaction2 uses val list for test in this config

        using_cache = self.cache_root is not None or self.cache_mmap_root is not None
        expected = []
        if split == 'train':
            expected = [ann_file_train] if using_cache else [data_root, ann_file_train]
        elif split == 'val':
            expected = [ann_file_val] if using_cache else [data_root_val, ann_file_val]
        else:
            expected = [ann_file_test] if using_cache else [data_root_val, ann_file_test]
        if self.cache_root is not None:
            expected.append(self.cache_root)
        if self.cache_mmap_root is not None:
            expected.extend([self.cache_mmap_root, self._mmap_index_path, self._mmap_data_path])

        missing = [p for p in expected if not osp.exists(p)]
        if missing:
            exp = '\n'.join([f'  - {p}' for p in missing])
            raise FileNotFoundError(
                f'Kinetics400TorchDataset missing required files:\n{exp}\n'
                f'Got kinetics400_path={root!r}.'
            )

        file_client_args = dict(io_backend=file_client_io_backend)

        # Align with VideoSwin Kinetics-400 default preprocessing.
        train_sample = dict(
            type='SampleFrames',
            clip_len=self.clip_len,
            frame_interval=self.frame_interval,
            num_clips=self.train_num_clips,
        )
        if self.train_eval_mode:
            train_sample['test_mode'] = True
        val_sample = dict(
            type='SampleFrames',
            clip_len=self.clip_len,
            frame_interval=self.frame_interval,
            num_clips=self.val_num_clips,
            test_mode=True,
        )
        test_sample = dict(
            type='SampleFrames',
            clip_len=self.clip_len,
            frame_interval=self.frame_interval,
            num_clips=self.test_num_clips,
            test_mode=True,
        )

        if self.mp4_decode_only:
            train_pipeline = [
                dict(type='DecordInit', **file_client_args),
                train_sample,
                dict(type='DecordDecode'),
                dict(type='FormatShape', input_format='NCTHW'),
                dict(type='PackActionInputs'),
            ]
            val_pipeline = [
                dict(type='DecordInit', **file_client_args),
                val_sample,
                dict(type='DecordDecode'),
                dict(type='FormatShape', input_format='NCTHW'),
                dict(type='PackActionInputs'),
            ]
            test_pipeline = [
                dict(type='DecordInit', **file_client_args),
                test_sample,
                dict(type='DecordDecode'),
                dict(type='FormatShape', input_format='NCTHW'),
                dict(type='PackActionInputs'),
            ]
        else:
            if self.train_eval_mode:
                train_pipeline = [
                    dict(type='DecordInit', **file_client_args),
                    train_sample,
                    dict(type='DecordDecode'),
                    dict(type='Resize', scale=(-1, self.train_val_resize_short_side)),
                    dict(type='CenterCrop', crop_size=self._mmaction_hw),
                    dict(type='FormatShape', input_format='NCTHW'),
                    dict(type='PackActionInputs'),
                ]
            else:
                train_pipeline = [
                    dict(type='DecordInit', **file_client_args),
                    train_sample,
                    dict(type='DecordDecode'),
                    dict(type='Resize', scale=(-1, self.train_val_resize_short_side)),
                    dict(type='RandomResizedCrop'),
                    dict(type='Resize', scale=self._mmaction_hw, keep_ratio=False),
                    dict(type='Flip', flip_ratio=0.5),
                    dict(type='FormatShape', input_format='NCTHW'),
                    dict(type='PackActionInputs'),
                ]

            val_pipeline = [
                dict(type='DecordInit', **file_client_args),
                val_sample,
                dict(type='DecordDecode'),
                dict(type='Resize', scale=(-1, self.train_val_resize_short_side)),
                dict(type='CenterCrop', crop_size=self._mmaction_hw),
                dict(type='FormatShape', input_format='NCTHW'),
                dict(type='PackActionInputs'),
            ]

            test_pipeline = [
                dict(type='DecordInit', **file_client_args),
                test_sample,
                dict(type='DecordDecode'),
                dict(type='Resize', scale=(-1, self.test_resize_short_side)),
                dict(type='ThreeCrop', crop_size=self._mmaction_hw),
                dict(type='FormatShape', input_format='NCTHW'),
                dict(type='PackActionInputs'),
            ]

        if split == 'train':
            dataset_cfg = dict(
                type='VideoDataset',
                ann_file=ann_file_train,
                data_prefix=dict(video=data_root),
                pipeline=train_pipeline,
            )
            if self.train_eval_mode:
                dataset_cfg['test_mode'] = True
            self._test_mode = self.train_eval_mode
        elif split == 'val':
            dataset_cfg = dict(
                type='VideoDataset',
                ann_file=ann_file_val,
                data_prefix=dict(video=data_root_val),
                pipeline=val_pipeline,
                test_mode=True,
            )
            self._test_mode = True
        else:
            dataset_cfg = dict(
                type='VideoDataset',
                ann_file=ann_file_test,
                data_prefix=dict(video=data_root_val),
                pipeline=test_pipeline,
                test_mode=True,
            )
            self._test_mode = True

        self._cache_records: Optional[List[Tuple[str, int]]] = None
        self._mmap_records: Optional[List[Dict[str, Any]]] = None
        if not using_cache:
            # Build mmaction2 dataset as the inner source of samples.
            self._inner = _build_video_dataset(dataset_cfg)

            if take != -1:
                self._inner = torch.utils.data.Subset(self._inner, range(take))
        elif self.cache_root is not None:
            ann_file = ann_file_train if split == 'train' else ann_file_val
            records = _read_ann_records(ann_file)
            if self.cache_filter_missing:
                records = [
                    (rel_path, label)
                    for rel_path, label in records
                    if osp.exists(osp.join(self.cache_root, _cache_rel_path(rel_path)))
                ]
            if take != -1:
                records = records[: int(take)]
            self._cache_records = records
            self._inner = None
        else:
            records = _read_mmap_index(self._mmap_index_path)
            if take != -1:
                records = records[: int(take)]
            self._mmap_records = records
            self._inner = None

        # mmaction2's default video decoding keeps pixel values in 0..255 range.
        # We cast uint -> fp32 and normalize in that same 0..255 pixel space.
        # (RGB order: mean/std are the common ImageNet-style values.)
        self._mean = torch.tensor(
            [123.675, 116.28, 103.53],
            dtype=torch.float32,
        )
        self._std = torch.tensor(
            [58.395, 57.12, 57.375],
            dtype=torch.float32,
        )

    def __str__(self) -> str:
        lines = []
        lines.append(self.__class__.__name__)
        lines.append(f'  - Root: {self.kinetics400_path!r}')
        lines.append(f'  - Split: {self.split}')
        lines.append(f'  - Test mode: {self._test_mode}')
        lines.append(f'  - Cache root: {self.cache_root!r}')
        lines.append(f'  - Cache mmap root: {self.cache_mmap_root!r}')
        if self.cache_mmap_root is not None:
            lines.append(f'  - Cache mmap index: {self._mmap_index_path!r}')
            lines.append(f'  - Cache mmap data: {self._mmap_data_path!r}')
            lines.append(f'  - Cache mmap read mode: {self.cache_mmap_read_mode!r}')
        lines.append(f'  - Cache filter missing: {self.cache_filter_missing}')
        lines.append(f'  - THW: {self.thw}')
        lines.append(f'  - Reduce mode: {self.reduce_mode}')
        lines.append('  - Sampling:')
        lines.append(f'    - clip_len: {self.clip_len}')
        lines.append(f'    - frame_interval: {self.frame_interval}')
        lines.append(f'    - train_num_clips: {self.train_num_clips}')
        lines.append(f'    - val_num_clips: {self.val_num_clips}')
        lines.append(f'    - test_num_clips: {self.test_num_clips}')
        lines.append(f'    - train_val_resize_short_side: {self.train_val_resize_short_side}')
        lines.append(f'    - test_resize_short_side: {self.test_resize_short_side}')
        lines.append(f'  - Take: {self.take}')
        lines.append(f'  - File client io_backend: {self.file_client_io_backend!r}')
        lines.append(f'  - MP4 decode only: {self.mp4_decode_only}')
        lines.append(f'  - Return views: {self.return_views}')
        lines.append(f'  - Train eval mode: {self.train_eval_mode}')
        lines.append(f'  - Profile getitem: {self.profile_getitem}')

        if self._cache_records is not None:
            lines.append('  - Cache dataset:')
            lines.append(f'    - Length: {len(self._cache_records)}')
        if self._mmap_records is not None:
            lines.append('  - Cache mmap dataset:')
            lines.append(f'    - Length: {len(self._mmap_records)}')
        inner = getattr(self, "_inner", None)
        if inner is not None:
            lines.append('  - Inner dataset:')
            lines.append(f'    - Type: {inner.__class__.__name__}')
            try:
                lines.append(f'    - Length: {len(inner)}')
            except Exception:
                pass

            ann_file = getattr(inner, 'ann_file', None)
            if ann_file is not None:
                lines.append(f'    - ann_file: {ann_file!r}')

            data_prefix = getattr(inner, 'data_prefix', None)
            if data_prefix is not None:
                lines.append(f'    - data_prefix: {data_prefix}')

            pipeline = getattr(inner, 'pipeline', None)
            if pipeline is not None:
                # mmengine Compose is readable enough and already has its own __repr__.
                pipe_str = str(pipeline)
                # Format as:
                #   - pipeline:
                #       <pipeline repr...>
                lines.append('    - pipeline:')
                lines.append(indent(pipe_str, '      '))

        return '\n'.join(lines)

    def __repr__(self) -> str:
        return str(self)

    def _normalize_inputs(self, inputs: torch.Tensor) -> torch.Tensor:
        """Cast uint -> fp32 and normalize per RGB channel.

        Expected shapes (from `FormatShape(input_format='NCTHW')`) are typically:
        - (N, C, T, H, W) for test-time multi-crop/clip
        - (C, T, H, W) after reducing packed inputs
        """
        inputs = inputs.to(dtype=torch.float32)

        mean = self._mean.to(device=inputs.device, dtype=inputs.dtype)
        std = self._std.to(device=inputs.device, dtype=inputs.dtype)
        channels = mean.numel()

        if inputs.ndim == 5:
            # (N, C, T, H, W)
            if inputs.shape[1] != channels:
                raise ValueError(
                    f'Unexpected channel dim for 5D input: got {inputs.shape}, expected C={channels}'
                )
            mean = mean.view(1, channels, 1, 1, 1)
            std = std.view(1, channels, 1, 1, 1)
        elif inputs.ndim == 4:
            # (C, T, H, W)
            if inputs.shape[0] != channels:
                raise ValueError(
                    f'Unexpected channel dim for 4D input: got {inputs.shape}, expected C={channels}'
                )
            mean = mean.view(channels, 1, 1, 1)
            std = std.view(channels, 1, 1, 1)
        elif inputs.ndim == 3:
            # (C, H, W) (unlikely but kept for robustness)
            if inputs.shape[0] != channels:
                raise ValueError(
                    f'Unexpected channel dim for 3D input: got {inputs.shape}, expected C={channels}'
                )
            mean = mean.view(channels, 1, 1)
            std = std.view(channels, 1, 1)
        else:
            raise ValueError(f'Unsupported inputs.ndim={inputs.ndim} with shape={tuple(inputs.shape)}')

        return (inputs - mean) / std

    def _reduce_to_single_clip(self, image: torch.Tensor) -> torch.Tensor:
        if image.ndim == 4:
            return image
        if image.ndim != 5:
            raise ValueError(
                f'Expected image to have shape (C,T,H,W) or (N,C,T,H,W), got {tuple(image.shape)}'
            )
        if self.reduce_mode == 'mean':
            if image.shape[0] == 1:
                return image[0]
            if not torch.is_floating_point(image):
                return image.to(dtype=torch.float32).mean(dim=0)
            return image.mean(dim=0)
        if self.reduce_mode == 'squeeze':
            if image.shape[0] != 1:
                raise ValueError(
                    'reduce_mode="squeeze" requires a single packed view, '
                    f'got leading dim={image.shape[0]}.'
                )
            return image[0]
        raise ValueError(f'Unsupported reduce_mode: {self.reduce_mode!r}')

    def __len__(self) -> int:
        if self._cache_records is not None:
            return len(self._cache_records)
        if self._mmap_records is not None:
            return len(self._mmap_records)
        return len(self._inner)

    def collate_fn(self, batch: list[Dict[str, Any]]) -> Dict[str, Any]:
        """Keep variable-size clips separate until per-sample GPU preprocessing.

        ``mp4_decode_only`` intentionally leaves the decoded spatial size
        unchanged. Padding here would make the padded pixels part of the
        subsequent crop/resize operation, so the trainer receives a list and
        normalizes each clip independently before stacking it.
        """
        if not batch:
            raise ValueError('Cannot collate an empty Kinetics batch.')
        images = [item['image'].contiguous().clone() for item in batch]
        if any(image.ndim != 4 for image in images):
            raise ValueError(
                f'Expected each image to be (C,T,H,W), got {[tuple(image.shape) for image in images]}'
            )
        channels, frames = images[0].shape[:2]
        if any(image.shape[:2] != (channels, frames) for image in images):
            raise ValueError('Kinetics batch has inconsistent channel or temporal dimensions.')
        return {
            'image': images,
            'label': torch.tensor(
                [int(item['label']) for item in batch], dtype=torch.long
            ),
        }

    def _num_clips_for_split(self) -> int:
        if self.split == 'train':
            return self.train_num_clips
        if self.split == 'val':
            return self.val_num_clips
        return self.test_num_clips

    def _sample_cached_indices(self, total_frames: int, num_clips: int) -> torch.LongTensor:
        if total_frames <= 0:
            raise ValueError(f'cached video has no frames: total_frames={total_frames}')
        cover = 1 + (self.clip_len - 1) * self.frame_interval
        if total_frames >= cover:
            max_start = total_frames - cover
            if self.split == 'train' and not self.train_eval_mode:
                starts = torch.randint(0, max_start + 1, (num_clips,), dtype=torch.long)
            elif num_clips == 1:
                starts = torch.tensor([max_start // 2], dtype=torch.long)
            else:
                starts = torch.linspace(0, max_start, steps=num_clips).round().to(dtype=torch.long)
            rel = torch.arange(self.clip_len, dtype=torch.long) * self.frame_interval
            return starts.view(-1, 1) + rel.view(1, -1)

        raw = torch.arange(self.clip_len, dtype=torch.long) * self.frame_interval
        idx = raw.clamp(max=total_frames - 1)
        return idx.view(1, -1).repeat(num_clips, 1)

    def _ensure_min_hw_uint8(self, frames: torch.Tensor, min_hw: Tuple[int, int]) -> torch.Tensor:
        _, h, w, _ = frames.shape
        min_h, min_w = int(min_hw[0]), int(min_hw[1])
        if h >= min_h and w >= min_w:
            return frames
        scale = max(float(min_h) / max(h, 1), float(min_w) / max(w, 1))
        new_h = max(min_h, int(math.ceil(h * scale)))
        new_w = max(min_w, int(math.ceil(w * scale)))
        x = frames.permute(0, 3, 1, 2).to(dtype=torch.float32)
        x = F.interpolate(x, size=(new_h, new_w), mode='bilinear', align_corners=False)
        x = x.round().clamp_(0, 255).to(dtype=torch.uint8)
        return x.permute(0, 2, 3, 1).contiguous()

    def _crop_cached_clip(self, frames: torch.Tensor) -> torch.Tensor:
        frames = self._ensure_min_hw_uint8(frames, self.hw)
        _, h, w, _ = frames.shape
        crop_h, crop_w = self.hw
        if self.split == 'train' and not self.train_eval_mode:
            top = int(torch.randint(0, h - crop_h + 1, (1,)).item())
            left = int(torch.randint(0, w - crop_w + 1, (1,)).item())
        else:
            top = (h - crop_h) // 2
            left = (w - crop_w) // 2
        frames = frames[:, top : top + crop_h, left : left + crop_w, :]
        if self.split == 'train' and not self.train_eval_mode and bool(torch.rand(()) < 0.5):
            frames = torch.flip(frames, dims=(2,))
        return frames.contiguous()

    def _load_cached_item(self, idx: int) -> Dict[str, Any]:
        if self._cache_records is None or self.cache_root is None:
            raise RuntimeError('cache dataset is not initialized.')
        rel_path, label = self._cache_records[idx]
        cache_path = osp.join(self.cache_root, _cache_rel_path(rel_path))
        payload = torch.load(cache_path, map_location='cpu')
        video = payload['video'] if isinstance(payload, dict) and 'video' in payload else payload
        if video.ndim != 4 or video.shape[-1] != 3:
            raise ValueError(
                f'Expected cached video THWC RGB tensor, got shape={tuple(video.shape)} '
                f'from {cache_path!r}.'
            )
        if video.dtype != torch.uint8:
            video = video.to(dtype=torch.uint8)

        indices = self._sample_cached_indices(int(video.shape[0]), self._num_clips_for_split())
        clips = []
        for clip_indices in indices:
            clip = video.index_select(0, clip_indices)
            clip = self._crop_cached_clip(clip)
            clip = clip.permute(3, 0, 1, 2).contiguous()
            clips.append(self._normalize_inputs(clip))
        image = clips[0] if len(clips) == 1 else torch.stack(clips, dim=0)
        if not self.return_views:
            image = self._reduce_to_single_clip(image)
        return {'image': image, 'label': int(label)}

    def _get_mmap_handle(self):
        if self._mmap_handle is None:
            if self._mmap_data_path is None:
                raise RuntimeError('mmap data path is not initialized.')
            self._mmap_handle = np.memmap(self._mmap_data_path, mode='r', dtype=np.uint8)
        return self._mmap_handle

    def _read_mmap_clip(self, video: np.ndarray, clip_indices: torch.LongTensor) -> np.ndarray:
        frame_indices = clip_indices.cpu().numpy().astype(np.int64, copy=False)
        if self.cache_mmap_read_mode == "frames":
            return np.ascontiguousarray(video[frame_indices])

        start = int(frame_indices.min())
        stop = int(frame_indices.max()) + 1
        window = np.ascontiguousarray(video[start:stop])
        return np.ascontiguousarray(window[frame_indices - start])

    def _load_mmap_item(self, idx: int) -> Dict[str, Any]:
        if self._mmap_records is None:
            raise RuntimeError('mmap cache dataset is not initialized.')
        record = self._mmap_records[idx]
        num_frames = int(record['num_frames'])
        height = int(record['height'])
        width = int(record['width'])
        channels = int(record['channels'])
        if channels != 3:
            raise ValueError(
                f"Expected mmap cached video with 3 RGB channels, got channels={channels} "
                f"for {record.get('rel_path')!r}."
            )

        video = np.ndarray(
            shape=(num_frames, height, width, channels),
            dtype=np.uint8,
            buffer=self._get_mmap_handle(),
            offset=int(record['byte_offset']),
        )
        indices = self._sample_cached_indices(num_frames, self._num_clips_for_split())
        clips = []
        for clip_indices in indices:
            clip = torch.from_numpy(self._read_mmap_clip(video, clip_indices))
            clip = self._crop_cached_clip(clip)
            clip = clip.permute(3, 0, 1, 2).contiguous()
            clips.append(self._normalize_inputs(clip))
        image = clips[0] if len(clips) == 1 else torch.stack(clips, dim=0)
        if not self.return_views:
            image = self._reduce_to_single_clip(image)
        return {'image': image, 'label': int(record['label'])}

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if self._cache_records is not None:
            return self._load_cached_item(idx)
        if self._mmap_records is not None:
            return self._load_mmap_item(idx)

        item = self._inner[idx]

        # mmaction2's PackActionInputs returns:
        #   - 'inputs': tensor
        #   - 'data_samples': ActionDataSample
        if 'inputs' not in item or 'data_samples' not in item:
            raise KeyError(
                "Unexpected mmaction2 dataset output keys. "
                f'Expect keys `inputs` and `data_samples`, got: {list(item.keys())}'
            )

        inputs = item['inputs']
        if self.mp4_decode_only:
            if not self.return_views:
                inputs = self._reduce_to_single_clip(inputs)
            # PackActionInputs may return tensors/views backed by non-resizable
            # decoder storage. Own the storage before worker-side default_collate
            # packs a batch into shared memory.
            inputs = inputs.contiguous().clone()
        else:
            inputs = self._normalize_inputs(inputs)
            if not self.return_views:
                inputs = self._reduce_to_single_clip(inputs)
        data_samples = item['data_samples']

        # Extract ground-truth label from ActionDataSample.
        # For single-label classification, gt_label is typically shape (1,) LongTensor.
        gt_label = getattr(data_samples, 'gt_label', None)
        if gt_label is None:
            # Some cases might store label under dict-like field.
            gt_label = data_samples.get('gt_label', None) if isinstance(data_samples, dict) else None

        if gt_label is None:
            raise KeyError('Cannot find `gt_label` in mmaction2 `data_samples`.')

        if isinstance(gt_label, torch.Tensor):
            if gt_label.numel() != 1:
                # Fallback for one-hot / multi-label: take argmax.
                label = int(gt_label.reshape(-1).argmax().item())
            else:
                label = int(gt_label.item())
        else:
            label = int(torch.as_tensor(gt_label).reshape(-1).argmax().item())

        return {'image': inputs, 'label': label}


class SparseKinetics400TorchDataset(Kinetics400TorchDataset):
    """Kinetics-400 wrapper that sparsifies each sample in ``__getitem__``."""

    def __init__(
        self,
        root: str,
        *,
        patch_size: Tuple[int, int, int],
        depth: int,
        full_depth: int = 1,
        error_threshold: Any,
        error_norm: str = 'max',
        align_mode: str = 'trilinear',
        feature_mode: str = 'rgb',
        build_mode: str = 'top_down',
        merge_eval_chunk_size: Optional[int] = None,
        take: int = -1,
        split: str = 'train',
        thw: Tuple[int, int, int] = (32, 224, 224),
        reduce_mode: str = 'mean',
        frame_interval: int = 4,
        train_num_clips: int = 1,
        val_num_clips: int = 1,
        test_num_clips: int = 4,
        file_client_io_backend: str = 'disk',
        cache_root: Optional[str] = None,
        cache_mmap_root: Optional[str] = None,
        cache_mmap_index: str = "index.jsonl",
        cache_mmap_data: str = "frames.bin",
        cache_mmap_read_mode: str = "window",
        cache_filter_missing: bool = True,
        mp4_decode_only: bool = False,
        return_views: bool = False,
        profile_getitem: bool = False,
        train_eval_mode: bool = False,
    ) -> None:
        super().__init__(
            root,
            take=take,
            split=split,
            thw=thw,
            reduce_mode=reduce_mode,
            frame_interval=frame_interval,
            train_num_clips=train_num_clips,
            val_num_clips=val_num_clips,
            test_num_clips=test_num_clips,
            file_client_io_backend=file_client_io_backend,
            cache_root=cache_root,
            cache_mmap_root=cache_mmap_root,
            cache_mmap_index=cache_mmap_index,
            cache_mmap_data=cache_mmap_data,
            cache_mmap_read_mode=cache_mmap_read_mode,
            cache_filter_missing=cache_filter_missing,
            mp4_decode_only=mp4_decode_only,
            return_views=return_views,
            profile_getitem=profile_getitem,
            train_eval_mode=train_eval_mode,
        )
        self.patch_size = tuple(int(v) for v in patch_size)
        self.depth = int(depth)
        self.full_depth = int(full_depth)
        self.error_threshold = error_threshold
        self.error_norm = error_norm
        self.align_mode = align_mode
        self.feature_mode = feature_mode
        self.build_mode = build_mode
        self.merge_eval_chunk_size = (
            None if merge_eval_chunk_size is None else int(merge_eval_chunk_size)
        )
        # Sparse-video construction is memory-heavy; keep worker fan-out conservative
        # unless the caller explicitly overrides trainer-side dataloader settings.
        self.dataloader_num_workers = 0
        self.val_dataloader_num_workers = 0

    def __str__(self) -> str:
        lines = super().__str__().splitlines()
        lines.append('  - Sparse config:')
        lines.append(f'    - patch_size: {self.patch_size}')
        lines.append(f'    - depth: {self.depth}')
        lines.append(f'    - full_depth: {self.full_depth}')
        lines.append(f'    - error_threshold: {self.error_threshold}')
        lines.append(f'    - error_norm: {self.error_norm!r}')
        lines.append(f'    - align_mode: {self.align_mode!r}')
        lines.append(f'    - feature_mode: {self.feature_mode!r}')
        lines.append(f'    - build_mode: {self.build_mode!r}')
        lines.append(f'    - merge_eval_chunk_size: {self.merge_eval_chunk_size}')
        lines.append(f'    - dataloader_num_workers: {self.dataloader_num_workers}')
        return '\n'.join(lines)



    def __getitem__(self, idx: int) -> Dict[str, Any]:
        t0 = time.perf_counter() if self.profile_getitem else None
        item = super().__getitem__(idx)
        t1 = time.perf_counter() if self.profile_getitem else None

        image = self._reduce_to_single_clip(item['image'])

        t2 = time.perf_counter() if self.profile_getitem else None
        sparse = SparseVideo.from_video(
            image,
            patch_size=self.patch_size,
            depth=self.depth,
            full_depth=self.full_depth,
            error_threshold=self.error_threshold,
            error_norm=self.error_norm,
            align_mode=self.align_mode,
            feature_mode=self.feature_mode,
            build_mode=self.build_mode,
            device='cuda',
            merge_eval_chunk_size=self.merge_eval_chunk_size,
        )
        if self.profile_getitem:
            t3 = time.perf_counter()
            assert t0 is not None and t1 is not None and t2 is not None
            print(
                f"[worker timing] idx={idx} "
                f"decode_mmaction={t1 - t0:.3f}s "
                f"reduce={t2 - t1:.3f}s "
                f"sparse_build={t3 - t2:.3f}s",
                flush=True,
            )

        return {'image': sparse, 'label': int(item['label'])}


    def collate_fn(self, batch: list[Dict[str, Any]]) -> Dict[str, Any]:
        sparse_batch = SparseVideo.merge([item['image'] for item in batch])
        return {
            'image': sparse_batch.build_model_input(),
            'label': torch.tensor([int(item['label']) for item in batch], dtype=torch.long),
        }


def build_kinetics400_datasets(
    kinetics400_path: str,
    *,
    thw: Tuple[int, int, int] = (32, 224, 224),
    reduce_mode: str = 'mean',
) -> Tuple[Kinetics400TorchDataset, Kinetics400TorchDataset]:
    """Convenience builder for (train, val) datasets."""
    train_ds = Kinetics400TorchDataset(
        kinetics400_path,
        split='train',
        thw=thw,
        reduce_mode=reduce_mode,
    )
    val_ds = Kinetics400TorchDataset(
        kinetics400_path,
        split='val',
        thw=thw,
        reduce_mode=reduce_mode,
    )
    return train_ds, val_ds


def build_kinetics_datasets(
    kinetics400_path: str,
    *,
    thw: Tuple[int, int, int] = (32, 224, 224),
    reduce_mode: str = 'mean',
) -> Tuple[Kinetics400TorchDataset, Kinetics400TorchDataset]:
    """Alias of :func:`build_kinetics400_datasets` for backward naming."""
    return build_kinetics400_datasets(
        kinetics400_path,
        thw=thw,
        reduce_mode=reduce_mode,
    )
