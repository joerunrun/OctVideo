from __future__ import annotations

import time
from typing import Callable, Literal, Optional, Sequence, Tuple, TypeVar

import torch
import torch.nn.functional as F
from ocnn.octree.shuffled_key import key2xyz

from octvideo.representations.topdown.grad12 import (
    decode_rgb_grad12_patch,
    fit_rgb_grad12_patch_span,
    rgb_to_grad12_volume,
)
from octvideo.representations.volumetric_octree import VolumetricOctree


ErrorNorm = Literal["max", "mse"]
ErrorThreshold = float | Sequence[float]
Profile = dict[str, float]
T = TypeVar("T")


def _profile_sync(device: torch.device | str) -> None:
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _profile_add(profile: Profile | None, key: str, value: float) -> None:
    if profile is not None:
        profile[key] = float(profile.get(key, 0.0)) + float(value)


def _profile_call(
    profile: Profile | None,
    device: torch.device | str,
    key: str,
    fn: Callable[[], T],
) -> T:
    if profile is None:
        return fn()
    _profile_sync(device)
    t0 = time.perf_counter()
    out = fn()
    _profile_sync(device)
    _profile_add(profile, key, time.perf_counter() - t0)
    return out


def build_topdown_rgb_grad12_octree(
    video: torch.Tensor,
    patch_size: Tuple[int, int, int],
    depth: int,
    full_depth: int,
    error_threshold: ErrorThreshold,
    error_norm: ErrorNorm = "max",
    device: str = "cpu",
    eval_chunk_size: Optional[int] = None,
    profile: Profile | None = None,
) -> VolumetricOctree:
    if profile is not None:
        _profile_sync(device)
        build_t0 = time.perf_counter()
    octree = VolumetricOctree(
        depth=int(depth),
        full_depth=int(full_depth),
        batch_size=1,
        device=device,
    )
    video_dev = _profile_call(profile, device, "to_device", lambda: video.to(device))
    populate_topdown_rgb_grad12(
        octree,
        video_dev,
        patch_size=patch_size,
        error_threshold=error_threshold,
        error_norm=error_norm,
        eval_chunk_size=eval_chunk_size,
        profile=profile,
    )
    if profile is not None:
        _profile_sync(device)
        _profile_add(profile, "total", time.perf_counter() - build_t0)
    return octree


def populate_topdown_rgb_grad12(
    octree: VolumetricOctree,
    video: torch.Tensor,
    patch_size: Tuple[int, int, int],
    error_threshold: ErrorThreshold,
    error_norm: ErrorNorm = "max",
    eval_chunk_size: Optional[int] = None,
    profile: Profile | None = None,
) -> None:
    """Populate ``octree`` with a top-down RGB+gradient sparse video representation.

    ``error_threshold`` may be a scalar shared by all evaluated depths, or one
    value per depth from ``full_depth`` through ``depth - 1``.
    """
    if octree.batch_size != 1:
        raise ValueError("top-down RGB+gradient builder currently supports batch_size == 1 only.")
    if video.ndim != 4 or video.shape[0] != 3:
        raise ValueError(f"video must have shape (3,T,H,W), got {tuple(video.shape)}.")
    if not torch.is_floating_point(video):
        raise ValueError(f"video must be floating point for LS fitting, got dtype={video.dtype}.")
    if error_norm not in {"max", "mse"}:
        raise ValueError(f"error_norm must be one of {{'max', 'mse'}}, got {error_norm!r}.")
    if not (0 <= int(octree.full_depth) <= int(octree.depth)):
        raise ValueError(
            f"expected 0 <= full_depth <= depth, got full_depth={octree.full_depth}, depth={octree.depth}."
        )

    pt, ph, pw = _normalize_patch_size(patch_size)
    depth = int(octree.depth)
    full_depth = int(octree.full_depth)
    thresholds = _normalize_error_thresholds(error_threshold, depth=depth, full_depth=full_depth)
    n = 1 << depth
    _, t, h, w = video.shape
    exp_t, exp_h, exp_w = n * pt, n * ph, n * pw
    if (h, w) != (exp_h, exp_w):
        raise ValueError(
            f"video spatial shape (H,W) {(h, w)} must be (n*ph,n*pw)={(exp_h, exp_w)} "
            f"with n=2**depth={n}."
        )
    if t <= 0:
        raise ValueError("video must contain at least 1 frame.")
    if t > exp_t:
        raise ValueError(
            f"video time length {t} must be <= expected exp_t {exp_t} with n*pt={n}*{pt}."
        )
    if t < exp_t:
        ratio = exp_t // t if t > 0 and exp_t % t == 0 else 0
        if ratio <= 0 or (ratio & (ratio - 1)) != 0 or t % pt != 0:
            raise ValueError(
                f"partial top-down video time length {t} must divide full chunk T={exp_t} "
                f"by a power of two and be divisible by PT={pt}."
            )

    device = torch.device(octree.device)
    if video.device != device:
        video = _profile_call(profile, device, "to_device", lambda: video.to(device))

    t_valid = int(t)
    if t < exp_t:
        video = _profile_call(
            profile,
            device,
            "pad_video",
            lambda: F.pad(video, (0, 0, 0, 0, 0, exp_t - t)),
        )

    def _reset_buffers() -> None:
        octree.reset()
        octree.video_feature_mode = "rgb_grad12"
        octree.t_valid = t_valid
        octree.video_patch = [None] * (depth + 1)
        octree.video_patch_error = [None] * (depth + 1)
        octree.video_patch_mask = [None] * (depth + 1)
        octree.video_patch_mask_full = [None] * (depth + 1)

    _profile_call(profile, device, "reset_buffers", _reset_buffers)

    for d in range(full_depth + 1):
        _profile_call(
            profile,
            device,
            "grow_full",
            lambda d=d: octree.octree_grow_full(d, update_neigh=False),
        )

    stopped_early = False
    for d in range(full_depth, depth):
        threshold = thresholds[d - full_depth]
        _profile_call(
            profile,
            device,
            "storage_alloc",
            lambda d=d: _ensure_video_storage(octree, d, pt, ph, pw, video.dtype),
        )
        split_mask = _evaluate_depth(
            octree,
            video,
            depth=d,
            patch_size=(pt, ph, pw),
            error_threshold=threshold,
            error_norm=error_norm,
            t_valid=t_valid,
            eval_chunk_size=eval_chunk_size,
            profile=profile,
        )
        has_split = _profile_call(profile, device, "split_decision", lambda: bool(split_mask.any()))
        if has_split:
            _profile_call(
                profile,
                device,
                "split_current_depth",
                lambda d=d, split_mask=split_mask: octree.octree_split(
                    split_mask.to(dtype=torch.int32), d
                ),
            )
            _profile_call(
                profile,
                device,
                "grow_split_depth",
                lambda d=d: octree.octree_grow(d + 1, update_neigh=False),
            )
        else:
            _mark_depth_as_terminal(octree, d)
            stopped_early = True
            break

    if not stopped_early:
        _profile_call(
            profile,
            device,
            "save_finest",
            lambda: _save_finest_depth(octree, video, patch_size=(pt, ph, pw), t_valid=t_valid),
        )

    _profile_call(
        profile,
        device,
        "init_missing_depths",
        lambda: _init_missing_depths(octree, patch_size=(pt, ph, pw), dtype=video.dtype),
    )
    octree.video_feature_mode = "rgb_grad12"
    octree._invalidate_leaf_metadata_cache()


def _normalize_patch_size(patch_size: Tuple[int, int, int]) -> Tuple[int, int, int]:
    if len(patch_size) != 3:
        raise ValueError(f"patch_size must be a length-3 tuple, got {patch_size!r}.")
    pt, ph, pw = int(patch_size[0]), int(patch_size[1]), int(patch_size[2])
    if min(pt, ph, pw) <= 0:
        raise ValueError(f"patch_size must be positive, got {patch_size}.")
    return pt, ph, pw


def _normalize_error_thresholds(
    error_threshold: ErrorThreshold,
    *,
    depth: int,
    full_depth: int,
) -> list[float]:
    n_eval_layers = int(depth) - int(full_depth)
    if isinstance(error_threshold, (int, float)):
        return [float(error_threshold)] * n_eval_layers

    thresholds = [float(x) for x in error_threshold]
    if len(thresholds) != n_eval_layers:
        raise ValueError(
            "layer-wise error_threshold length must match the number of evaluated "
            f"top-down layers depth-full_depth={n_eval_layers}, got {len(thresholds)}."
        )
    return thresholds


def _ensure_video_storage(
    octree: VolumetricOctree,
    depth: int,
    pt: int,
    ph: int,
    pw: int,
    dtype: torch.dtype,
) -> None:
    n_d = int(octree.nnum[depth].item())
    octree.video_patch[depth] = torch.zeros(
        n_d, 12, pt, ph, pw, device=octree.device, dtype=dtype
    )
    octree.video_patch_error[depth] = torch.zeros(n_d, 1, device=octree.device, dtype=dtype)
    octree.video_patch_mask[depth] = torch.zeros(n_d, dtype=torch.bool, device=octree.device)
    octree.video_patch_mask_full[depth] = torch.zeros(n_d, dtype=torch.bool, device=octree.device)


def _mark_depth_as_terminal(octree: VolumetricOctree, depth: int) -> None:
    n_d = int(octree.nnum[depth].item())
    octree.children[depth] = torch.full((n_d,), -1, dtype=torch.int32, device=octree.device)
    octree.nnum_nempty[depth] = torch.tensor(0, dtype=torch.long)


def _init_missing_depths(
    octree: VolumetricOctree,
    patch_size: Tuple[int, int, int],
    dtype: torch.dtype,
) -> None:
    pt, ph, pw = patch_size
    for d in range(octree.depth + 1):
        if octree.keys[d] is None:
            octree.keys[d] = torch.empty(0, dtype=torch.long, device=octree.device)
        if octree.children[d] is None:
            octree.children[d] = torch.empty(0, dtype=torch.int32, device=octree.device)
        if octree.keys[d].numel() == 0:
            octree.nnum[d] = torch.tensor(0, dtype=torch.long)
            octree.nnum_nempty[d] = torch.tensor(0, dtype=torch.long)
        if octree.video_patch[d] is None:
            n_d = int(octree.nnum[d].item())
            octree.video_patch[d] = torch.zeros(
                n_d, 12, pt, ph, pw, device=octree.device, dtype=dtype
            )
        if octree.video_patch_error[d] is None:
            n_d = int(octree.nnum[d].item())
            octree.video_patch_error[d] = torch.zeros(n_d, 1, device=octree.device, dtype=dtype)
        if octree.video_patch_mask[d] is None:
            n_d = int(octree.nnum[d].item())
            octree.video_patch_mask[d] = torch.zeros(n_d, dtype=torch.bool, device=octree.device)
        if octree.video_patch_mask_full[d] is None:
            n_d = int(octree.nnum[d].item())
            octree.video_patch_mask_full[d] = torch.zeros(
                n_d, dtype=torch.bool, device=octree.device
            )




def _valid_time_masks_from_x(
    octree: VolumetricOctree,
    depth: int,
    pt: int,
    t_valid: int,
    x: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if x.numel() == 0:
        z = torch.zeros(0, dtype=torch.bool, device=octree.device)
        return z, z
    span = 1 << (octree.depth - depth)
    t_start = x.long() * span * pt
    t_end = t_start + span * pt
    overlap_valid = t_start < int(t_valid)
    full_valid = t_end <= int(t_valid)
    return overlap_valid, full_valid






def _gather_dense_blocks_from_grid(
    dense_grid: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    rows: torch.Tensor,
) -> torch.Tensor:
    return dense_grid[x[rows], y[rows], z[rows]].contiguous()


def _evaluate_depth(
    octree: VolumetricOctree,
    video: torch.Tensor,
    *,
    depth: int,
    patch_size: Tuple[int, int, int],
    error_threshold: float,
    error_norm: ErrorNorm,
    t_valid: int,
    eval_chunk_size: Optional[int],
    profile: Profile | None = None,
) -> torch.Tensor:
    pt, ph, pw = patch_size
    n_d = int(octree.nnum[depth].item())
    split_mask = torch.zeros(n_d, dtype=torch.bool, device=octree.device)
    if n_d == 0:
        return split_mask

    x, y, z, _ = _profile_call(
        profile,
        video.device,
        "key_to_xyz",
        lambda: key2xyz(octree.keys[depth], depth),
    )
    x = x.long()
    y = y.long()
    z = z.long()
    overlap_valid, full_valid = _profile_call(
        profile,
        video.device,
        "valid_time_mask",
        lambda: _valid_time_masks_from_x(octree, depth, pt, t_valid, x),
    )
    def _mark_partial_split() -> None:
        split_mask[overlap_valid & ~full_valid] = True

    _profile_call(profile, video.device, "mark_partial_split", _mark_partial_split)
    full_rows = _profile_call(
        profile,
        video.device,
        "full_valid_nonzero",
        lambda: full_valid.nonzero(as_tuple=True)[0],
    )
    if full_rows.numel() == 0:
        return split_mask

    span = 1 << (octree.depth - depth)
    block_t, block_h, block_w = span * pt, span * ph, span * pw
    grid = 1 << depth
    dense_grid = _profile_call(
        profile,
        video.device,
        "make_dense_grid_view",
        lambda: video.view(3, grid, block_t, grid, block_h, grid, block_w).permute(
            1, 3, 5, 0, 2, 4, 6
        ),
    )
    chunk_size = _resolve_eval_chunk_size(
        channels=3,
        block_t=block_t,
        block_h=block_h,
        block_w=block_w,
        dtype=video.dtype,
        eval_chunk_size=eval_chunk_size,
        device=video.device,
    )

    def _process_rows(rows: torch.Tensor) -> None:
        _profile_add(profile, "eval_chunks", 1.0)
        _profile_add(profile, "eval_rows", float(rows.numel()))
        blocks = _profile_call(
            profile,
            video.device,
            "gather_dense_blocks",
            lambda: _gather_dense_blocks_from_grid(dense_grid, x, y, z, rows),
        )
        feat = _profile_call(
            profile,
            video.device,
            "fit_rgb_grad12",
            lambda: fit_rgb_grad12_patch_span(blocks, span=span),
        )
        recon = _profile_call(
            profile,
            video.device,
            "decode_rgb_grad12",
            lambda: decode_rgb_grad12_patch(feat, span=span),
        )

        def _compute_errors() -> torch.Tensor:
            if error_norm == "max":
                return (blocks - recon).abs().flatten(1).amax(dim=1)
            return ((blocks - recon) ** 2).flatten(1).mean(dim=1)

        errs = _profile_call(profile, video.device, "compute_error", _compute_errors)

        def _write_rows() -> None:
            leaf = errs <= error_threshold
            octree.video_patch[depth][rows] = feat.to(octree.video_patch[depth].dtype)
            octree.video_patch_error[depth][rows, 0] = errs.to(
                octree.video_patch_error[depth].dtype
            )
            octree.video_patch_mask[depth][rows] = leaf
            octree.video_patch_mask_full[depth][rows] = leaf
            split_mask[rows] = ~leaf

        _profile_call(profile, video.device, "write_eval_rows", _write_rows)

    if int(full_rows.numel()) <= chunk_size:
        _process_rows(full_rows)
        return split_mask

    for start in range(0, int(full_rows.numel()), chunk_size):
        _process_rows(full_rows[start : start + chunk_size])
    return split_mask


def _save_finest_depth(
    octree: VolumetricOctree,
    video: torch.Tensor,
    *,
    patch_size: Tuple[int, int, int],
    t_valid: int,
) -> None:
    pt, ph, pw = patch_size
    depth = int(octree.depth)
    n_d = int(octree.nnum[depth].item())
    _ensure_video_storage(octree, depth, pt, ph, pw, video.dtype)
    if n_d == 0:
        return

    feature_video = rgb_to_grad12_volume(video[:, : int(t_valid)])
    if int(t_valid) < video.shape[1]:
        feature_video = F.pad(feature_video, (0, 0, 0, 0, 0, video.shape[1] - int(t_valid)))
    n = 1 << depth
    keys = octree.keys[depth]
    x, y, z, _ = key2xyz(keys, depth)
    v_grid = feature_video.view(12, n, pt, n, ph, n, pw).permute(1, 3, 5, 0, 2, 4, 6)
    patches = v_grid[x.long(), y.long(), z.long()].contiguous()

    overlap_valid, full_valid = _valid_time_masks_from_x(octree, depth, pt, t_valid, x)
    rows = overlap_valid.nonzero(as_tuple=True)[0]
    octree.video_patch[depth][rows] = patches[rows].to(octree.video_patch[depth].dtype)
    octree.video_patch_error[depth][rows, 0] = 0
    octree.video_patch_mask[depth][rows] = True
    octree.video_patch_mask_full[depth][rows] = full_valid[rows]
    _mark_depth_as_terminal(octree, depth)


def _resolve_eval_chunk_size(
    *,
    channels: int,
    block_t: int,
    block_h: int,
    block_w: int,
    dtype: torch.dtype,
    eval_chunk_size: Optional[int],
    device: torch.device,
) -> int:
    if eval_chunk_size is not None:
        if eval_chunk_size <= 0:
            raise ValueError(
                f"eval_chunk_size must be positive when provided, got {eval_chunk_size}."
            )
        return int(eval_chunk_size)

    target_bytes = 1024 * 1024 * 1024 if device.type == "cuda" else 64 * 1024 * 1024
    elem_size = torch.tensor([], dtype=dtype).element_size()
    elems_per_node = int(channels * block_t * block_h * block_w)
    bytes_per_node = max(elems_per_node * elem_size * 3, 1)
    return max(1, min(8192, target_bytes // bytes_per_node))
