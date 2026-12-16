"""All-level fitting and batch-major Morton compaction on aligned video grids."""
from __future__ import annotations

import torch

from .sparse_video import (SparseVideoInputMeta, SparseVideoModelInput, SparseVideoParentGridMap,
                           _morton3, _normalize_topdown_error_thresholds, _profile_call)
from .topdown.grad12 import fit_rgb_grad12_patch_span_with_error, rgb_to_grad12_volume

_LAYOUTS = {}


def _layout(shape, patch, depth, full_depth, device, batch_size=1):
    key = (shape, patch, depth, full_depth, str(device), batch_size)
    if key in _LAYOUTS:
        return _LAYOUTS[key]
    starts, depths, offsets, grids = [], [], [], []
    total = 0
    for d in range(full_depth, depth + 1):
        span = 1 << (depth - d)
        grid = tuple(size // (p * span) for size, p in zip(shape, patch))
        coords = torch.stack(torch.meshgrid(*(torch.arange(n) for n in grid), indexing="ij"), -1).reshape(-1, 3)
        offsets.append(total)
        grids.append(grid)
        starts.append(coords * span)
        depths.append(torch.full((len(coords),), d, dtype=torch.long))
        total += len(coords)
    starts, depths = torch.cat(starts), torch.cat(depths)
    span = 1 << (depth - depths)
    frames = shape[0] // batch_size
    local = starts.clone()
    batch = local[:, 0] // (frames // patch[0])
    local[:, 0] %= frames // patch[0]
    bits = max(depth + 1, max(2 * frames // patch[0], 2 * shape[1] // patch[1],
                            2 * shape[2] // patch[2]).bit_length())
    if 3 * bits + (batch_size - 1).bit_length() > 62:
        raise ValueError("Morton layout exceeds int64 capacity")
    permutation = torch.argsort((batch << (3 * bits)) + _morton3(2 * local + span[:, None], bits))
    inverse = torch.empty_like(permutation)
    inverse[permutation] = torch.arange(total)
    ancestors = []
    for k, (offset, grid) in enumerate(zip(offsets[:-1], grids[:-1])):
        coords = starts // (1 << (depth - full_depth - k))
        index = offset + (coords[:, 0] * grid[1] + coords[:, 1]) * grid[2] + coords[:, 2]
        ancestors.append(torch.where(depths >= full_depth + k, index, -1))
    value = dict(offsets=offsets, grids=grids, count=total, frames=frames, batch_size=batch_size,
                 starts=starts, depths=depths, permutation=permutation, inverse=inverse,
                 ancestors=torch.stack(ancestors, 1),
                 origins_sorted=local[permutation] * torch.tensor([patch[0], 1, 1]))
    value = {name: item.to(device=device, dtype=torch.int32) if isinstance(item, torch.Tensor) else item
             for name, item in value.items()}
    _LAYOUTS[key] = value
    return value


def _reference(video, layout, patch, depth, full_depth, thresholds, error_norm, routing):
    """CPU reference; CUDA uses fused direct-RGB kernels instead of these copies."""
    pt, ph, pw = patch
    features, errors = [], []
    for k, grid in enumerate(layout["grids"][:-1]):
        span = 1 << (depth - full_depth - k)
        blocks = video.reshape(3, grid[0], pt * span, grid[1], ph * span, grid[2], pw * span)
        blocks = blocks.permute(1, 3, 5, 0, 2, 4, 6).reshape(-1, 3, pt * span, ph * span, pw * span)
        feat, error = fit_rgb_grad12_patch_span_with_error(blocks, span, error_norm)
        features.append(feat.flatten(1))
        errors.append(error)
    features, errors = torch.cat(features), torch.cat(errors)
    anc = layout["ancestors"].long()
    split = ~(errors[anc.clamp_min(0)] <= errors.new_tensor(thresholds))
    level = layout["depths"] - full_depth
    columns = torch.arange(len(thresholds))
    reached = torch.where(columns[None] < level[:, None], split, True).all(1)
    own_split = torch.cat([~(errors <= errors.new_tensor(thresholds)[level[:len(errors)].long()]),
                          torch.zeros(layout["count"] - len(errors), dtype=torch.bool)])
    leaf = (reached & ~own_split)[layout["permutation"].long()]
    prefix = leaf.long().cumsum(0) - 1
    ids = layout["permutation"].long()[leaf]
    tokens = video.new_empty((len(ids), 12 * pt * ph * pw))
    coarse = ids < len(features)
    tokens[coarse] = features[ids[coarse]]
    coords = layout["starts"][ids].long()
    fine_coords = coords[~coarse]
    if len(fine_coords):
        grid = layout["grids"][-1]
        fine = torch.cat([rgb_to_grad12_volume(part) for part in video.split(layout["frames"], dim=1)], dim=1)
        fine = fine.reshape(12, grid[0], pt, grid[1], ph, grid[2], pw)
        fine = fine.permute(1, 3, 5, 0, 2, 4, 6)
        tokens[~coarse] = fine[fine_coords[:, 0], fine_coords[:, 1], fine_coords[:, 2]].flatten(1)
    parent_map = None
    if routing:
        grid = layout["grids"][-2]
        parents = torch.arange(layout["offsets"][-2], layout["offsets"][-1])
        owner = torch.full((len(parents),), -1, dtype=torch.long)
        for index in layout["ancestors"][parents].long().unbind(1):
            position = layout["inverse"][index].long()
            owner = torch.where(leaf[position], prefix[position], owner)
        split_parents = (owner < 0).nonzero(as_tuple=True)[0]
        parent_coords = layout["starts"][parents[split_parents]].long()
        octants = torch.tensor([[t, h, w] for t in range(2) for h in range(2) for w in range(2)])
        child = parent_coords[:, None] + octants[None]
        fine_grid = layout["grids"][-1]
        child_ids = layout["offsets"][-1] + (child[..., 0] * fine_grid[1] + child[..., 1]) * fine_grid[2] + child[..., 2]
        child_rows = prefix[layout["inverse"][child_ids].long()]
        parent_map = SparseVideoParentGridMap(depth - 1, grid, 1, owner, split_parents, child_rows)
    return _result(tokens, coords, layout["depths"][ids].long(), patch, depth, parent_map)


def _result(tokens, starts, depths, patch, depth, parent_map, spatial_shape=None):
    span = 1 << (depth - depths)
    units = starts.new_tensor([patch[0], 1, 1])
    coords = starts * units
    bounds = torch.cat([coords, (starts + span[:, None]) * units], 1)
    spatial_shape = spatial_shape or tuple((coords.amax(0) + 1).tolist())
    meta = SparseVideoInputMeta(coords, depths[:, None], torch.zeros_like(depths[:, None]),
                               depths.new_tensor([[len(tokens)]]), spatial_shape,
                               coord_hwt_bounds=bounds, token_order="morton", parent_grid_map=parent_map)
    return SparseVideoModelInput(tokens, meta)


@torch.no_grad()
def build_static_topdown_rgb_grad12_model_input(
    videos, *, patch_size, depth, full_depth, error_threshold, error_norm="max", device="cpu",
    token_order="morton", build_parent_grid_map=True, profile=None,
):
    patch = tuple(int(value) for value in patch_size)
    depth, full_depth = int(depth), int(full_depth)
    shape = tuple(videos[0].shape[1:]) if len(videos) else ()
    supported = (len(shape) == 3 and len(patch) == 3 and min(patch) > 0 and 0 <= full_depth < depth
                 and tuple(videos[0].shape[:1]) == (3,) and torch.is_floating_point(videos[0])
                 and videos[0].dtype in {torch.float16, torch.float32}
                 and token_order == "morton" and error_norm in {"max", "mse"}
                 and all(size > 0 and size % (p << (depth - full_depth)) == 0
                         for size, p in zip(shape, patch))
                 and all(v.shape == videos[0].shape and v.dtype == videos[0].dtype
                         and v.device == videos[0].device for v in videos))
    if not supported:
        raise ValueError("Static Morton construction requires aligned, uniform RGB tiles in fp16 or fp32.")
    thresholds = _normalize_topdown_error_thresholds(error_threshold, depth=depth, full_depth=full_depth)
    video = (videos[0] if len(videos) == 1 else torch.cat(list(videos), dim=1)).to(device).contiguous()
    layout = _layout(tuple(video.shape[1:]), patch, depth, full_depth, video.device, len(videos))
    if not video.is_cuda:
        result = _reference(video, layout, patch, depth, full_depth, thresholds, error_norm, build_parent_grid_map)
    else:
        from .topdown.static_triton import build_cuda
        result = _profile_call(profile, video.device, "static_build",
                              lambda: build_cuda(video, layout, patch, depth, full_depth, thresholds,
                                                 error_norm, build_parent_grid_map))
    meta = result.meta
    batch = meta.coord_hwt[:, 0] // shape[0]
    meta.coord_hwt[:, 0] -= batch * shape[0]
    meta.coord_hwt_bounds[:, 0] -= batch * shape[0]
    meta.coord_hwt_bounds[:, 3] -= batch * shape[0]
    meta.batch_id = batch[:, None]
    if not video.is_cuda:
        meta.batch_n_token = torch.bincount(batch, minlength=len(videos))[:, None]
        meta.spatial_shape = tuple((meta.coord_hwt.amax(0) + 1).tolist())
    if meta.parent_grid_map is not None:
        grid = meta.parent_grid_map.grid_shape
        meta.parent_grid_map.grid_shape = (grid[0] // len(videos), *grid[1:])
        meta.parent_grid_map.batch_size = len(videos)
    return result
