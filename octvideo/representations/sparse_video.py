from __future__ import annotations

from dataclasses import dataclass
import time
from typing import TYPE_CHECKING, List, Literal, Sequence, Tuple

import torch
if TYPE_CHECKING:
    from .volumetric_octree import VideoFeatureMode, VolumetricOctree

# Collected rows are internal; public builders finalize hierarchical/Morton order.
TokenOrder = Literal["collected", "hierarchical", "morton"]
SparseVideoBuildMode = Literal["top_down"]
SparseVideoErrorThreshold = float | Sequence[float]

_LOCAL_KEY_MASK = (1 << 48) - 1


def _validate_token_order(token_order: str) -> TokenOrder:
    if token_order not in {"collected", "hierarchical", "morton"}:
        raise ValueError(
            "token_order must be one of {'collected', 'hierarchical', 'morton'}, "
            f"got {token_order!r}.")
    return token_order


def _validate_build_mode(build_mode: str) -> SparseVideoBuildMode:
    if build_mode != "top_down":
        raise ValueError(
            "The released representation supports build_mode='top_down' only.")
    return build_mode


def _normalize_topdown_error_thresholds(
    error_threshold: SparseVideoErrorThreshold,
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


def _compute_batch_n_token(batch_id: torch.LongTensor,
                           batch_size: int) -> torch.LongTensor:
    if batch_id.numel() == 0:
        return torch.zeros(batch_size,
                           1,
                           dtype=torch.long,
                           device=batch_id.device)
    if batch_size == 1:
        return batch_id.new_full((1, 1), int(batch_id.shape[0]))
    return torch.bincount(batch_id[:, 0],
                          minlength=batch_size).view(-1,
                                                     1).to(dtype=torch.long)


def _compute_spatial_shape(
        coord_hwt: torch.LongTensor) -> Tuple[int, int, int]:
    if coord_hwt.numel() == 0:
        return (0, 0, 0)
    values = coord_hwt.amax(dim=0).add(1).tolist()
    return (int(values[0]), int(values[1]), int(values[2]))


def _profile_sync(device: torch.device | str) -> None:
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _profile_add(profile: dict[str, float] | None, key: str,
                 value: float) -> None:
    if profile is not None:
        profile[key] = float(profile.get(key, 0.0)) + float(value)


def _profile_call(profile: dict[str, float] | None, device: torch.device | str,
                  key: str, fn):
    if profile is None:
        return fn()
    _profile_sync(device)
    t0 = time.perf_counter()
    out = fn()
    _profile_sync(device)
    _profile_add(profile, key, time.perf_counter() - t0)
    return out


def _hierarchical_sort_permutation(
        meta: "SparseVideoInputMeta") -> torch.LongTensor:
    if meta.chunk_id is None or meta.local_shuffled_key is None:
        raise ValueError(
            "hierarchical sparse-video ordering requires meta.chunk_id and "
            "meta.local_shuffled_key.")
    n = meta.coord_hwt.shape[0]
    perm = torch.arange(n, dtype=torch.long, device=meta.coord_hwt.device)
    if n == 0:
        return perm
    for key in (
            meta.local_shuffled_key[:, 0],
            meta.chunk_id[:, 0],
            meta.depth[:, 0],
            meta.batch_id[:, 0],
    ):
        perm = perm[torch.argsort(key[perm], stable=True)]
    return perm


_MORTON_SPREAD_LUT_CACHE: dict[tuple[str, int], torch.LongTensor] = {}


def _morton_spread_lut(device: torch.device, bits: int) -> torch.LongTensor:
    cache_key = (str(device), int(bits))
    cached = _MORTON_SPREAD_LUT_CACHE.get(cache_key)
    if cached is not None:
        return cached

    values = [
        sum(((value >> bit) & 1) << (3 * bit) for bit in range(int(bits)))
        for value in range(1 << int(bits))
    ]
    lut = torch.tensor(values, dtype=torch.long, device=device)
    _MORTON_SPREAD_LUT_CACHE[cache_key] = lut
    return lut


def _morton3(coords: torch.Tensor, bits: int) -> torch.LongTensor:
    lut = _morton_spread_lut(coords.device, int(bits))
    return (lut[coords[:, 0]]
            | (lut[coords[:, 1]] << 1)
            | (lut[coords[:, 2]] << 2))


def morton_center_sort_permutation(
    meta: "SparseVideoInputMeta",
    *,
    patch_t: int,
    depth: int,
) -> torch.LongTensor:
    """Sort each sample by the Morton key of each leaf's geometric center."""
    if meta.coord_hwt_bounds is None:
        raise ValueError("Morton ordering requires coord_hwt_bounds metadata.")
    bounds = meta.coord_hwt_bounds.long()
    centers = bounds[:, :3] + bounds[:, 3:]
    centers[:, 0] = torch.div(
        bounds[:, 0], int(patch_t), rounding_mode="floor") + torch.div(
            bounds[:, 3] + int(patch_t) - 1,
            int(patch_t),
            rounding_mode="floor",
        )
    bits = int(depth) + 1
    morton = _morton3(centers, bits)
    composite = (morton if int(meta.batch_n_token.shape[0]) == 1 else
                 (meta.batch_id[:, 0].long() << (3 * bits)) | morton)
    # Valid octree leaves are disjoint, so their geometric centers, and hence
    # their per-sample composite keys, are unique. Stability is unnecessary.
    return torch.argsort(composite)


@dataclass
class SparseVideoParentGridMap:
    """Compact token routing from sparse leaves to one regular parent grid."""

    target_depth: int
    grid_shape: Tuple[int, int, int]
    batch_size: int
    owner_index: torch.LongTensor
    """Token row for every non-split parent-grid cell, or -1 for split cells."""
    split_flat_index: torch.LongTensor
    """Flattened parent-grid rows represented by eight finest-depth children."""
    child_index: torch.LongTensor
    """Token rows shaped ``(num_split_cells, 8)`` in fixed T/H/W octant order."""

    def to(
        self,
        device: torch.device | str,
        non_blocking: bool = False,
    ) -> "SparseVideoParentGridMap":
        return SparseVideoParentGridMap(
            target_depth=self.target_depth,
            grid_shape=self.grid_shape,
            batch_size=self.batch_size,
            owner_index=self.owner_index.to(device=device,
                                            non_blocking=non_blocking),
            split_flat_index=self.split_flat_index.to(
                device=device, non_blocking=non_blocking),
            child_index=self.child_index.to(device=device,
                                            non_blocking=non_blocking),
        )

    def remap_token_rows(
        self,
        permutation: torch.LongTensor,
    ) -> "SparseVideoParentGridMap":
        """Update token-row references after ``tokens = tokens[permutation]``."""
        old_to_new = torch.empty_like(permutation)
        old_to_new[permutation] = torch.arange(
            int(permutation.numel()),
            dtype=torch.long,
            device=permutation.device,
        )
        owner = self.owner_index.clone()
        valid_owner = owner >= 0
        owner[valid_owner] = old_to_new[owner[valid_owner]]
        return SparseVideoParentGridMap(
            target_depth=self.target_depth,
            grid_shape=self.grid_shape,
            batch_size=self.batch_size,
            owner_index=owner,
            split_flat_index=self.split_flat_index,
            child_index=old_to_new[self.child_index],
        )


def _reorder_sparse_video_meta(
    meta: "SparseVideoInputMeta",
    perm: torch.LongTensor,
    *,
    token_order: TokenOrder | None = None,
    batch_n_token: torch.LongTensor | None = None,
) -> "SparseVideoInputMeta":
    return SparseVideoInputMeta(
        coord_hwt=meta.coord_hwt[perm],
        coord_hwt_bounds=(None if meta.coord_hwt_bounds is None else
                          meta.coord_hwt_bounds[perm]),
        depth=meta.depth[perm],
        batch_id=meta.batch_id[perm],
        batch_n_token=batch_n_token
        if batch_n_token is not None else meta.batch_n_token,
        spatial_shape=meta.spatial_shape,
        chunk_id=meta.chunk_id[perm] if meta.chunk_id is not None else None,
        local_shuffled_key=(meta.local_shuffled_key[perm]
                            if meta.local_shuffled_key is not None else None),
        token_order=meta.token_order if token_order is None else token_order,
        parent_grid_map=(None if meta.parent_grid_map is None else
                         meta.parent_grid_map.remap_token_rows(perm)),
    )


def _reorder_sparse_video_input(
    tokens: torch.Tensor,
    meta: "SparseVideoInputMeta",
    perm: torch.LongTensor,
    *,
    token_order: TokenOrder | None = None,
    batch_n_token: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, "SparseVideoInputMeta"]:
    return (
        tokens[perm],
        _reorder_sparse_video_meta(
            meta,
            perm,
            token_order=token_order,
            batch_n_token=batch_n_token,
        ),
    )


@dataclass
class SparseVideoInputMeta:
    """Auxiliary metadata returned by SparseVideo.build_input()."""

    coord_hwt: torch.LongTensor
    """Integer (T, H, W) grid indices per token (global along time within batch instance)."""
    depth: torch.LongTensor
    batch_id: torch.LongTensor
    batch_n_token: torch.LongTensor
    spatial_shape: Tuple[int, int, int]
    """Extents ``(T_size, H_size, W_size)`` with ``coord_hwt[:, k] in [0, size_k)`` (max index + 1)."""
    coord_hwt_bounds: torch.LongTensor | None = None
    """Optional ``(N, 6)`` half-open token bounds ``[t0,h0,w0,t1,h1,w1)``."""
    chunk_id: torch.LongTensor | None = None
    local_shuffled_key: torch.LongTensor | None = None
    token_order: TokenOrder = "collected"
    parent_grid_map: SparseVideoParentGridMap | None = None

    def to(
        self,
        device: torch.device | str,
        non_blocking: bool = False,
    ) -> "SparseVideoInputMeta":
        return SparseVideoInputMeta(
            coord_hwt=self.coord_hwt.to(device=device,
                                        non_blocking=non_blocking),
            coord_hwt_bounds=(None if self.coord_hwt_bounds is None else
                              self.coord_hwt_bounds.to(
                                  device=device, non_blocking=non_blocking)),
            depth=self.depth.to(device=device, non_blocking=non_blocking),
            batch_id=self.batch_id.to(device=device,
                                      non_blocking=non_blocking),
            batch_n_token=self.batch_n_token.to(device=device,
                                                non_blocking=non_blocking),
            spatial_shape=self.spatial_shape,
            chunk_id=(None if self.chunk_id is None else self.chunk_id.to(
                device=device, non_blocking=non_blocking)),
            local_shuffled_key=(None if self.local_shuffled_key is None else
                                self.local_shuffled_key.to(
                                    device=device, non_blocking=non_blocking)),
            token_order=self.token_order,
            parent_grid_map=(None if self.parent_grid_map is None else
                             self.parent_grid_map.to(
                                 device=device,
                                 non_blocking=non_blocking,
                             )),
        )


def build_sparse_to_parent_grid_map(
    meta: SparseVideoInputMeta,
    *,
    sparse_depth: int,
    patch_t: int,
    grid_shape: Tuple[int, int, int],
    validate: bool = False,
) -> SparseVideoParentGridMap:
    """Build the compact depth-(D-1) routing consumed by copy-pool resampling."""
    sparse_depth = int(sparse_depth)
    target_depth = sparse_depth - 1
    patch_t = int(patch_t)
    grid_shape = tuple(int(value) for value in grid_shape)
    if sparse_depth <= 0:
        raise ValueError(f"sparse_depth must be positive, got {sparse_depth}.")
    if patch_t <= 0 or len(grid_shape) != 3 or min(grid_shape) <= 0:
        raise ValueError(
            f"expected positive patch_t and three-dimensional grid_shape, "
            f"got patch_t={patch_t}, grid_shape={grid_shape}.")
    if meta.coord_hwt_bounds is None:
        raise ValueError(
            "parent-grid routing requires coord_hwt_bounds metadata.")

    device = meta.depth.device
    bounds = meta.coord_hwt_bounds.to(device=device, dtype=torch.long)
    depth = meta.depth[:, 0].to(device=device, dtype=torch.long)
    batch_id = meta.batch_id[:, 0].to(device=device, dtype=torch.long)
    batch_size = int(meta.batch_n_token.shape[0])
    grid_t, grid_h, grid_w = grid_shape
    cells_per_video = grid_t * grid_h * grid_w
    total_cells = batch_size * cells_per_video
    finest_span = 1 << (sparse_depth - target_depth)
    units = torch.tensor(
        [finest_span * patch_t, finest_span, finest_span],
        dtype=torch.long,
        device=device,
    )
    starts = torch.div(bounds[:, :3], units, rounding_mode="floor")
    ends = torch.div(bounds[:, 3:] + units - 1, units, rounding_mode="floor")
    owner_index = torch.full((total_cells, ),
                             -1,
                             dtype=torch.long,
                             device=device)

    def flat_cell_index(batch: torch.Tensor,
                        coords: torch.Tensor) -> torch.Tensor:
        return ((batch * grid_t + coords[:, 0]) * grid_h +
                coords[:, 1]) * grid_w + coords[:, 2]

    for current_depth in range(target_depth + 1):
        rows = (depth == current_depth).nonzero(as_tuple=True)[0]
        if rows.numel() == 0:
            continue
        offsets = _make_full_depth_coords(target_depth - current_depth, device)
        coords = starts[rows, None, :] + offsets[None, :, :]
        valid = (coords < ends[rows, None, :]).all(dim=-1)
        expanded_rows = rows[:, None].expand(-1, int(offsets.shape[0]))[valid]
        coords = coords[valid]
        owner_index.index_copy_(
            0,
            flat_cell_index(batch_id[expanded_rows], coords),
            expanded_rows,
        )

    child_rows = (depth == sparse_depth).nonzero(as_tuple=True)[0]
    if child_rows.numel() == 0:
        split_flat_index = torch.zeros(0, dtype=torch.long, device=device)
        child_index = torch.zeros(0, 8, dtype=torch.long, device=device)
    else:
        child_units = torch.div(units, 2, rounding_mode="floor")
        child_start = bounds[child_rows, :3]
        parent_coords = torch.div(child_start, units, rounding_mode="floor")
        child_bits = torch.div(
            child_start - parent_coords * units,
            child_units,
            rounding_mode="floor",
        )
        child_slot = ((child_bits[:, 0] * 2 + child_bits[:, 1]) * 2 +
                      child_bits[:, 2])
        parent_flat = flat_cell_index(batch_id[child_rows], parent_coords)
        order = torch.argsort(parent_flat * 8 + child_slot)
        if int(order.numel()) % 8:
            raise ValueError(
                "finest-depth leaves must form complete groups of eight.")
        child_index = child_rows[order].reshape(-1, 8)
        parent_groups = parent_flat[order].reshape(-1, 8)
        split_flat_index = parent_groups[:, 0]
        if validate:
            slot_groups = child_slot[order].reshape(-1, 8)
            expected_slots = torch.arange(8, dtype=torch.long,
                                          device=device).view(1, 8)
            if not bool((slot_groups == expected_slots).all()):
                raise ValueError(
                    "finest-depth leaves must contain each octant exactly once."
                )
            if not bool((parent_groups == split_flat_index[:, None]).all()):
                raise ValueError(
                    "finest-depth child groups cross parent-grid cells.")
            covered = owner_index >= 0
            covered[split_flat_index] = True
            if not bool(covered.all()):
                raise ValueError(
                    "sparse leaves do not fully cover the parent grid.")

    return SparseVideoParentGridMap(
        target_depth=target_depth,
        grid_shape=grid_shape,
        batch_size=batch_size,
        owner_index=owner_index,
        split_flat_index=split_flat_index,
        child_index=child_index,
    )


@dataclass
class SparseVideoModelInput:
    """Trainer-facing sparse-video model input."""

    tokens: torch.Tensor
    meta: SparseVideoInputMeta

    def to(
        self,
        device: torch.device | str,
        non_blocking: bool = False,
    ) -> "SparseVideoModelInput":
        return SparseVideoModelInput(
            tokens=self.tokens.to(device=device, non_blocking=non_blocking),
            meta=self.meta.to(device=device, non_blocking=non_blocking),
        )


class SparseVideo:
    """A sparse video represented by multiple time-chunked VolumetricOctrees.

    Notes:
        - Each batch instance owns a list of octrees, one per time chunk.
        - Patch features are not cached here; they are gathered on demand from
          each underlying octree.
    """

    patch_size: Tuple[int, int, int]
    depth: int
    full_depth: int
    error_threshold: SparseVideoErrorThreshold
    error_norm: Literal["mse", "max"]
    feature_mode: VideoFeatureMode
    build_mode: SparseVideoBuildMode
    device: str
    octrees_by_batch: List[List[VolumetricOctree]]
    chunk_t_offset_by_batch: List[List[int]]
    total_valid_t_by_batch: List[int]

    @property
    def batch_size(self) -> int:
        return len(self.octrees_by_batch)

    @property
    def batch_n_octree(self) -> torch.LongTensor:
        vals = [len(xs) for xs in self.octrees_by_batch]
        return torch.tensor(vals, dtype=torch.long).view(-1, 1)

    @property
    def t_chunk_max(self) -> int:
        return (1 << self.depth) * int(self.patch_size[0])

    @classmethod
    def from_video(cls,
                   video: torch.Tensor,
                   *,
                   patch_size: Tuple[int, int, int],
                   depth: int,
                   full_depth: int = 1,
                   error_threshold: SparseVideoErrorThreshold,
                   error_norm: Literal['mse', 'max'] = 'max',
                   feature_mode: VideoFeatureMode = 'rgb_grad12',
                   build_mode: SparseVideoBuildMode = 'top_down',
                   device: str = 'cpu',
                   merge_eval_chunk_size: int | None = None,
                   profile: dict[str, float] | None = None) -> 'SparseVideo':
        """Build a single-instance SparseVideo from one CTHW tensor."""
        from .topdown.builder import build_topdown_rgb_grad12_octree
        from .volumetric_octree import _validate_video_feature_mode

        feature_mode = _validate_video_feature_mode(feature_mode)
        build_mode = _validate_build_mode(build_mode)
        if build_mode == 'top_down' and feature_mode != 'rgb_grad12':
            raise ValueError(
                "build_mode='top_down' currently requires feature_mode='rgb_grad12'."
            )
        if video.ndim != 4:
            raise ValueError(
                f'video must be 4D (C,T,H,W), got ndim={video.ndim}.')
        pt, ph, pw = (int(patch_size[0]), int(patch_size[1]),
                      int(patch_size[2]))
        if min(pt, ph, pw) <= 0:
            raise ValueError(f'patch_size must be positive, got {patch_size}.')
        n = 1 << int(depth)
        c, t, h, w = video.shape
        exp_h, exp_w = (n * ph, n * pw)
        if (h, w) != (exp_h, exp_w):
            raise ValueError(
                f'video spatial shape (H,W) {(h, w)} must equal {(exp_h, exp_w)} for depth={depth}, patch_size={patch_size}.'
            )
        if t <= 0:
            raise ValueError('video must contain at least 1 frame.')
        t_chunk_max = n * pt
        video_dev = video.to(device)
        octrees: List[VolumetricOctree] = []
        offsets: List[int] = []
        start = 0
        while start < t:
            end = min(start + t_chunk_max, t)
            chunk = video_dev[:, start:end]
            octree = build_topdown_rgb_grad12_octree(
                chunk,
                patch_size=(pt, ph, pw),
                depth=int(depth),
                full_depth=int(full_depth),
                error_threshold=error_threshold,
                error_norm=error_norm,
                device=device,
                eval_chunk_size=merge_eval_chunk_size,
                profile=profile)
            octrees.append(octree)
            offsets.append(start)
            start = end
        return cls(patch_size=(pt, ph, pw),
                   depth=int(depth),
                   full_depth=int(full_depth),
                   error_threshold=error_threshold,
                   error_norm=error_norm,
                   feature_mode=feature_mode,
                   build_mode=build_mode,
                   device=device,
                   octrees_by_batch=[octrees],
                   chunk_t_offset_by_batch=[offsets],
                   total_valid_t_by_batch=[int(t)])

    @staticmethod
    def merge(items: Sequence['SparseVideo']) -> 'SparseVideo':
        """Merge single/multi-instance SparseVideo objects into a larger batch."""
        if len(items) == 0:
            raise ValueError('items must be non-empty.')
        ref = items[0]
        for it in items[1:]:
            same = it.patch_size == ref.patch_size and it.depth == ref.depth and (
                it.full_depth
                == ref.full_depth) and (it.error_norm == ref.error_norm) and (
                    it.feature_mode
                    == ref.feature_mode) and (it.build_mode == ref.build_mode)
            if not same:
                raise ValueError('SparseVideo configs must match to merge.')
        octrees_by_batch: List[List[VolumetricOctree]] = []
        offsets_by_batch: List[List[int]] = []
        total_valid_t_by_batch: List[int] = []
        for it in items:
            octrees_by_batch.extend(it.octrees_by_batch)
            offsets_by_batch.extend(it.chunk_t_offset_by_batch)
            total_valid_t_by_batch.extend(it.total_valid_t_by_batch)
        return SparseVideo(patch_size=ref.patch_size,
                           depth=ref.depth,
                           full_depth=ref.full_depth,
                           error_threshold=ref.error_threshold,
                           error_norm=ref.error_norm,
                           feature_mode=ref.feature_mode,
                           build_mode=ref.build_mode,
                           device=ref.device,
                           octrees_by_batch=octrees_by_batch,
                           chunk_t_offset_by_batch=offsets_by_batch,
                           total_valid_t_by_batch=total_valid_t_by_batch)

    @classmethod
    def from_videos(cls,
                    videos: Sequence[torch.Tensor],
                    *,
                    patch_size: Tuple[int, int, int],
                    depth: int,
                    full_depth: int = 1,
                    error_threshold: SparseVideoErrorThreshold,
                    error_norm: Literal['mse', 'max'] = 'max',
                    feature_mode: VideoFeatureMode = 'rgb_grad12',
                    build_mode: SparseVideoBuildMode = 'top_down',
                    device: str = 'cpu',
                    merge_eval_chunk_size: int | None = None,
                    profile: dict[str, float] | None = None) -> 'SparseVideo':
        if len(videos) == 0:
            raise ValueError('videos must be non-empty.')
        items = [
            cls.from_video(v,
                           patch_size=patch_size,
                           depth=depth,
                           full_depth=full_depth,
                           error_threshold=error_threshold,
                           error_norm=error_norm,
                           feature_mode=feature_mode,
                           build_mode=build_mode,
                           device=device,
                           merge_eval_chunk_size=merge_eval_chunk_size,
                           profile=profile) for v in videos
        ]
        merged = cls.merge(items)
        return merged

    def build_input(
        self,
        *,
        token_order: TokenOrder = 'hierarchical',
        include_fit_error: bool = False
    ) -> Tuple[torch.Tensor, SparseVideoInputMeta]:
        model_input = self.build_model_input(
            token_order=token_order, include_fit_error=include_fit_error)
        return (model_input.tokens, model_input.meta)

    def _empty_model_input(self,
                           token_order: TokenOrder) -> SparseVideoModelInput:
        dev = torch.device(self.device)
        z_patch = torch.zeros(0, 0, device=dev, dtype=torch.float32)
        z_coord = torch.zeros(0, 3, device=dev, dtype=torch.long)
        z_bound = torch.zeros(0, 6, device=dev, dtype=torch.long)
        z_dep = torch.zeros(0, 1, device=dev, dtype=torch.long)
        z_bid = torch.zeros(0, 1, device=dev, dtype=torch.long)
        batch_n_token = torch.zeros(self.batch_size,
                                    1,
                                    dtype=torch.long,
                                    device=dev)
        meta = SparseVideoInputMeta(
            coord_hwt=z_coord,
            coord_hwt_bounds=z_bound,
            depth=z_dep,
            batch_id=z_bid,
            batch_n_token=batch_n_token,
            spatial_shape=(0, 0, 0),
            chunk_id=(torch.zeros(0, 1, dtype=torch.long, device=dev)
                      if token_order == "hierarchical" else None),
            local_shuffled_key=(torch.zeros(0, 1, dtype=torch.long, device=dev)
                                if token_order == "hierarchical" else None),
            token_order=token_order,
        )
        return SparseVideoModelInput(tokens=z_patch, meta=meta)

    def build_model_input(
            self,
            *,
            token_order: TokenOrder = 'hierarchical',
            include_fit_error: bool = False) -> SparseVideoModelInput:
        """Return tokenized sparse representation for downstream model input.

            Returns:
                tokens: (N, C_flat), or (N, C_flat + 1) when include_fit_error=True
                meta: SparseVideoInputMeta with integer ``coord_hwt`` (global T,H,W grid),
                optional ``coord_hwt_bounds`` half-open boxes, ``spatial_shape``,
                ``depth``, ``batch_id``, ``batch_n_token``.
            """
        token_order = _validate_token_order(token_order)
        if token_order not in {'hierarchical', 'morton'}:
            raise ValueError(
                'Public OctVideo inputs require hierarchical or morton token order.'
            )
        patch_chunks: List[torch.Tensor] = []
        coord_chunks: List[torch.LongTensor] = []
        bound_chunks: List[torch.LongTensor] = []
        depth_chunks: List[torch.LongTensor] = []
        batch_chunks: List[torch.LongTensor] = []
        chunk_chunks: List[torch.LongTensor] = []
        key_chunks: List[torch.LongTensor] = []
        depth_i = int(self.depth)
        pt = int(self.patch_size[0])
        t_cells = 1 << depth_i
        t_chunk_max = t_cells * pt
        for b, (octrees, offsets) in enumerate(
                zip(self.octrees_by_batch, self.chunk_t_offset_by_batch)):
            for chunk_id, (octree,
                           t_offset) in enumerate(zip(octrees, offsets)):
                patch, coord, dep = octree.gather_leaf_patch_features()
                if patch.numel() == 0:
                    continue
                if include_fit_error:
                    patch = torch.cat([
                        patch,
                        octree.gather_leaf_patch_errors().to(
                            device=patch.device, dtype=patch.dtype)
                    ],
                                      dim=1)
                leaf_index, _, _ = octree.gather_leaf_metadata()
                coord_g = coord.clone()
                ix = coord_g[:, 0]
                global_t = torch.div(ix * t_chunk_max,
                                     t_cells,
                                     rounding_mode='floor') + int(t_offset)
                coord_g[:, 0] = global_t
                span = (1 << depth_i - dep[:, 0]).to(dtype=torch.long,
                                                     device=coord.device)
                coord_end = coord + span.unsqueeze(1)
                global_t1 = torch.div(coord_end[:, 0] * t_chunk_max,
                                      t_cells,
                                      rounding_mode='floor') + int(t_offset)
                t_valid = int(octree.t_valid
                              ) if octree.t_valid is not None else t_chunk_max
                global_t1 = global_t1.clamp(max=int(t_offset) + t_valid)
                bound = torch.cat([
                    coord_g,
                    torch.stack([global_t1, coord_end[:, 1], coord_end[:, 2]],
                                dim=1)
                ],
                                  dim=1)
                patch_chunks.append(patch)
                coord_chunks.append(coord_g)
                bound_chunks.append(bound)
                depth_chunks.append(dep.to(dtype=torch.long))
                batch_chunks.append(
                    torch.full((patch.shape[0], 1),
                               b,
                               dtype=torch.long,
                               device=patch.device))
                if token_order == 'hierarchical':
                    chunk_chunks.append(
                        torch.full((patch.shape[0], 1),
                                   chunk_id,
                                   dtype=torch.long,
                                   device=patch.device))
                    key_parts: List[torch.LongTensor] = []
                    for d in range(self.depth + 1):
                        sel = leaf_index[:, 0] == d
                        if not bool(sel.any()):
                            continue
                        rows = leaf_index[sel, 1]
                        key_d = (octree.keys[d][rows]
                                 & _LOCAL_KEY_MASK).to(dtype=torch.long)
                        key_parts.append(key_d.view(-1, 1))
                    if not key_parts:
                        raise RuntimeError(
                            'Internal error: missing leaf keys for hierarchical ordering.'
                        )
                    key_chunks.append(torch.cat(key_parts, dim=0))
        if not patch_chunks:
            dev = torch.device(self.device)
            z_patch = torch.zeros(0, 0, device=dev, dtype=torch.float32)
            z_coord = torch.zeros(0, 3, device=dev, dtype=torch.long)
            z_bound = torch.zeros(0, 6, device=dev, dtype=torch.long)
            z_dep = torch.zeros(0, 1, device=dev, dtype=torch.long)
            z_bid = torch.zeros(0, 1, device=dev, dtype=torch.long)
            batch_n_token = torch.zeros(self.batch_size,
                                        1,
                                        dtype=torch.long,
                                        device=dev)
            meta = SparseVideoInputMeta(
                coord_hwt=z_coord,
                coord_hwt_bounds=z_bound,
                depth=z_dep,
                batch_id=z_bid,
                batch_n_token=batch_n_token,
                spatial_shape=(0, 0, 0),
                chunk_id=torch.zeros(0, 1, dtype=torch.long, device=dev)
                if token_order == 'hierarchical' else None,
                local_shuffled_key=torch.zeros(
                    0, 1, dtype=torch.long, device=dev)
                if token_order == 'hierarchical' else None,
                token_order=token_order)
            return SparseVideoModelInput(tokens=z_patch, meta=meta)
        patches = torch.cat(patch_chunks, dim=0)
        coord_hwt = torch.cat(coord_chunks, dim=0)
        coord_hwt_bounds = torch.cat(bound_chunks, dim=0)
        depth = torch.cat(depth_chunks, dim=0)
        batch_id = torch.cat(batch_chunks, dim=0)
        batch_n_token = _compute_batch_n_token(batch_id, self.batch_size)
        spatial_shape = _compute_spatial_shape(coord_hwt)
        meta = SparseVideoInputMeta(
            coord_hwt=coord_hwt,
            coord_hwt_bounds=coord_hwt_bounds,
            depth=depth,
            batch_id=batch_id,
            batch_n_token=batch_n_token,
            spatial_shape=spatial_shape,
            chunk_id=torch.cat(chunk_chunks, dim=0)
            if token_order == 'hierarchical' else None,
            local_shuffled_key=torch.cat(key_chunks, dim=0)
            if token_order == 'hierarchical' else None,
            token_order=token_order)
        if token_order == 'hierarchical':
            perm = _hierarchical_sort_permutation(meta)
            patches, meta = _reorder_sparse_video_input(
                patches, meta, perm, token_order='hierarchical')
        elif token_order == 'morton':
            perm = morton_center_sort_permutation(meta,
                                                  patch_t=pt,
                                                  depth=depth_i)
            patches, meta = _reorder_sparse_video_input(patches,
                                                        meta,
                                                        perm,
                                                        token_order='morton')
        return SparseVideoModelInput(tokens=patches, meta=meta)
