from __future__ import annotations

from typing import Literal, Optional

import torch
import torch.nn as nn

from octvideo.representations.sparse_video import (
    SparseVideoInputMeta,
    SparseVideoModelInput,
    _compute_batch_n_token,
    _hierarchical_sort_permutation,
    _reorder_sparse_video_input,
)

NormType = Literal["batch_norm", "layer_norm", "none"]
ActType = Literal["relu", "silu", "gelu", "none"]


def _build_activation(act_type: str) -> nn.Module:
    if act_type == "relu":
        return nn.ReLU(inplace=True)
    if act_type == "silu":
        return nn.SiLU(inplace=True)
    if act_type == "gelu":
        return nn.GELU()
    if act_type == "none":
        return nn.Identity()
    raise ValueError(f"Unsupported act_type {act_type!r}.")


def _build_norm(num_features: int, norm_type: str) -> nn.Module:
    if norm_type == "batch_norm":
        return nn.BatchNorm1d(num_features)
    if norm_type == "layer_norm":
        return nn.LayerNorm(num_features)
    if norm_type == "none":
        return nn.Identity()
    raise ValueError(f"Unsupported norm_type {norm_type!r}.")


def _zero_parameter_dependency(module: nn.Module, ref: torch.Tensor) -> torch.Tensor:
    zero = ref.new_zeros(())
    for param in module.parameters():
        zero = zero + param.sum() * 0.0
    return zero


class _OutputProjection(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, norm_type: str, act_type: str) -> None:
        super().__init__()
        self.linear = nn.Linear(in_channels, out_channels, bias=(norm_type == "none"))
        self.norm = _build_norm(out_channels, norm_type)
        self.act = _build_activation(act_type)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear(x)
        if x.shape[0] == 0:
            return x + _zero_parameter_dependency(self.norm, x)
        x = self.norm(x)
        x = self.act(x)
        return x


class SparseVideoGraphDownsample(nn.Module):
    """OGNN-style downsample over the current deepest sparse-video level."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        norm_type: NormType = "batch_norm",
        act_type: ActType = "relu",
        target_depth: Optional[int] = None,
    ) -> None:
        super().__init__()
        if in_channels <= 0 or out_channels <= 0:
            raise ValueError("in_channels and out_channels must be positive.")
        if target_depth is not None and int(target_depth) <= 0:
            raise ValueError("target_depth must be positive when provided.")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.norm_type = norm_type
        self.act_type = act_type
        self.target_depth = None if target_depth is None else int(target_depth)
        self.proj: nn.Module
        if self.in_channels == self.out_channels:
            self.proj = nn.Identity()
        else:
            self.proj = _OutputProjection(
                self.in_channels,
                self.out_channels,
                norm_type,
                act_type,
            )

    def extra_repr(self) -> str:
        target = "" if self.target_depth is None else f", target_depth={self.target_depth}"
        return (
            f"in_channels={self.in_channels}, out_channels={self.out_channels}, "
            f"norm_type={self.norm_type!r}, act_type={self.act_type!r}{target}"
        )

    def _ensure_hierarchical(
        self,
        tokens: torch.Tensor,
        meta: SparseVideoInputMeta,
    ) -> tuple[torch.Tensor, SparseVideoInputMeta]:
        if meta.chunk_id is None or meta.local_shuffled_key is None:
            raise ValueError(
                "SparseVideoGraphDownsample requires hierarchical sparse-video metadata "
                "(chunk_id and local_shuffled_key). Build inputs with token_order='hierarchical'."
            )
        perm = _hierarchical_sort_permutation(meta)
        if meta.token_order != "hierarchical" or not torch.equal(
            perm, torch.arange(tokens.shape[0], dtype=torch.long, device=perm.device)
        ):
            tokens, meta = _reorder_sparse_video_input(
                tokens,
                meta,
                perm,
                token_order="hierarchical",
            )
        return tokens, meta

    def _aggregate_parent_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        return tokens.view(-1, 8, self.in_channels).mean(dim=1)

    def _empty_parent_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        return tokens.new_zeros((0, self.in_channels))

    def _project_output_tokens(
        self,
        shallow_tokens: torch.Tensor,
        parent_tokens: torch.Tensor,
    ) -> torch.Tensor:
        out_tokens = torch.cat([shallow_tokens, parent_tokens], dim=0)
        if self.in_channels != self.out_channels:
            out_tokens = self.proj(out_tokens)
        return out_tokens

    def _downsample_tokens(
        self,
        tokens: torch.Tensor,
        meta: SparseVideoInputMeta,
    ) -> tuple[torch.Tensor, SparseVideoInputMeta]:
        if tokens.ndim != 2:
            raise ValueError(f"tokens must be 2D, got shape={tuple(tokens.shape)}.")
        if tokens.shape[0] == 0 and tokens.shape[1] == 0:
            tokens = tokens.new_zeros((0, self.in_channels))
        elif tokens.shape[1] != self.in_channels:
            raise ValueError(
                f"tokens feature dim must equal in_channels={self.in_channels}, got {tokens.shape[1]}."
            )

        param = next(self.parameters(), None)
        if param is not None:
            tokens = tokens.to(device=param.device, dtype=param.dtype)
            meta = meta.to(device=param.device)

        if int(meta.batch_n_token.sum().item()) != tokens.shape[0]:
            raise ValueError(
                "sum(meta.batch_n_token) must match number of input tokens "
                f"({int(meta.batch_n_token.sum().item())} != {tokens.shape[0]})."
            )

        if tokens.shape[0] == 0:
            out_tokens = self._project_output_tokens(tokens, self._empty_parent_tokens(tokens))
            return out_tokens, meta

        tokens, meta = self._ensure_hierarchical(tokens, meta)
        merge_depth = (
            int(meta.depth[:, 0].max().item())
            if self.target_depth is None
            else int(self.target_depth)
        )
        if merge_depth <= 0:
            raise ValueError("SparseVideoGraphDownsample requires a deepest level with depth >= 1.")

        deepest_mask = meta.depth[:, 0] == merge_depth
        deepest_tokens = tokens[deepest_mask]
        if deepest_tokens.shape[0] == 0:
            out_tokens = self._project_output_tokens(tokens, self._empty_parent_tokens(tokens))
            return out_tokens, meta

        deep_coord = meta.coord_hwt[deepest_mask]
        deep_bounds = (
            None if meta.coord_hwt_bounds is None else meta.coord_hwt_bounds[deepest_mask]
        )
        deep_batch = meta.batch_id[deepest_mask]
        deep_chunk = meta.chunk_id[deepest_mask]
        deep_key = meta.local_shuffled_key[deepest_mask]

        shallow_tokens = tokens[~deepest_mask]
        shallow_coord = meta.coord_hwt[~deepest_mask]
        shallow_bounds = (
            None if meta.coord_hwt_bounds is None else meta.coord_hwt_bounds[~deepest_mask]
        )
        shallow_depth = meta.depth[~deepest_mask]
        shallow_batch = meta.batch_id[~deepest_mask]
        shallow_chunk = meta.chunk_id[~deepest_mask]
        shallow_key = meta.local_shuffled_key[~deepest_mask]

        parent_tokens_chunks = []
        parent_coord_chunks = []
        parent_bounds_chunks = []
        parent_depth_chunks = []
        parent_batch_chunks = []
        parent_chunk_chunks = []
        parent_key_chunks = []

        deep_batch_flat = deep_batch[:, 0]
        deep_chunk_flat = deep_chunk[:, 0]
        deep_key_flat = deep_key[:, 0]
        parent_key_flat = deep_key_flat >> 3
        child_id_flat = deep_key_flat & 7

        group_perm = torch.arange(deepest_tokens.shape[0], dtype=torch.long, device=tokens.device)
        for key in (child_id_flat, parent_key_flat, deep_chunk_flat, deep_batch_flat):
            group_perm = group_perm[torch.argsort(key[group_perm], stable=True)]

        deepest_tokens = deepest_tokens[group_perm]
        deep_coord = deep_coord[group_perm]
        deep_bounds = None if deep_bounds is None else deep_bounds[group_perm]
        deep_batch_flat = deep_batch_flat[group_perm]
        deep_chunk_flat = deep_chunk_flat[group_perm]
        parent_key_flat = parent_key_flat[group_perm]
        child_id_flat = child_id_flat[group_perm]

        n_deep = int(deepest_tokens.shape[0])
        new_group = torch.ones(n_deep, dtype=torch.bool, device=tokens.device)
        if n_deep > 1:
            new_group[1:] = (
                (deep_batch_flat[1:] != deep_batch_flat[:-1])
                | (deep_chunk_flat[1:] != deep_chunk_flat[:-1])
                | (parent_key_flat[1:] != parent_key_flat[:-1])
            )
        group_starts = new_group.nonzero(as_tuple=True)[0]
        group_ends = torch.cat(
            [
                group_starts[1:],
                torch.tensor([n_deep], dtype=torch.long, device=tokens.device),
            ],
            dim=0,
        )
        group_counts = group_ends - group_starts
        bad_count = group_counts != 8
        if bool(bad_count.any()):
            bad = bad_count.nonzero(as_tuple=True)[0][0]
            start = group_starts[bad]
            end = group_ends[bad]
            raise ValueError(
                "Sparse-video tokens at the target downsample depth must form complete "
                f"sibling groups of 8. target_depth={merge_depth}, "
                f"first bad group has batch={int(deep_batch_flat[start].item())}, "
                f"chunk={int(deep_chunk_flat[start].item())}, "
                f"parent_key={int(parent_key_flat[start].item())}, "
                f"count={int(group_counts[bad].item())}, "
                f"child_ids={child_id_flat[start:end].tolist()}."
            )

        n_parent = int(group_starts.numel())
        child_offsets = torch.arange(8, dtype=torch.long, device=tokens.device).view(1, 8)
        idx8 = group_starts.view(-1, 1) + child_offsets
        flat_idx = idx8.reshape(-1)
        child8 = child_id_flat[flat_idx].view(n_parent, 8)
        expected_child = torch.arange(8, device=tokens.device, dtype=torch.long).view(1, 8)
        ordered_child = (child8 == expected_child).all(dim=1)
        if not bool(ordered_child.all()):
            bad = (~ordered_child).nonzero(as_tuple=True)[0][0]
            start = group_starts[bad]
            raise ValueError(
                "Sparse-video sibling groups at the target downsample depth must contain "
                f"child ids 0..7 exactly once. target_depth={merge_depth}, "
                f"first bad group has batch={int(deep_batch_flat[start].item())}, "
                f"chunk={int(deep_chunk_flat[start].item())}, "
                f"parent_key={int(parent_key_flat[start].item())}, "
                f"child_ids={child8[bad].tolist()}."
            )

        deepest_tokens = deepest_tokens[flat_idx]
        deep_coord8 = deep_coord[flat_idx].view(n_parent, 8, 3)

        parent_tokens_chunks.append(self._aggregate_parent_tokens(deepest_tokens))
        parent_coord_chunks.append(deep_coord8.amin(dim=1))
        if deep_bounds is not None:
            bounds8 = deep_bounds[flat_idx].view(n_parent, 8, 6)
            parent_bounds_chunks.append(
                torch.cat(
                    [
                        bounds8[:, :, :3].amin(dim=1),
                        bounds8[:, :, 3:].amax(dim=1),
                    ],
                    dim=1,
                )
            )
        parent_key_chunks.append(parent_key_flat[group_starts].view(-1, 1))
        parent_depth_chunks.append(
            torch.full((n_parent, 1), merge_depth - 1, dtype=torch.long, device=tokens.device)
        )
        parent_batch_chunks.append(deep_batch_flat[group_starts].view(-1, 1))
        parent_chunk_chunks.append(deep_chunk_flat[group_starts].view(-1, 1))

        parent_tokens = torch.cat(parent_tokens_chunks, dim=0)
        parent_coord = torch.cat(parent_coord_chunks, dim=0)
        parent_bounds = torch.cat(parent_bounds_chunks, dim=0) if parent_bounds_chunks else None
        parent_depth = torch.cat(parent_depth_chunks, dim=0)
        parent_batch = torch.cat(parent_batch_chunks, dim=0)
        parent_chunk = torch.cat(parent_chunk_chunks, dim=0)
        parent_key = torch.cat(parent_key_chunks, dim=0)

        out_tokens = self._project_output_tokens(shallow_tokens, parent_tokens)
        out_coord = torch.cat([shallow_coord, parent_coord], dim=0)
        out_bounds = None
        if shallow_bounds is not None and parent_bounds is not None:
            out_bounds = torch.cat([shallow_bounds, parent_bounds], dim=0)
        out_depth = torch.cat([shallow_depth, parent_depth], dim=0)
        out_batch = torch.cat([shallow_batch, parent_batch], dim=0)
        out_chunk = torch.cat([shallow_chunk, parent_chunk], dim=0)
        out_key = torch.cat([shallow_key, parent_key], dim=0)

        out_batch_n_token = _compute_batch_n_token(out_batch, meta.batch_n_token.shape[0])
        out_meta = SparseVideoInputMeta(
            coord_hwt=out_coord,
            coord_hwt_bounds=out_bounds,
            depth=out_depth,
            batch_id=out_batch,
            batch_n_token=out_batch_n_token,
            spatial_shape=meta.spatial_shape,
            chunk_id=out_chunk,
            local_shuffled_key=out_key,
            token_order="hierarchical",
        )
        perm = _hierarchical_sort_permutation(out_meta)
        return _reorder_sparse_video_input(
            out_tokens,
            out_meta,
            perm,
            token_order="hierarchical",
        )

    def forward(
        self,
        image: torch.Tensor | SparseVideoModelInput,
        meta: SparseVideoInputMeta | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, SparseVideoInputMeta] | SparseVideoModelInput:
        if meta is not None:
            if not isinstance(image, torch.Tensor):
                raise TypeError("forward(tokens, meta) expects `tokens` to be a torch.Tensor.")
            return self._downsample_tokens(image, meta)

        if isinstance(image, SparseVideoModelInput):
            tokens, meta_out = self._downsample_tokens(image.tokens, image.meta)
            return SparseVideoModelInput(tokens=tokens, meta=meta_out)

        raise TypeError(
            "forward() expects either (tokens, meta) or a SparseVideoModelInput."
        )


class SparseVideoLearnedDownsample(SparseVideoGraphDownsample):
    """Learned 8-child sparse-video downsample.

    Deepest sibling groups are concatenated in octree child order 0..7, then folded
    from ``8 * in_channels`` to ``out_channels``. Shallower tokens that are carried
    through the downsample are projected from ``in_channels`` to ``out_channels``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        norm_type: NormType = "layer_norm",
        act_type: ActType = "gelu",
        target_depth: Optional[int] = None,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            norm_type=norm_type,
            act_type=act_type,
            target_depth=target_depth,
        )
        self.proj = nn.Identity()
        self.parent_fold = _OutputProjection(
            8 * self.in_channels,
            self.out_channels,
            norm_type,
            act_type,
        )
        if self.in_channels == self.out_channels:
            self.shallow_proj = nn.Identity()
        else:
            self.shallow_proj = _OutputProjection(
                self.in_channels,
                self.out_channels,
                norm_type,
                act_type,
            )

    def _aggregate_parent_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.parent_fold(tokens.reshape(-1, 8 * self.in_channels))

    def _empty_parent_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        empty = tokens.new_zeros((0, 8 * self.in_channels))
        return self.parent_fold(empty)

    def _project_output_tokens(
        self,
        shallow_tokens: torch.Tensor,
        parent_tokens: torch.Tensor,
    ) -> torch.Tensor:
        shallow_tokens = self.shallow_proj(shallow_tokens)
        out_tokens = torch.cat([shallow_tokens, parent_tokens], dim=0)
        if parent_tokens.shape[0] == 0:
            out_tokens = out_tokens + _zero_parameter_dependency(self.parent_fold, out_tokens)
        if shallow_tokens.shape[0] == 0:
            out_tokens = out_tokens + _zero_parameter_dependency(self.shallow_proj, out_tokens)
        return out_tokens
