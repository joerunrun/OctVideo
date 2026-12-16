from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn

from octvideo.representations.sparse_video import (
    SparseVideoInputMeta,
    SparseVideoModelInput,
    SparseVideoParentGridMap,
)


def _grid_shape(output_thw: Sequence[int], patch_thw: Sequence[int]) -> tuple[int, int, int]:
    if len(output_thw) != 3 or len(patch_thw) != 3:
        raise ValueError("output_thw and patch_thw must both have length three.")
    values = []
    for output, patch in zip(output_thw, patch_thw):
        output, patch = int(output), int(patch)
        if output <= 0 or patch <= 0 or output % patch:
            raise ValueError(
                f"output_thw={tuple(output_thw)} must be divisible by patch_thw={tuple(patch_thw)}."
            )
        values.append(output // patch)
    return tuple(values)


class DirectOctreeLatentResampler(nn.Module):
    """Resample packed Octree leaves directly onto the regular latent grid."""

    def __init__(
        self,
        *,
        in_dim: int,
        out_dim: int,
        latent_shape: Sequence[int],
        latent_compression_thw: Sequence[int],
        sparse_patch_size: Sequence[int],
        sparse_depth: int,
        relative_hidden_dim: int = 64,
        validate_mapping: bool = False,
        resample_mode: str = "relative",
        copy_pool_fallback_mode: str = "direct",
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.latent_shape = tuple(int(value) for value in latent_shape)
        self.latent_compression_thw = tuple(int(value) for value in latent_compression_thw)
        self.sparse_patch_size = tuple(int(value) for value in sparse_patch_size)
        self.sparse_depth = int(sparse_depth)
        self.target_depth = self.sparse_depth - 1
        self.validate_mapping = bool(validate_mapping)
        self.resample_mode = str(resample_mode).lower()
        self.copy_pool_fallback_mode = str(copy_pool_fallback_mode).lower()
        if self.resample_mode not in {"relative", "copy_pool"}:
            raise ValueError(
                "resample_mode must be 'relative' or 'copy_pool', "
                f"got {resample_mode!r}."
            )
        if self.copy_pool_fallback_mode not in {"direct", "owner_map"}:
            raise ValueError(
                "copy_pool_fallback_mode must be 'direct' or 'owner_map', "
                f"got {copy_pool_fallback_mode!r}."
            )
        if self.target_depth < 0:
            raise ValueError(f"sparse_depth must be positive, got {self.sparse_depth}.")
        if any(
            compression != 2 * patch
            for compression, patch in zip(self.latent_compression_thw, self.sparse_patch_size)
        ):
            raise ValueError(
                "direct resampling requires latent_compression_thw == 2 * sparse_patch_size; "
                f"got compression={self.latent_compression_thw}, patch={self.sparse_patch_size}."
            )

        self.source_proj = nn.Linear(self.in_dim, self.out_dim)
        if self.resample_mode == "relative":
            self.relative_position_mlp = nn.Sequential(
                nn.Linear(6, int(relative_hidden_dim)),
                nn.GELU(approximate="tanh"),
                nn.Linear(int(relative_hidden_dim), self.out_dim),
            )
            nn.init.zeros_(self.relative_position_mlp[-1].weight)
            nn.init.zeros_(self.relative_position_mlp[-1].bias)
            self.child_fusion = nn.Linear(8 * self.out_dim, self.out_dim)
            self._init_child_fusion_as_mean()
        else:
            self.relative_position_mlp = None
            self.child_fusion = None
        for current_depth in range(self.target_depth + 1):
            span = 1 << (self.target_depth - current_depth)
            offsets = torch.stack(
                torch.meshgrid(
                    torch.arange(span), torch.arange(span), torch.arange(span), indexing="ij"
                ),
                dim=-1,
            ).reshape(-1, 3)
            self.register_buffer(
                f"_resample_offsets_{current_depth}", offsets, persistent=False
            )

    def _init_child_fusion_as_mean(self) -> None:
        with torch.no_grad():
            self.child_fusion.weight.zero_()
            self.child_fusion.bias.zero_()
            eye = torch.eye(self.out_dim, dtype=self.child_fusion.weight.dtype)
            for child in range(8):
                start = child * self.out_dim
                self.child_fusion.weight[:, start : start + self.out_dim].copy_(eye / 8.0)

    def _metadata_units(self, device: torch.device) -> torch.Tensor:
        # T bounds use frames; H/W bounds use finest Octree cells.
        return torch.tensor(
            [
                self.latent_compression_thw[0],
                self.latent_compression_thw[1] // self.sparse_patch_size[1],
                self.latent_compression_thw[2] // self.sparse_patch_size[2],
            ],
            dtype=torch.long,
            device=device,
        )

    @staticmethod
    def _flat_cell_index(
        batch: torch.Tensor,
        coords: torch.Tensor,
        latent_shape: tuple[int, int, int],
    ) -> torch.Tensor:
        grid_t, grid_h, grid_w = latent_shape
        return ((batch * grid_t + coords[:, 0]) * grid_h + coords[:, 1]) * grid_w + coords[:, 2]

    def _validate_common(
        self,
        meta: SparseVideoInputMeta,
        bounds: torch.Tensor,
        batch_id: torch.Tensor,
        depth: torch.Tensor,
    ) -> None:
        if not self.validate_mapping:
            return
        batch_size = int(meta.batch_n_token.shape[0])
        if bool(((batch_id < 0) | (batch_id >= batch_size)).any()):
            raise ValueError("direct latent resampling received an out-of-range batch id.")
        if bool(((depth < 0) | (depth > self.sparse_depth)).any()):
            raise ValueError(
                f"direct latent resampling expects depths in [0, {self.sparse_depth}]."
            )
        if bool((bounds[:, 3:] <= bounds[:, :3]).any()):
            raise ValueError("direct latent resampling received empty token bounds.")
        units = self._metadata_units(bounds.device)
        starts = torch.div(bounds[:, :3], units, rounding_mode="floor")
        ends = torch.div(bounds[:, 3:] + units - 1, units, rounding_mode="floor")
        limit = torch.tensor(self.latent_shape, dtype=torch.long, device=bounds.device)
        if bool((starts < 0).any()) or bool((ends > limit).any()):
            raise ValueError("direct latent resampling received bounds outside the latent grid.")

    def _can_use_parent_grid_map(
        self,
        routing: SparseVideoParentGridMap | None,
        *,
        batch_size: int,
        device: torch.device,
    ) -> bool:
        return bool(
            self.resample_mode == "copy_pool"
            and routing is not None
            and routing.target_depth == self.target_depth
            and routing.grid_shape == self.latent_shape
            and routing.batch_size == batch_size
            and routing.owner_index.device == device
            and routing.split_flat_index.device == device
            and routing.child_index.device == device
        )

    def _forward_parent_grid_map(
        self,
        projected: torch.Tensor,
        routing: SparseVideoParentGridMap,
    ) -> torch.Tensor:
        batch_size = int(routing.batch_size)
        total_cells = batch_size * int(math.prod(self.latent_shape))
        if routing.owner_index.shape != (total_cells,):
            raise ValueError(
                "parent-grid owner_index has the wrong shape: "
                f"expected {(total_cells,)}, got {tuple(routing.owner_index.shape)}."
            )
        if routing.child_index.ndim != 2 or int(routing.child_index.shape[1]) != 8:
            raise ValueError("parent-grid child_index must have shape (num_split_cells, 8).")
        if int(routing.split_flat_index.numel()) != int(routing.child_index.shape[0]):
            raise ValueError("parent-grid split and child tables must have equal row counts.")

        if self.validate_mapping:
            token_count = int(projected.shape[0])
            owner_valid = routing.owner_index >= 0
            if bool((routing.owner_index[owner_valid] >= token_count).any()):
                raise ValueError("parent-grid owner_index references a missing token.")
            if bool(
                ((routing.split_flat_index < 0) | (routing.split_flat_index >= total_cells)).any()
            ):
                raise ValueError("parent-grid split_flat_index is out of range.")
            if bool(
                ((routing.child_index < 0) | (routing.child_index >= token_count)).any()
            ):
                raise ValueError("parent-grid child_index references a missing token.")
            if bool(owner_valid[routing.split_flat_index].any()):
                raise ValueError("parent-grid split cells also contain coarse owners.")
            covered = owner_valid.clone()
            covered[routing.split_flat_index] = True
            if not bool(covered.all()):
                raise ValueError("parent-grid routing does not cover the latent grid.")

        safe_owner = routing.owner_index.clamp_min(0)
        latent_flat = projected.index_select(0, safe_owner)
        if routing.child_index.numel() > 0:
            children = projected.index_select(
                0, routing.child_index.reshape(-1)
            ).view(-1, 8, self.out_dim)
            latent_flat = latent_flat.index_copy(
                0,
                routing.split_flat_index,
                children.mean(dim=1),
            )
        return latent_flat.view(batch_size, *self.latent_shape, self.out_dim)

    def _forward_copy_pool_direct(
        self,
        projected: torch.Tensor,
        meta: SparseVideoInputMeta,
        bounds: torch.Tensor,
        batch_id: torch.Tensor,
        depth: torch.Tensor,
        starts: torch.Tensor,
        ends: torch.Tensor,
    ) -> torch.Tensor:
        """Write copy-pool features directly, without an intermediate owner map."""
        batch_size = int(meta.batch_n_token.shape[0])
        total_cells = batch_size * int(math.prod(self.latent_shape))
        latent_flat = projected.new_zeros((total_cells, self.out_dim))
        occupancy = (
            torch.zeros(total_cells, dtype=torch.int16, device=projected.device)
            if self.validate_mapping
            else None
        )

        for current_depth in range(self.target_depth + 1):
            rows = (depth == current_depth).nonzero(as_tuple=True)[0]
            offsets = getattr(self, f"_resample_offsets_{current_depth}").to(
                device=projected.device
            )
            coords = starts[rows, None, :] + offsets[None, :, :]
            valid = (coords < ends[rows, None, :]).all(dim=-1)
            expanded_rows = rows[:, None].expand(-1, offsets.shape[0])[valid]
            coords = coords[valid]
            flat_index = self._flat_cell_index(
                batch_id[expanded_rows], coords, self.latent_shape
            )
            latent_flat.index_copy_(
                0,
                flat_index,
                projected.index_select(0, expanded_rows),
            )
            if occupancy is not None:
                occupancy.index_add_(
                    0,
                    flat_index,
                    torch.ones_like(flat_index, dtype=occupancy.dtype),
                )

        child_table = torch.full(
            (total_cells, 8), -1, dtype=torch.long, device=projected.device
        )
        child_occupancy = (
            torch.zeros((total_cells, 8), dtype=torch.int16, device=projected.device)
            if self.validate_mapping
            else None
        )
        units = self._metadata_units(projected.device)
        child_rows = (depth == self.sparse_depth).nonzero(as_tuple=True)[0]
        child_units = torch.div(units, 2, rounding_mode="floor")
        child_start = bounds[child_rows, :3]
        parent_coords = torch.div(child_start, units, rounding_mode="floor")
        child_bits = torch.div(
            child_start - parent_coords * units,
            child_units,
            rounding_mode="floor",
        )
        child_slot = (
            (child_bits[:, 0] * 2 + child_bits[:, 1]) * 2 + child_bits[:, 2]
        )
        parent_flat = self._flat_cell_index(
            batch_id[child_rows], parent_coords, self.latent_shape
        )
        child_table[parent_flat, child_slot] = child_rows
        if child_occupancy is not None:
            flat_slot = parent_flat * 8 + child_slot
            child_occupancy.view(-1).index_add_(
                0,
                flat_slot,
                torch.ones_like(flat_slot, dtype=child_occupancy.dtype),
            )

        split_mask = (child_table >= 0).all(dim=1)
        if self.validate_mapping:
            assert occupancy is not None and child_occupancy is not None
            if bool((occupancy > 1).any()):
                raise ValueError("coarse Octree leaves overlap on the latent grid.")
            if bool((child_occupancy > 1).any()):
                raise ValueError("a depth-6 sibling slot is duplicated.")
            child_counts = (child_occupancy > 0).sum(dim=1)
            if bool(((child_counts > 0) & (child_counts != 8)).any()):
                raise ValueError("depth-6 leaves must form complete eight-sibling groups.")
            if bool(((occupancy > 0) & split_mask).any()):
                raise ValueError("coarse and depth-6 leaves overlap on the latent grid.")
            if bool(((occupancy == 0) & ~split_mask).any()):
                raise ValueError("Octree leaves do not fully cover the latent grid.")

        children = projected[child_table[split_mask]].reshape(-1, 8, self.out_dim)
        latent_flat[split_mask] = children.mean(dim=1)
        return latent_flat.view(batch_size, *self.latent_shape, self.out_dim)

    def forward(self, features: torch.Tensor, meta: SparseVideoInputMeta) -> torch.Tensor:
        if features.ndim != 2 or int(features.shape[1]) != self.in_dim:
            raise ValueError(f"expected features (N,{self.in_dim}), got {tuple(features.shape)}.")
        if meta.coord_hwt_bounds is None:
            raise ValueError("direct latent resampling requires coord_hwt_bounds.")
        if int(features.shape[0]) != int(meta.depth.shape[0]):
            raise ValueError("features and sparse metadata must have equal token counts.")
        if features.shape[0] == 0:
            raise ValueError("direct latent resampling cannot consume an empty token set.")

        device = features.device
        projected = self.source_proj(features)
        batch_size = int(meta.batch_n_token.shape[0])
        if self._can_use_parent_grid_map(
            meta.parent_grid_map,
            batch_size=batch_size,
            device=device,
        ):
            assert meta.parent_grid_map is not None
            return self._forward_parent_grid_map(projected, meta.parent_grid_map)

        bounds = meta.coord_hwt_bounds.to(device=device, dtype=torch.long)
        batch_id = meta.batch_id[:, 0].to(device=device, dtype=torch.long)
        depth = meta.depth[:, 0].to(device=device, dtype=torch.long)
        self._validate_common(meta, bounds, batch_id, depth)

        cells_per_video = int(math.prod(self.latent_shape))
        total_cells = batch_size * cells_per_video
        units = self._metadata_units(device)
        starts = torch.div(bounds[:, :3], units, rounding_mode="floor")
        ends = torch.div(bounds[:, 3:] + units - 1, units, rounding_mode="floor")

        if (
            self.resample_mode == "copy_pool"
            and self.copy_pool_fallback_mode == "direct"
        ):
            return self._forward_copy_pool_direct(
                projected,
                meta,
                bounds,
                batch_id,
                depth,
                starts,
                ends,
            )

        owner_index = torch.full((total_cells,), -1, dtype=torch.long, device=device)
        relative_input = (
            projected.new_zeros((total_cells, 6))
            if self.resample_mode == "relative"
            else None
        )
        if relative_input is not None:
            starts_float = bounds[:, :3].to(dtype=torch.float32) / units
            ends_float = bounds[:, 3:].to(dtype=torch.float32) / units
        occupancy = (
            torch.zeros(total_cells, dtype=torch.int16, device=device)
            if self.validate_mapping
            else None
        )

        # Octree depth is finite and fixed. Expanding by depth avoids dynamic
        # span grouping and limits work to the target latent cells.
        for current_depth in range(self.target_depth + 1):
            rows = (depth == current_depth).nonzero(as_tuple=True)[0]
            offsets = getattr(self, f"_resample_offsets_{current_depth}").to(device=device)
            coords = starts[rows, None, :] + offsets[None, :, :]
            valid = (coords < ends[rows, None, :]).all(dim=-1)
            expanded_rows = rows[:, None].expand(-1, offsets.shape[0])[valid]
            coords = coords[valid]
            flat_index = self._flat_cell_index(
                batch_id[expanded_rows], coords, self.latent_shape
            )

            owner_index.index_copy_(0, flat_index, expanded_rows)
            if relative_input is not None:
                extent = ends_float[expanded_rows] - starts_float[expanded_rows]
                relative = 2.0 * (
                    (coords.to(dtype=torch.float32) + 0.5 - starts_float[expanded_rows]) / extent
                ) - 1.0
                relative_and_extent = torch.cat([relative, torch.log2(extent)], dim=1)
                relative_input.index_copy_(
                    0, flat_index, relative_and_extent.to(dtype=projected.dtype)
                )
            if occupancy is not None:
                occupancy.index_add_(
                    0,
                    flat_index,
                    torch.ones_like(flat_index, dtype=occupancy.dtype),
                )

        child_table = torch.full((total_cells, 8), -1, dtype=torch.long, device=device)
        child_occupancy = (
            torch.zeros((total_cells, 8), dtype=torch.int16, device=device)
            if self.validate_mapping
            else None
        )
        child_rows = (depth == self.sparse_depth).nonzero(as_tuple=True)[0]
        child_units = torch.div(units, 2, rounding_mode="floor")
        child_start = bounds[child_rows, :3]
        parent_coords = torch.div(child_start, units, rounding_mode="floor")
        child_bits = torch.div(
            child_start - parent_coords * units,
            child_units,
            rounding_mode="floor",
        )
        child_slot = (child_bits[:, 0] * 2 + child_bits[:, 1]) * 2 + child_bits[:, 2]
        parent_flat = self._flat_cell_index(
            batch_id[child_rows], parent_coords, self.latent_shape
        )
        child_table[parent_flat, child_slot] = child_rows
        if child_occupancy is not None:
            flat_slot = parent_flat * 8 + child_slot
            child_occupancy.view(-1).index_add_(
                0,
                flat_slot,
                torch.ones_like(flat_slot, dtype=child_occupancy.dtype),
            )

        split_mask = (child_table >= 0).all(dim=1)
        if self.validate_mapping:
            assert occupancy is not None and child_occupancy is not None
            if bool((occupancy > 1).any()):
                raise ValueError("coarse Octree leaves overlap on the latent grid.")
            if bool((child_occupancy > 1).any()):
                raise ValueError("a depth-6 sibling slot is duplicated.")
            child_counts = (child_occupancy > 0).sum(dim=1)
            if bool(((child_counts > 0) & (child_counts != 8)).any()):
                raise ValueError("depth-6 leaves must form complete eight-sibling groups.")
            if bool(((occupancy > 0) & split_mask).any()):
                raise ValueError("coarse and depth-6 leaves overlap on the latent grid.")
            if bool(((occupancy == 0) & ~split_mask).any()):
                raise ValueError("Octree leaves do not fully cover the latent grid.")

        safe_owner = owner_index.clamp_min(0)
        latent_flat = projected.index_select(0, safe_owner)
        if relative_input is not None:
            latent_flat = latent_flat + self.relative_position_mlp(relative_input)
        children = projected[child_table[split_mask]].reshape(-1, 8, self.out_dim)
        if self.resample_mode == "copy_pool":
            latent_flat[split_mask] = children.mean(dim=1)
        else:
            latent_flat[split_mask] = self.child_fusion(
                children.reshape(-1, 8 * self.out_dim)
            )
        return latent_flat.view(batch_size, *self.latent_shape, self.out_dim)


@dataclass
class OctVideoEncoderOutput:
    hidden: torch.Tensor
    mu: torch.Tensor
    logvar: torch.Tensor
    z: torch.Tensor
    context_244_shape: tuple[int, int, int]
    latent_488_shape: tuple[int, int, int]
