from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from octvideo.representations.sparse_video import SparseVideoInputMeta


def _cuda_autocast_is_enabled(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    try:
        return bool(torch.is_autocast_enabled("cuda"))
    except TypeError:
        return bool(torch.is_autocast_enabled())


@dataclass
class DenseVoxelTokenContext:
    pyramid_table: torch.Tensor
    routing_rows: tuple[tuple[int, int, int, int, int], ...]
    minimum_depth: int
    batch_size: int
    output_dtype: torch.dtype

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        self.pyramid_table.record_stream(stream)


class DenseVoxelTokenEncoder(nn.Module):
    """Build dense video features and gather one residual per sparse token."""

    def __init__(
        self,
        *,
        out_dim: int,
        patch_size: Sequence[int] = (4, 8, 8),
        sparse_depth: int = 5,
        hidden_channels: int = 24,
        num_layers: int = 2,
        stem_mode: str = "conv",
        conv_mode: str = "separable",
        pool_stats: Sequence[str] = ("mean",),
        max_depth: int = 16,
        residual_scale_init: float = 1.0,
        start_epoch: int = 0,
    ) -> None:
        super().__init__()
        self.out_dim = int(out_dim)
        self.patch_size = tuple(int(v) for v in patch_size)
        if len(self.patch_size) != 3 or any(v <= 0 for v in self.patch_size):
            raise ValueError(f"patch_size must be three positive ints, got {patch_size}.")
        self.sparse_depth = int(sparse_depth)
        self.max_depth = int(max_depth)
        self.start_epoch = int(start_epoch)
        self.current_epoch = 0
        if self.start_epoch < 0:
            raise ValueError(f"start_epoch must be non-negative, got {start_epoch}.")
        self.hidden_channels = int(hidden_channels)
        if self.hidden_channels <= 0:
            raise ValueError(f"hidden_channels must be positive, got {hidden_channels}.")
        self.stem_mode = str(stem_mode)
        if self.stem_mode not in {"conv", "avgpool_conv"}:
            raise ValueError(f"stem_mode must be 'conv' or 'avgpool_conv', got {stem_mode!r}.")
        self.conv_mode = str(conv_mode)
        if self.conv_mode not in {"separable", "full"}:
            raise ValueError(f"conv_mode must be 'separable' or 'full', got {conv_mode!r}.")
        stats = tuple(str(v) for v in pool_stats)
        if not stats:
            raise ValueError("pool_stats must contain at least one statistic.")
        unsupported = sorted(set(stats) - {"mean", "max", "std"})
        if unsupported:
            raise ValueError(f"Unsupported pool_stats: {unsupported}.")
        self.pool_stats = stats
        self.pyramid_mode = "recursive"

        if self.stem_mode == "conv":
            self.stem = nn.Sequential(
                nn.Conv3d(3, self.hidden_channels, kernel_size=self.patch_size, stride=self.patch_size),
                nn.SiLU(),
            )
        else:
            self.stem = nn.Sequential(
                nn.AvgPool3d(kernel_size=self.patch_size, stride=self.patch_size),
                nn.Conv3d(3, self.hidden_channels, kernel_size=1),
                nn.SiLU(),
            )

        layers = []
        for _ in range(int(num_layers)):
            if self.conv_mode == "separable":
                layers.extend(
                    [
                        nn.Conv3d(
                            self.hidden_channels,
                            self.hidden_channels,
                            kernel_size=3,
                            padding=1,
                            groups=self.hidden_channels,
                        ),
                        nn.SiLU(),
                        nn.Conv3d(self.hidden_channels, self.hidden_channels, kernel_size=1),
                        nn.SiLU(),
                    ]
                )
            else:
                layers.extend(
                    [
                        nn.Conv3d(self.hidden_channels, self.hidden_channels, kernel_size=3, padding=1),
                        nn.SiLU(),
                    ]
                )
        self.grid_net = nn.Sequential(*layers)
        residual_scale_init = float(residual_scale_init)
        if residual_scale_init == 0.0:
            raise ValueError(
                "residual_scale_init must be non-zero because the residual head is already "
                "zero-initialized; setting both to zero prevents either from learning."
            )
        self.head = nn.Linear(self.hidden_channels * len(self.pool_stats), self.out_dim)
        self.residual_scale = nn.Parameter(torch.tensor(residual_scale_init))
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def set_current_epoch(self, epoch: int) -> None:
        self.current_epoch = int(epoch)

    def configure_runtime(self, *, pyramid_mode: str = "recursive") -> None:
        pyramid_mode = str(pyramid_mode).lower()
        if pyramid_mode not in {"direct", "recursive"}:
            raise ValueError(
                "dense-token pyramid_mode must be 'direct' or 'recursive', "
                f"got {pyramid_mode!r}."
            )
        self.pyramid_mode = pyramid_mode

    def set_start_epoch(self, epoch: int) -> None:
        epoch = int(epoch)
        if epoch < 0:
            raise ValueError(f"start epoch must be non-negative, got {epoch}.")
        self.start_epoch = epoch

    def is_active(self) -> bool:
        return int(self.current_epoch) >= int(self.start_epoch)

    def _zero_link(self, out: torch.Tensor) -> torch.Tensor:
        zero = out.new_zeros(())
        for param in self.parameters():
            if param.requires_grad:
                zero = zero + param.sum().to(dtype=out.dtype) * 0.0
        return out + zero

    @staticmethod
    def _pool_grid(x: torch.Tensor, scale: int, stat: str) -> torch.Tensor:
        if scale <= 1:
            if stat == "std":
                return x.new_zeros(x.shape)
            return x
        kernel = (int(scale), int(scale), int(scale))
        if stat == "mean":
            return F.avg_pool3d(x, kernel_size=kernel, stride=kernel)
        if stat == "max":
            return F.max_pool3d(x, kernel_size=kernel, stride=kernel)
        mean = F.avg_pool3d(x, kernel_size=kernel, stride=kernel)
        mean_sq = F.avg_pool3d(x * x, kernel_size=kernel, stride=kernel)
        return (mean_sq - mean * mean).clamp_min(0.0).sqrt()

    def _pyramid_for_depth(self, grid: torch.Tensor, depth: int) -> torch.Tensor:
        scale = 1 << max(0, self.sparse_depth - int(depth))
        pooled = [self._pool_grid(grid, scale, stat) for stat in self.pool_stats]
        return torch.cat(pooled, dim=1)

    def _recursive_pyramid(
        self,
        grid: torch.Tensor,
        minimum_depth: int,
    ) -> dict[int, torch.Tensor]:
        """Build exact power-of-two pooling levels without rereading the base grid."""
        minimum_depth = int(minimum_depth)
        maximum_scale = 1 << (self.sparse_depth - minimum_depth)
        if any(int(size) % maximum_scale != 0 for size in grid.shape[-3:]):
            return {
                depth: self._pyramid_for_depth(grid, depth)
                for depth in range(minimum_depth, self.sparse_depth + 1)
            }

        need_mean = "mean" in self.pool_stats or "std" in self.pool_stats
        need_max = "max" in self.pool_stats
        need_std = "std" in self.pool_stats
        mean_grid = grid if need_mean else None
        max_grid = grid if need_max else None
        second_moment = grid.square() if need_std else None
        pyramid: dict[int, torch.Tensor] = {}

        for depth in range(self.sparse_depth, minimum_depth - 1, -1):
            if depth < self.sparse_depth:
                if mean_grid is not None:
                    mean_grid = F.avg_pool3d(mean_grid, kernel_size=2, stride=2)
                if max_grid is not None:
                    max_grid = F.max_pool3d(max_grid, kernel_size=2, stride=2)
                if second_moment is not None:
                    second_moment = F.avg_pool3d(
                        second_moment, kernel_size=2, stride=2
                    )

            features = []
            for stat in self.pool_stats:
                if stat == "mean":
                    assert mean_grid is not None
                    features.append(mean_grid)
                elif stat == "max":
                    assert max_grid is not None
                    features.append(max_grid)
                else:
                    assert mean_grid is not None and second_moment is not None
                    if depth == self.sparse_depth:
                        features.append(torch.zeros_like(grid))
                    else:
                        features.append(
                            (second_moment - mean_grid.square()).clamp_min(0.0).sqrt()
                        )
            pyramid[depth] = torch.cat(features, dim=1)
        return pyramid

    def prepare(
        self,
        video: torch.Tensor,
        *,
        stage_timer: Callable[[str, Callable[[], Any]], Any] | None = None,
    ) -> DenseVoxelTokenContext:
        """Compute topology-independent dense features and pooling levels."""
        if video.ndim != 5:
            raise ValueError(f"video must be (B, C, T, H, W), got shape={tuple(video.shape)}.")
        if video.shape[1] != 3:
            raise ValueError(f"dense_token_encoder expects RGB video with C=3, got C={video.shape[1]}.")
        if not self.is_active():
            raise RuntimeError("cannot precompute an inactive dense token encoder")

        pt, ph, pw = self.patch_size
        if video.shape[-3] % pt != 0 or video.shape[-2] % ph != 0 or video.shape[-1] % pw != 0:
            raise ValueError(
                "dense_token_encoder patch_size must divide video THW, "
                f"got video={tuple(video.shape[-3:])}, patch_size={self.patch_size}."
            )
        output_dtype = video.dtype
        if not _cuda_autocast_is_enabled(video.device):
            video = video.to(dtype=next(self.parameters()).dtype)
        run_stage = (lambda _name, fn: fn()) if stage_timer is None else stage_timer
        grid = run_stage("dense_token_stem", lambda: self.stem(video))
        grid = run_stage("dense_token_grid_net", lambda: self.grid_net(grid))

        max_pool_scale = min(int(value) for value in grid.shape[-3:])
        candidate_depths = tuple(
            depth
            for depth in range(self.sparse_depth + 1)
            if (1 << (self.sparse_depth - depth)) <= max_pool_scale
        )
        if not candidate_depths:
            raise ValueError(
                "dense_token_encoder grid is too small for every sparse depth: "
                f"grid={tuple(grid.shape[-3:])}, sparse_depth={self.sparse_depth}."
            )
        minimum_depth = candidate_depths[0]
        if self.pyramid_mode == "recursive":
            build_pyramid = lambda: self._recursive_pyramid(grid, minimum_depth)
        else:
            build_pyramid = lambda: {
                depth: self._pyramid_for_depth(grid, depth)
                for depth in candidate_depths
            }
        feature_pyramid = run_stage("dense_token_multiscale_pool", build_pyramid)

        feature_tables = []
        routing_rows = []
        table_offset = 0
        for depth in candidate_depths:
            scale = 1 << (self.sparse_depth - depth)
            feat_grid = feature_pyramid[depth]
            _, channels, gt, gh, gw = feat_grid.shape
            table = feat_grid.permute(0, 2, 3, 4, 1).reshape(-1, channels)
            feature_tables.append(table)
            routing_rows.append((table_offset, scale, gt, gh, gw))
            table_offset += int(table.shape[0])
        pyramid_table = run_stage(
            "dense_token_pyramid_concat",
            lambda: torch.cat(feature_tables, dim=0),
        )
        return DenseVoxelTokenContext(
            pyramid_table=pyramid_table,
            routing_rows=tuple(routing_rows),
            minimum_depth=minimum_depth,
            batch_size=int(video.shape[0]),
            output_dtype=output_dtype,
        )

    def gather(
        self,
        context: DenseVoxelTokenContext,
        meta: SparseVideoInputMeta,
        *,
        stage_timer: Callable[[str, Callable[[], Any]], Any] | None = None,
    ) -> torch.Tensor:
        """Gather one learned residual for each finalized sparse leaf."""
        if meta.coord_hwt_bounds is None:
            raise ValueError("dense_token_encoder requires meta.coord_hwt_bounds.")
        run_stage = (lambda _name, fn: fn()) if stage_timer is None else stage_timer
        depths = meta.depth[:, 0].long()
        batch_id = meta.batch_id[:, 0].long()
        bounds = meta.coord_hwt_bounds.long()

        def validate_depths() -> torch.Tensor:
            valid = (
                (depths >= context.minimum_depth) & (depths <= self.max_depth)
            ).all()
            message = (
                "dense_token_encoder received a depth outside the supported range "
                f"[{context.minimum_depth}, {self.max_depth}]."
            )
            if depths.device.type == "cuda":
                torch._assert_async(valid, message)
            elif not bool(valid):
                raise ValueError(message)
            return depths

        depths = run_stage("dense_token_depth_validate", validate_depths)

        def route_tokens() -> torch.Tensor:
            routing = depths.new_tensor(context.routing_rows)
            candidate_index = depths.clamp(
                min=context.minimum_depth,
                max=self.sparse_depth,
            ) - context.minimum_depth
            token_routing = routing.index_select(0, candidate_index)
            offset, scale, gt, gh, gw = token_routing.unbind(dim=1)
            pt, ph, pw = self.patch_size
            b = batch_id.clamp(min=0, max=context.batch_size - 1)
            t = torch.div(bounds[:, 0], pt * scale, rounding_mode="floor").clamp_min(0)
            h = torch.div(bounds[:, 1], scale, rounding_mode="floor").clamp_min(0)
            w = torch.div(bounds[:, 2], scale, rounding_mode="floor").clamp_min(0)
            t = torch.minimum(t, gt - 1)
            h = torch.minimum(h, gh - 1)
            w = torch.minimum(w, gw - 1)
            return offset + ((b * gt + t) * gh + h) * gw + w

        flat_index = run_stage("dense_token_route", route_tokens)
        gathered = run_stage(
            "dense_token_gather",
            lambda: context.pyramid_table.index_select(0, flat_index),
        )
        out = run_stage(
            "dense_token_head",
            lambda: self.head(gathered).to(dtype=context.output_dtype),
        )
        return out * self.residual_scale.to(dtype=out.dtype)

    def forward(
        self,
        video: torch.Tensor,
        meta: SparseVideoInputMeta,
        *,
        stage_timer: Callable[[str, Callable[[], Any]], Any] | None = None,
    ) -> torch.Tensor:
        if video.ndim != 5:
            raise ValueError(f"video must be (B, C, T, H, W), got shape={tuple(video.shape)}.")
        if video.shape[1] != 3:
            raise ValueError(f"dense_token_encoder expects RGB video with C=3, got C={video.shape[1]}.")
        if meta.coord_hwt_bounds is None:
            raise ValueError("dense_token_encoder requires meta.coord_hwt_bounds.")
        n_token = int(meta.depth.shape[0])
        out = video.new_zeros((n_token, self.out_dim))
        if n_token == 0 or not self.is_active():
            return self._zero_link(out)

        run_stage = (
            (lambda _name, fn: fn())
            if stage_timer is None
            else stage_timer
        )
        context = self.prepare(video, stage_timer=run_stage)
        return self.gather(context, meta, stage_timer=run_stage)
