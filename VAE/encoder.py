from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from octvideo.modules.dense_token_residual import (
    DenseVoxelTokenContext,
    DenseVoxelTokenEncoder,
)
from octvideo.representations.sparse_video import (
    SparseVideoInputMeta,
    SparseVideoModelInput,
    morton_center_sort_permutation,
)
from VAE.stage_timing import StageTimer

from .resampler import DirectOctreeLatentResampler, OctVideoEncoderOutput, _grid_shape


@dataclass
class OctVideoEncoderPrecompute:
    dense_token: DenseVoxelTokenContext | None = None
    dense_token_event: torch.cuda.Event | None = None
    dense_latent: torch.Tensor | None = None
    dense_latent_event: torch.cuda.Event | None = None


class MortonConv1dBlock(nn.Module):
    """Pre-norm double-residual depthwise Conv1d block."""

    def __init__(self, dim: int, kernel_size: int, dilation: int, mlp_ratio: float) -> None:
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError(f"conv1d_kernel_size must be odd, got {kernel_size}.")
        if dilation <= 0:
            raise ValueError(f"conv1d dilation must be positive, got {dilation}.")
        hidden_dim = max(1, int(round(dim * float(mlp_ratio))))
        self.depthwise = nn.Conv1d(
            dim,
            dim,
            kernel_size=kernel_size,
            padding=dilation * (kernel_size - 1) // 2,
            dilation=dilation,
            groups=dim,
        )
        self.norm_conv = nn.LayerNorm(dim)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden_dim, dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compatibility wrapper accepting the historical ``(B,C,L)`` layout."""
        mask_blc = None if valid_mask is None else valid_mask.transpose(1, 2)
        return self.forward_blc(x.transpose(1, 2), mask_blc).transpose(1, 2)

    def forward_blc(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the block while keeping residual and MLP tensors in ``(B,L,C)``."""
        mask = None
        if valid_mask is not None:
            if valid_mask.shape != (x.shape[0], x.shape[1], 1):
                raise ValueError(
                    "valid_mask must have shape (B,L,1), got "
                    f"{tuple(valid_mask.shape)} for x={tuple(x.shape)}."
                )
            mask = valid_mask.to(device=x.device, dtype=x.dtype)
        conv_input = self.norm_conv(x).transpose(1, 2).contiguous()
        if mask is not None:
            conv_input = conv_input * mask.transpose(1, 2)
        valid_positions = None if valid_mask is None else valid_mask.sum()
        if valid_positions is not None:
            self.depthwise._flop_valid_positions = valid_positions
        try:
            x = x + self.depthwise(conv_input).transpose(1, 2)
        finally:
            if valid_positions is not None:
                del self.depthwise._flop_valid_positions
        if mask is not None:
            x = x * mask
        mlp_input = self.norm_mlp(x)
        linear_layers = [layer for layer in self.mlp if isinstance(layer, nn.Linear)]
        if valid_positions is not None:
            for layer in linear_layers:
                layer._flop_valid_positions = valid_positions
        try:
            x = x + self.mlp(mlp_input)
        finally:
            if valid_positions is not None:
                for layer in linear_layers:
                    del layer._flop_valid_positions
        return x if mask is None else x * mask

    def forward_blc_inference(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compile-friendly masked inference path without FLOP instrumentation."""
        mask = valid_mask.to(device=x.device, dtype=x.dtype)
        conv_input = self.norm_conv(x).transpose(1, 2).contiguous()
        conv_input = conv_input * mask.transpose(1, 2)
        x = (x + self.depthwise(conv_input).transpose(1, 2)) * mask
        x = (x + self.mlp(self.norm_mlp(x))) * mask
        return x


class LatentGridConvBlock(nn.Module):
    """Small regular-grid residual block used after sparse-to-latent mapping."""

    def __init__(self, dim: int, kernel_size: int = 3, mlp_ratio: float = 1.0) -> None:
        super().__init__()
        if int(kernel_size) % 2 != 1:
            raise ValueError(f"latent_grid_kernel_size must be odd, got {kernel_size}.")
        hidden_dim = max(1, int(round(int(dim) * float(mlp_ratio))))
        self.norm_conv = nn.GroupNorm(1, int(dim))
        self.depthwise = nn.Conv3d(
            int(dim), int(dim), kernel_size=int(kernel_size),
            padding=int(kernel_size) // 2, groups=int(dim),
        )
        self.norm_mlp = nn.GroupNorm(1, int(dim))
        self.mlp = nn.Sequential(
            nn.Conv3d(int(dim), hidden_dim, kernel_size=1),
            nn.GELU(approximate="tanh"),
            nn.Conv3d(hidden_dim, int(dim), kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.depthwise(self.norm_conv(x))
        return x + self.mlp(self.norm_mlp(x))


class DenseLatentResidualEncoder(nn.Module):
    """Small regular-grid video branch for a residual latent detail signal."""

    def __init__(
        self,
        *,
        out_dim: int,
        latent_stride: Sequence[int],
        hidden_channels: int = 32,
        depth: int = 1,
        kernel_size: int = 3,
        residual_scale_init: float = 1.0,
        start_epoch: int = 0,
    ) -> None:
        super().__init__()
        self.latent_stride = tuple(int(value) for value in latent_stride)
        if len(self.latent_stride) != 3 or any(value <= 0 for value in self.latent_stride):
            raise ValueError(f"latent_stride must contain three positive ints, got {latent_stride}.")
        if int(hidden_channels) <= 0 or int(depth) <= 0:
            raise ValueError("dense_latent_residual hidden_channels and depth must be positive.")
        if int(kernel_size) % 2 != 1:
            raise ValueError(f"dense_latent_residual kernel_size must be odd, got {kernel_size}.")
        if int(start_epoch) < 0:
            raise ValueError(f"dense_latent_residual start_epoch must be non-negative, got {start_epoch}.")

        hidden_channels = int(hidden_channels)
        self.start_epoch = int(start_epoch)
        self.current_epoch = 0
        self.stem = nn.Sequential(
            nn.Conv3d(3, hidden_channels, kernel_size=self.latent_stride, stride=self.latent_stride),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.GroupNorm(1, hidden_channels),
                    nn.Conv3d(
                        hidden_channels,
                        hidden_channels,
                        kernel_size=int(kernel_size),
                        padding=int(kernel_size) // 2,
                        groups=hidden_channels,
                    ),
                    nn.SiLU(),
                    nn.Conv3d(hidden_channels, hidden_channels, kernel_size=1),
                )
                for _ in range(int(depth))
            ]
        )
        self.head = nn.Conv3d(hidden_channels, int(out_dim), kernel_size=1)
        self.residual_scale = nn.Parameter(torch.tensor(float(residual_scale_init)))
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def set_current_epoch(self, epoch: int) -> None:
        self.current_epoch = int(epoch)

    def is_active(self) -> bool:
        return self.current_epoch >= self.start_epoch

    def _zero_link(self, video: torch.Tensor) -> torch.Tensor:
        shape = (
            int(video.shape[0]),
            int(video.shape[2] // self.latent_stride[0]),
            int(video.shape[3] // self.latent_stride[1]),
            int(video.shape[4] // self.latent_stride[2]),
            int(self.head.out_channels),
        )
        out = video.new_zeros(shape)
        for parameter in self.parameters():
            if parameter.requires_grad:
                out = out + parameter.sum().to(dtype=out.dtype) * 0.0
        return out

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        if video.ndim != 5 or int(video.shape[1]) != 3:
            raise ValueError(f"dense_latent_residual expects RGB video (B,3,T,H,W), got {tuple(video.shape)}.")
        if any(int(size) % stride for size, stride in zip(video.shape[2:], self.latent_stride)):
            raise ValueError(
                "dense_latent_residual latent_stride must divide video THW, "
                f"got video={tuple(video.shape[2:])}, stride={self.latent_stride}."
            )
        if not self.is_active():
            return self._zero_link(video)
        x = self.stem(video)
        for block in self.blocks:
            x = x + block(x)
        x = self.head(x) * self.residual_scale.to(dtype=x.dtype)
        return x.permute(0, 2, 3, 4, 1).contiguous()


class OctVideoEncoder(nn.Module):
    """Encode sparse tokens with a Morton-ordered 1D convolution.

    Morton-ordered inputs run directly. Older inputs are temporarily sorted for
    sequence processing and restored before metadata-aware latent resampling.
    """

    def __init__(
        self,
        *,
        output_thw: Sequence[int] = (32, 256, 256),
        latent_compression_thw: Sequence[int] = (4, 8, 8),
        sparse_patch_size: Sequence[int] = (2, 4, 4),
        sparse_depth: int = 6,
        in_features: int = 384,
        conv1d_dim: int = 512,
        conv1d_depth: int = 6,
        conv1d_kernel_size: int = 7,
        conv1d_mlp_ratio: float = 4.0,
        conv1d_dilations: Sequence[int] | None = None,
        conv1d_order: str = "morton",
        dim: int = 128,
        latent_channels: int = 16,
        relative_position_hidden_dim: int = 64,
        resample_mode: str = "copy_pool",
        latent_grid_depth: int = 1,
        latent_grid_kernel_size: int = 3,
        latent_grid_mlp_ratio: float = 1.0,
        dense_token_encoder: dict | None = None,
        dense_latent_residual: dict | None = None,
        parallel_dense_latent_residual: bool = False,
        latent_source: str = "fused",
        validate_resampling: bool = False,
        max_depth_embed: int = 16,
    ) -> None:
        super().__init__()
        self.output_thw = tuple(int(value) for value in output_thw)
        self.latent_compression_thw = tuple(int(value) for value in latent_compression_thw)
        self.sparse_patch_size = tuple(int(value) for value in sparse_patch_size)
        self.sparse_depth = int(sparse_depth)
        self.in_features = int(in_features)
        self.conv1d_dim = int(conv1d_dim)
        self.conv1d_order = str(conv1d_order).lower()
        if self.conv1d_order not in {"morton", "input"}:
            raise ValueError("conv1d_order must be 'morton' or 'input'.")
        self.latent_source = str(latent_source).lower()
        if self.latent_source not in {"fused", "octree", "dense_residual"}:
            raise ValueError(
                "latent_source must be 'fused', 'octree', or 'dense_residual', "
                f"got {latent_source!r}."
            )
        self.use_octree_latent = self.latent_source != "dense_residual"
        self.use_dense_latent = self.latent_source != "octree"
        self.parallel_dense_latent_residual = bool(parallel_dense_latent_residual)
        self._dense_latent_stream = None
        self.dim = int(dim)
        self.latent_channels = int(latent_channels)
        self.latent_grid_depth = int(latent_grid_depth)
        if self.latent_grid_depth < 0:
            raise ValueError(f"latent_grid_depth must be non-negative, got {latent_grid_depth}.")
        if len(self.output_thw) != 3 or len(self.latent_compression_thw) != 3:
            raise ValueError("output_thw and latent_compression_thw must have length 3.")
        if len(self.sparse_patch_size) != 3:
            raise ValueError("sparse_patch_size must have length 3.")
        if int(conv1d_depth) <= 0:
            raise ValueError(f"conv1d_depth must be positive, got {conv1d_depth}.")

        self.context_244_shape = _grid_shape(self.output_thw, self.sparse_patch_size)
        self.latent_488_shape = _grid_shape(self.output_thw, self.latent_compression_thw)
        if self.latent_488_shape != tuple(value // 2 for value in self.context_244_shape):
            raise ValueError("latent_compression_thw must be twice sparse_patch_size.")

        dilations = (
            [1 << min(index % 3, 2) for index in range(int(conv1d_depth))]
            if conv1d_dilations is None
            else [int(value) for value in conv1d_dilations]
        )
        if len(dilations) != int(conv1d_depth):
            raise ValueError(
                "conv1d_dilations must have one entry per block: "
                f"got {len(dilations)} for depth {conv1d_depth}."
            )

        self.token_proj = nn.Sequential(
            nn.LayerNorm(self.in_features),
            nn.Linear(self.in_features, self.conv1d_dim),
            nn.GELU(approximate="tanh"),
        )
        dense_cfg = dict(dense_token_encoder or {})
        dense_enabled = bool(dense_cfg.pop("enabled", False))
        if dense_enabled:
            self.dense_token_encoder = DenseVoxelTokenEncoder(
                out_dim=self.conv1d_dim,
                patch_size=dense_cfg.pop("patch_size", self.sparse_patch_size),
                sparse_depth=int(dense_cfg.pop("sparse_depth", self.sparse_depth)),
                hidden_channels=int(dense_cfg.pop("hidden_channels", 24)),
                num_layers=int(dense_cfg.pop("num_layers", 2)),
                stem_mode=str(dense_cfg.pop("stem_mode", "conv")),
                conv_mode=str(dense_cfg.pop("conv_mode", "separable")),
                pool_stats=dense_cfg.pop("pool_stats", ("mean",)),
                max_depth=int(dense_cfg.pop("max_depth", max_depth_embed)),
                residual_scale_init=float(dense_cfg.pop("residual_scale_init", 1.0)),
                start_epoch=int(dense_cfg.pop("start_epoch", 0)),
            )
            if dense_cfg:
                raise ValueError(f"Unsupported dense_token_encoder keys: {sorted(dense_cfg)}")
        else:
            self.dense_token_encoder = None
        latent_dense_cfg = dict(dense_latent_residual or {})
        latent_dense_enabled = bool(latent_dense_cfg.pop("enabled", False))
        if latent_dense_enabled:
            self.dense_latent_residual = DenseLatentResidualEncoder(
                out_dim=self.dim,
                latent_stride=self.latent_compression_thw,
                hidden_channels=int(latent_dense_cfg.pop("hidden_channels", 32)),
                depth=int(latent_dense_cfg.pop("depth", 1)),
                kernel_size=int(latent_dense_cfg.pop("kernel_size", 3)),
                residual_scale_init=float(latent_dense_cfg.pop("residual_scale_init", 1.0)),
                start_epoch=int(latent_dense_cfg.pop("start_epoch", 0)),
            )
            if latent_dense_cfg:
                raise ValueError(
                    f"Unsupported dense_latent_residual keys: {sorted(latent_dense_cfg)}"
                )
        else:
            self.dense_latent_residual = None
        if self.latent_source == "dense_residual" and self.dense_latent_residual is None:
            raise ValueError(
                f"latent_source={self.latent_source!r} requires "
                "dense_latent_residual.enabled=true."
            )
        self.use_dense_latent = bool(
            self.latent_source != "octree"
            and self.dense_latent_residual is not None
        )
        self.sparse_depth_embed = nn.Embedding(int(max_depth_embed) + 1, self.conv1d_dim)
        self.blocks = nn.ModuleList(
            MortonConv1dBlock(
                self.conv1d_dim,
                kernel_size=int(conv1d_kernel_size),
                dilation=dilation,
                mlp_ratio=float(conv1d_mlp_ratio),
            )
            for dilation in dilations
        )
        self.latent_resampler = DirectOctreeLatentResampler(
            in_dim=self.conv1d_dim,
            out_dim=self.dim,
            latent_shape=self.latent_488_shape,
            latent_compression_thw=self.latent_compression_thw,
            sparse_patch_size=self.sparse_patch_size,
            sparse_depth=self.sparse_depth,
            relative_hidden_dim=int(relative_position_hidden_dim),
            resample_mode=str(resample_mode),
            validate_mapping=bool(validate_resampling),
        )
        latent_t, latent_h, latent_w = self.latent_488_shape
        self.pos_embed_488 = nn.Parameter(torch.zeros(1, latent_t, latent_h, latent_w, self.dim))
        self.latent_norm = nn.LayerNorm(self.dim)
        self.mu_proj = nn.Linear(self.dim, self.latent_channels)
        self.logvar_proj = nn.Linear(self.dim, self.latent_channels)
        self.latent_grid_blocks = nn.ModuleList(
            LatentGridConvBlock(
                self.dim,
                kernel_size=int(latent_grid_kernel_size),
                mlp_ratio=float(latent_grid_mlp_ratio),
            )
            for _ in range(self.latent_grid_depth)
        )
        self.last_context_244_tokens = 0
        self.last_latent_488_tokens = int(torch.tensor(self.latent_488_shape).prod().item())
        self._conv1d_bucket_sizes: tuple[int, ...] = ()
        self._compiled_conv1d_stack = None

        if not self.use_octree_latent:
            for module in (
                self.token_proj,
                self.dense_token_encoder,
                self.sparse_depth_embed,
                self.blocks,
                self.latent_resampler,
            ):
                if module is not None:
                    module.requires_grad_(False)
        if not self.use_dense_latent and self.dense_latent_residual is not None:
            self.dense_latent_residual.requires_grad_(False)

    def configure_conv1d_runtime(
        self,
        *,
        bucket_sizes: Sequence[int] = (),
        compile_stack: bool = False,
        compile_mode: str = "reduce-overhead",
    ) -> None:
        """Configure optional fixed-shape Conv1D inference execution."""
        buckets = tuple(sorted(set(int(value) for value in bucket_sizes)))
        if any(value <= 0 for value in buckets):
            raise ValueError(f"conv1d bucket sizes must be positive, got {buckets}.")
        if compile_stack and not buckets:
            raise ValueError("compiled Conv1D execution requires at least one bucket size.")
        self._conv1d_bucket_sizes = buckets
        self._compiled_conv1d_stack = None
        if compile_stack:
            if not hasattr(torch, "compile"):
                raise RuntimeError("Conv1D compilation requires torch.compile support.")
            self._compiled_conv1d_stack = torch.compile(
                self._run_conv1d_stack_inference,
                mode=str(compile_mode),
                dynamic=False,
            )

    def warmup_conv1d_runtime(self, *, input_dtype: torch.dtype | None = None) -> None:
        """Materialize one compiled graph per configured bucket."""
        if self._compiled_conv1d_stack is None:
            return
        parameter = next(self.parameters())
        dtype = parameter.dtype if input_dtype is None else input_dtype
        for bucket in self._conv1d_bucket_sizes:
            sequence = torch.zeros(
                1,
                bucket,
                self.conv1d_dim,
                device=parameter.device,
                dtype=dtype,
            )
            valid_mask = torch.ones(
                1, bucket, 1, device=parameter.device, dtype=torch.bool
            )
            self._compiled_conv1d_stack(sequence, valid_mask)

    def _run_conv1d_stack_inference(
        self,
        sequence: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        for block in self.blocks:
            sequence = block.forward_blc_inference(sequence, valid_mask)
        return sequence

    def _conv1d_bucket_size(self, token_count: int) -> int | None:
        for bucket in self._conv1d_bucket_sizes:
            if int(token_count) <= bucket:
                return bucket
        return None

    def _sorted_rows_in_morton_order(self, meta: SparseVideoInputMeta) -> list[torch.Tensor]:
        perm = morton_center_sort_permutation(
            meta,
            patch_t=self.sparse_patch_size[0],
            depth=self.sparse_depth,
        )
        counts = [int(value) for value in meta.batch_n_token[:, 0].detach().cpu().tolist()]
        return list(perm.split(counts))

    def _run_blocks_in_morton_order(
        self,
        x: torch.Tensor,
        sorted_rows_list: list[torch.Tensor],
    ) -> torch.Tensor:
        if len(sorted_rows_list) > 1 or self._conv1d_bucket_sizes:
            sequences = [x[rows] for rows in sorted_rows_list]
            processed = self._run_blocks_padded(sequences)
            output = torch.empty_like(x)
            for rows, sequence in zip(sorted_rows_list, processed):
                output[rows] = sequence
            return output
        output = torch.empty_like(x)
        for sorted_rows in sorted_rows_list:
            sequence = x[sorted_rows].unsqueeze(0)
            for block in self.blocks:
                sequence = block.forward_blc(sequence)
            output[sorted_rows] = sequence.squeeze(0)
        return output

    def _run_blocks_padded(self, sequences: list[torch.Tensor]) -> list[torch.Tensor]:
        """Run ragged Morton sequences as one masked Conv1D batch."""
        if not sequences:
            return []
        counts = [int(sequence.shape[0]) for sequence in sequences]
        max_count = max(counts, default=0)
        if max_count == 0:
            return [sequence.clone() for sequence in sequences]
        padded = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True)
        bucket = self._conv1d_bucket_size(max_count)
        if bucket is not None and bucket > max_count:
            padded = F.pad(padded, (0, 0, 0, bucket - max_count))
        padded_count = int(padded.shape[1])
        valid_mask = (
            torch.arange(padded_count, device=padded.device).view(1, padded_count, 1)
            < torch.tensor(counts, device=padded.device).view(-1, 1, 1)
        )
        if bucket is not None:
            if self._compiled_conv1d_stack is not None:
                padded = self._compiled_conv1d_stack(padded, valid_mask)
            else:
                padded = self._run_conv1d_stack_inference(padded, valid_mask)
        else:
            for block in self.blocks:
                padded = block.forward_blc(padded, valid_mask=valid_mask)
        return [padded[index, :count] for index, count in enumerate(counts)]

    def _run_blocks_morton_contiguous(
        self,
        x: torch.Tensor,
        meta: SparseVideoInputMeta,
    ) -> torch.Tensor:
        if int(meta.batch_n_token.numel()) == 1:
            if int(x.shape[0]) == 0:
                return x
            if self._conv1d_bucket_sizes:
                return self._run_blocks_padded([x])[0]
            sequence = x.unsqueeze(0)
            for block in self.blocks:
                sequence = block.forward_blc(sequence)
            return sequence.squeeze(0)

        counts = [int(value) for value in meta.batch_n_token[:, 0].detach().cpu().tolist()]
        sequences = []
        offset = 0
        for count in counts:
            sequences.append(x[offset : offset + count])
            offset += count
        if offset != int(x.shape[0]):
            raise ValueError(f"batch_n_token sums to {offset}, expected {x.shape[0]} tokens.")
        outputs = self._run_blocks_padded(sequences)
        return torch.cat(outputs, dim=0) if outputs else torch.empty_like(x)

    def _launch_dense_latent(
        self,
        video: torch.Tensor | None,
        *,
        profile_stages: bool,
    ) -> tuple[torch.Tensor | None, torch.cuda.Stream | None]:
        branch = self.dense_latent_residual if self.use_dense_latent else None
        if branch is None:
            return None, None
        if video is None:
            raise ValueError("dense_latent_residual requires the dense video input.")
        use_parallel = (
            self.parallel_dense_latent_residual
            and video.device.type == "cuda"
            and branch.is_active()
            and not profile_stages
        )
        if not use_parallel:
            return None, None
        current = torch.cuda.current_stream(video.device)
        stream = self._dense_latent_stream
        if stream is None or stream.device != video.device:
            stream = torch.cuda.Stream(device=video.device)
            self._dense_latent_stream = stream
        stream.wait_stream(current)
        video.record_stream(stream)
        with torch.cuda.stream(stream):
            dense_latent = branch(video)
        return dense_latent, stream

    def begin_dense_precompute(
        self,
        video: torch.Tensor,
    ) -> OctVideoEncoderPrecompute | None:
        """Launch topology-independent dense branches before sparse construction."""
        token_active = bool(
            self.use_octree_latent
            and self.dense_token_encoder is not None
            and self.dense_token_encoder.is_active()
        )
        latent_active = bool(
            self.use_dense_latent
            and
            self.dense_latent_residual is not None
            and self.dense_latent_residual.is_active()
        )
        if not token_active and not latent_active:
            return None

        if video.device.type != "cuda":
            return OctVideoEncoderPrecompute(
                dense_token=(
                    self.dense_token_encoder.prepare(video)
                    if token_active
                    else None
                ),
                dense_latent=(
                    self.dense_latent_residual(video)
                    if latent_active
                    else None
                ),
            )

        current = torch.cuda.current_stream(video.device)
        stream = self._dense_latent_stream
        if stream is None or stream.device != video.device:
            stream = torch.cuda.Stream(device=video.device)
            self._dense_latent_stream = stream
        stream.wait_stream(current)
        video.record_stream(stream)

        dense_token = None
        dense_token_event = None
        dense_latent = None
        dense_latent_event = None
        with torch.cuda.stream(stream):
            if token_active:
                assert self.dense_token_encoder is not None
                dense_token = self.dense_token_encoder.prepare(video)
                dense_token_event = torch.cuda.Event()
                dense_token_event.record(stream)
            if latent_active:
                assert self.dense_latent_residual is not None
                dense_latent = self.dense_latent_residual(video)
                dense_latent_event = torch.cuda.Event()
                dense_latent_event.record(stream)
        return OctVideoEncoderPrecompute(
            dense_token=dense_token,
            dense_token_event=dense_token_event,
            dense_latent=dense_latent,
            dense_latent_event=dense_latent_event,
        )

    @staticmethod
    def _wait_dense_token_precompute(
        context: DenseVoxelTokenContext,
        event: torch.cuda.Event | None,
    ) -> None:
        if context.pyramid_table.device.type != "cuda":
            return
        current = torch.cuda.current_stream(context.pyramid_table.device)
        if event is not None:
            current.wait_event(event)
        context.record_stream(current)

    @staticmethod
    def _wait_dense_latent_precompute(
        value: torch.Tensor,
        event: torch.cuda.Event | None,
    ) -> None:
        if value.device.type != "cuda":
            return
        current = torch.cuda.current_stream(value.device)
        if event is not None:
            current.wait_event(event)
        value.record_stream(current)

    def _validate_input(self, image: SparseVideoModelInput) -> None:
        if image.tokens.ndim != 2 or image.tokens.shape[1] < self.in_features:
            raise ValueError(
                f"expected sparse tokens (N,C>={self.in_features}), got {tuple(image.tokens.shape)}."
            )
        if getattr(image.meta, "coord_hwt_bounds", None) is None:
            raise ValueError("conv1d encoder requires coord_hwt_bounds metadata.")
        if image.meta.batch_n_token is None:
            raise ValueError("conv1d encoder requires batch_n_token metadata.")

    def set_current_epoch(self, epoch: int) -> None:
        if self.dense_token_encoder is not None:
            self.dense_token_encoder.set_current_epoch(int(epoch))
        if self.dense_latent_residual is not None:
            self.dense_latent_residual.set_current_epoch(int(epoch))

    def forward(
        self,
        sparse_input: SparseVideoModelInput,
        profile_stages: bool = False,
        video: torch.Tensor | None = None,
        dense_precompute: OctVideoEncoderPrecompute | None = None,
    ) -> OctVideoEncoderOutput:
        self._validate_input(sparse_input)
        meta = sparse_input.meta
        timer = StageTimer(bool(profile_stages), sparse_input.tokens.device)
        if dense_precompute is None:
            dense_latent, dense_stream = self._launch_dense_latent(
                video,
                profile_stages=bool(profile_stages),
            )
        else:
            dense_latent = dense_precompute.dense_latent
            dense_stream = None
        latent_grid = None
        if self.use_octree_latent:
            depth = timer.run(
                "token_depth_prepare",
                lambda: meta.depth[:, 0].long().clamp(
                    min=0, max=self.sparse_depth_embed.num_embeddings - 1
                ),
            )
            x = timer.run(
                "token_base_projection",
                lambda: self.token_proj(sparse_input.tokens[:, : self.in_features]),
            )
            if self.dense_token_encoder is not None:
                if video is None:
                    raise ValueError("dense_token_encoder requires the dense video input.")
                stage_timer = (
                    (lambda name, fn: timer.run(name, fn))
                    if profile_stages
                    else None
                )
                if (
                    dense_precompute is not None
                    and dense_precompute.dense_token is not None
                ):
                    self._wait_dense_token_precompute(
                        dense_precompute.dense_token,
                        dense_precompute.dense_token_event,
                    )
                    dense_token_residual = self.dense_token_encoder.gather(
                        dense_precompute.dense_token,
                        meta,
                        stage_timer=stage_timer,
                    )
                else:
                    dense_token_residual = self.dense_token_encoder(
                        video,
                        meta,
                        stage_timer=stage_timer,
                    )
                x = timer.run(
                    "dense_token_residual_add",
                    lambda: x + dense_token_residual.to(dtype=x.dtype),
                )
            x = timer.run(
                "token_depth_embedding",
                lambda: x + self.sparse_depth_embed(depth).to(dtype=x.dtype),
            )
            if self.conv1d_order == "input":
                x = timer.run(
                    "conv1d_blocks",
                    lambda: self._run_blocks_morton_contiguous(x, meta),
                )
            elif meta.token_order == "morton":
                x = timer.run(
                    "conv1d_blocks",
                    lambda: self._run_blocks_morton_contiguous(x, meta),
                )
            else:
                sorted_rows = timer.run(
                    "morton_sort",
                    lambda: self._sorted_rows_in_morton_order(meta),
                )
                x = timer.run(
                    "conv1d_blocks",
                    lambda: self._run_blocks_in_morton_order(x, sorted_rows),
                )
            latent_grid = timer.run(
                "latent_resampler_grid_write",
                lambda: self.latent_resampler(x, meta),
            )

        if self.use_dense_latent:
            assert self.dense_latent_residual is not None
            if dense_precompute is not None and dense_latent is not None:
                self._wait_dense_latent_precompute(
                    dense_latent,
                    dense_precompute.dense_latent_event,
                )
            elif dense_stream is not None:
                current = torch.cuda.current_stream(video.device)
                current.wait_stream(dense_stream)
                dense_latent.record_stream(current)
            elif dense_latent is None:
                dense_latent = timer.run(
                    "dense_latent_residual",
                    lambda: self.dense_latent_residual(video),
                )
            if latent_grid is None:
                latent_grid = dense_latent
            else:
                latent_grid = latent_grid + dense_latent.to(dtype=latent_grid.dtype)
        if latent_grid is None:
            raise RuntimeError("encoder produced no latent input.")
        latent_grid = timer.run("latent_grid_conv", lambda: self._run_latent_grid_blocks(latent_grid))
        hidden, mu, logvar = timer.run(
            "latent_position_norm_gaussian_heads",
            lambda: self._latent_heads(latent_grid),
        )
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if self.training else mu
        self.last_context_244_tokens = 0
        self.last_stage_timings = timer.seconds
        return OctVideoEncoderOutput(
            hidden=hidden,
            mu=mu,
            logvar=logvar,
            z=z,
            context_244_shape=self.context_244_shape,
            latent_488_shape=self.latent_488_shape,
        )

    def _latent_heads(self, latent_grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = self.latent_norm(latent_grid.reshape(latent_grid.shape[0], -1, self.dim))
        return hidden, self.mu_proj(hidden), self.logvar_proj(hidden)

    def _run_latent_grid_blocks(self, latent_grid: torch.Tensor) -> torch.Tensor:
        latent_grid = latent_grid + self.pos_embed_488.to(dtype=latent_grid.dtype)
        if not self.latent_grid_blocks:
            return latent_grid
        x = latent_grid.permute(0, 4, 1, 2, 3).contiguous()
        for block in self.latent_grid_blocks:
            x = block(x)
        return x.permute(0, 2, 3, 4, 1).contiguous()


# Backward-compatible name used by historical configs and checkpoints.
