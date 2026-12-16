from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from octvideo.modules.utils import convert_module_to
from octvideo.representations.sparse_video import SparseVideoModelInput
from octvideo.modules.precision import PrecisionConvertibleModel, str_to_dtype
from VAE.stage_timing import StageTimer


def _infer_latent_grid(
    output_thw: tuple[int, int, int],
    compression_thw: tuple[int, int, int],
) -> tuple[int, int, int]:
    grid = []
    for output, ratio in zip(output_thw, compression_thw):
        if int(output) <= 0 or int(
                ratio) <= 0 or int(output) % int(ratio) != 0:
            raise ValueError(
                f"output_thw={output_thw} must be positive and divisible by "
                f"compression_thw={compression_thw}.")
        grid.append(int(output) // int(ratio))
    return tuple(grid)


class DenseGridConvBlock(nn.Module):

    def __init__(self,
                 dim: int,
                 *,
                 mlp_ratio: float = 2.0,
                 conv_mode: str = 'full3d') -> None:
        super().__init__()
        self.dim = int(dim)
        self.conv_mode = str(conv_mode)
        if self.conv_mode != 'full3d':
            raise ValueError(
                "The released decoder requires stage488_conv_mode='full3d'.")
        self.norm1 = nn.LayerNorm(self.dim)
        self.conv = nn.Sequential(
            nn.Conv3d(self.dim, self.dim, kernel_size=3, padding=1), nn.SiLU())
        hidden = int(self.dim * float(mlp_ratio))
        self.norm2 = nn.LayerNorm(self.dim)
        self.mlp = nn.Sequential(nn.Linear(self.dim, hidden),
                                 nn.GELU(approximate='tanh'),
                                 nn.Linear(hidden, self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x).permute(0, 4, 1, 2, 3).contiguous()
        y = self.conv(y).permute(0, 2, 3, 4, 1).contiguous()
        x = x + y
        return x + self.mlp(self.norm2(x))


def _morton3_key(coords: torch.Tensor, bits: int) -> torch.Tensor:
    """Build a 3D Morton key from integer token-center coordinates."""
    center2 = coords.long() * 2 + 1
    key = torch.zeros(center2.shape[0],
                      device=center2.device,
                      dtype=torch.long)
    for bit in range(int(bits)):
        for axis in range(3):
            key |= ((center2[:, axis] >> bit) & 1) << (3 * bit + axis)
    return key


class GlobalMortonConv1dBlock(nn.Module):
    """Depthwise 1D convolution over all split child tokens in one sample."""

    def __init__(self,
                 dim: int,
                 *,
                 kernel_size: int = 7,
                 dilation: int = 1,
                 mlp_ratio: float = 2.0) -> None:
        super().__init__()
        if int(kernel_size) % 2 != 1:
            raise ValueError(
                f"stage244_conv1d_kernel_size must be odd, got {kernel_size}.")
        if int(dilation) <= 0:
            raise ValueError(
                f"stage244_conv1d dilation must be positive, got {dilation}.")
        hidden = max(1, int(round(int(dim) * float(mlp_ratio))))
        self.depthwise = nn.Conv1d(
            int(dim),
            int(dim),
            kernel_size=int(kernel_size),
            padding=int(dilation) * (int(kernel_size) - 1) // 2,
            dilation=int(dilation),
            groups=int(dim),
        )
        self.norm = nn.LayerNorm(int(dim))
        self.mlp = nn.Sequential(
            nn.Linear(int(dim), hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden, int(dim)),
        )

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mask = None
        if valid_mask is not None:
            if valid_mask.shape != (x.shape[0], 1, x.shape[2]):
                raise ValueError(
                    "valid_mask must have shape (B,1,L), got "
                    f"{tuple(valid_mask.shape)} for x={tuple(x.shape)}.")
            mask = valid_mask.to(device=x.device, dtype=x.dtype)
            x = x * mask
        valid_positions = None if valid_mask is None else valid_mask.sum()
        if valid_positions is not None:
            self.depthwise._flop_valid_positions = valid_positions
        try:
            y = self.depthwise(x).transpose(1, 2)
        finally:
            if valid_positions is not None:
                del self.depthwise._flop_valid_positions
        linear_layers = [
            layer for layer in self.mlp if isinstance(layer, nn.Linear)
        ]
        if valid_positions is not None:
            for layer in linear_layers:
                layer._flop_valid_positions = valid_positions
        try:
            y = self.mlp(self.norm(y)).transpose(1, 2)
        finally:
            if valid_positions is not None:
                for layer in linear_layers:
                    del layer._flop_valid_positions
        out = x + y
        return out if mask is None else out * mask


class OctVideoSparseDecoder(PrecisionConvertibleModel):
    """Decode the regular latent grid with selective Morton-ordered refinement."""

    supports_sparse_input = True

    def __init__(self,
                 *,
                 output_thw: tuple[int, int, int] = (32, 256, 256),
                 latent_compression_thw: tuple[int, int, int] = (4, 8, 8),
                 latent_channels: int = 16,
                 dim: int = 384,
                 mlp_ratio: float = 2.0,
                 rounds_per_stage: int = 3,
                 stage488_type: str = 'conv',
                 stage488_conv_mode: str = 'full3d',
                 stage244_type: str = 'conv1d',
                 stage244_conv1d_depth: int | None = 2,
                 stage244_conv1d_kernel_size: int = 7,
                 stage244_conv1d_mlp_ratio: float | None = None,
                 stage244_conv1d_dilations: Sequence[int] | None = None,
                 canvas_channels: int = 24,
                 head_channels: int = 32,
                 split_threshold: float = 0.5,
                 split_loss_weight: float = 0.05,
                 split_pos_weight_max: float = 64.0,
                 teacher_force_split_train: bool = True,
                 sparse_depth: int = 6,
                 dtype: str | torch.dtype = 'float32',
                 split_target_patch_size: tuple[int, int, int] = (2, 4, 4),
                 split_target_depth: int | None = None) -> None:
        super().__init__()
        self.output_thw = tuple((int(v) for v in output_thw))
        self.latent_compression_thw = tuple(
            (int(v) for v in latent_compression_thw))
        self.latent_grid = _infer_latent_grid(self.output_thw,
                                              self.latent_compression_thw)
        if self.latent_compression_thw != (4, 8, 8):
            raise ValueError(
                f'OctVideoSparseDecoder expects latent_compression_thw=(4,8,8), got {self.latent_compression_thw}.'
            )
        self.latent_channels = int(latent_channels)
        self.dim = int(dim)
        self.canvas_channels = int(canvas_channels)
        self.split_threshold = float(split_threshold)
        self.split_loss_weight = float(split_loss_weight)
        self.split_pos_weight_max = float(split_pos_weight_max)
        self.teacher_force_split_train = bool(teacher_force_split_train)
        self.sparse_depth = int(sparse_depth)
        self.rounds_per_stage = int(rounds_per_stage)
        if self.rounds_per_stage < 0:
            raise ValueError(
                f'rounds_per_stage must be non-negative, got {rounds_per_stage}.'
            )
        self.stage488_type = str(stage488_type)
        self.stage488_conv_mode = str(stage488_conv_mode)
        self.stage244_type = str(stage244_type)
        if self.stage488_type != 'conv':
            raise ValueError(
                "The released decoder requires stage488_type='conv'.")
        if self.stage488_conv_mode != 'full3d':
            raise ValueError(
                "The released decoder requires stage488_conv_mode='full3d'.")
        if self.stage244_type != 'conv1d':
            raise ValueError(
                "The released decoder requires stage244_type='conv1d'.")
        conv1d_depth = self.rounds_per_stage if stage244_conv1d_depth is None else int(
            stage244_conv1d_depth)
        if conv1d_depth <= 0:
            raise ValueError(
                f'stage244_conv1d_depth must be positive, got {conv1d_depth}.')
        conv1d_dilations = [
            1 << min(index % 3, 2) for index in range(conv1d_depth)
        ] if stage244_conv1d_dilations is None else [
            int(value) for value in stage244_conv1d_dilations
        ]
        if len(conv1d_dilations) != conv1d_depth:
            raise ValueError(
                f'stage244_conv1d_dilations must have one entry per block: got {len(conv1d_dilations)} for depth {conv1d_depth}.'
            )
        self.stage244_conv1d_depth = conv1d_depth
        self.stage244_conv1d_kernel_size = int(stage244_conv1d_kernel_size)
        self.stage244_conv1d_mlp_ratio = float(
            mlp_ratio) if stage244_conv1d_mlp_ratio is None else float(
                stage244_conv1d_mlp_ratio)
        self.input_proj = nn.Linear(self.latent_channels, self.dim)
        self.pos_embed_488 = nn.Parameter(
            torch.zeros(1, self.latent_grid[0], self.latent_grid[1],
                        self.latent_grid[2], self.dim))
        self.blocks_488 = nn.ModuleList()
        self.blocks_244 = nn.ModuleList()
        for _ in range(self.rounds_per_stage):
            self.blocks_488.append(
                DenseGridConvBlock(self.dim,
                                   mlp_ratio=float(mlp_ratio),
                                   conv_mode=self.stage488_conv_mode))
        self.blocks_244.extend([
            GlobalMortonConv1dBlock(
                self.dim,
                kernel_size=self.stage244_conv1d_kernel_size,
                dilation=dilation,
                mlp_ratio=self.stage244_conv1d_mlp_ratio)
            for dilation in conv1d_dilations
        ])
        self.split_head = nn.Sequential(nn.LayerNorm(self.dim),
                                        nn.Linear(self.dim, 1))
        self.child_proj = nn.Linear(self.dim, self.dim * 8)
        self.child_octant_embed = nn.Parameter(torch.zeros(8, self.dim))
        self.register_buffer('child_offsets',
                             torch.tensor(
                                 [[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
                                  [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]],
                                 dtype=torch.long),
                             persistent=False)
        child_shape = tuple((int(value) * 2 for value in self.latent_grid))
        child_coords = torch.stack(torch.meshgrid(*(torch.arange(value)
                                                    for value in child_shape),
                                                  indexing='ij'),
                                   dim=-1).reshape(-1, 3)
        bits = max(1, (2 * max(child_shape) - 1).bit_length())
        self.register_buffer('child_morton_keys',
                             _morton3_key(child_coords,
                                          bits).view(child_shape),
                             persistent=False)
        self.leaf_proj_488 = nn.Linear(self.dim,
                                       self.canvas_channels * 4 * 4 * 4)
        self.leaf_proj_244 = nn.Linear(self.dim,
                                       self.canvas_channels * 2 * 2 * 2)
        self.head_pre = nn.Sequential(
            nn.Conv3d(self.canvas_channels,
                      self.canvas_channels,
                      kernel_size=3,
                      padding=1,
                      groups=self.canvas_channels), nn.SiLU(),
            nn.Conv3d(self.canvas_channels, int(head_channels), kernel_size=1),
            nn.SiLU())
        self.head_post = nn.Sequential(
            nn.Conv3d(int(head_channels),
                      int(head_channels),
                      kernel_size=3,
                      padding=1,
                      groups=int(head_channels)), nn.SiLU(),
            nn.Conv3d(int(head_channels), 3, kernel_size=3, padding=1))
        self._rgb_head_channels_last_3d = False
        self.direct_canvas_write = True
        self._compiled_rgb_head = None
        self.convert_model_to(dtype)
        self.split_target_patch_size = tuple(
            (int(value) for value in split_target_patch_size))
        if len(self.split_target_patch_size) != 3 or any(
            (value <= 0 for value in self.split_target_patch_size)):
            raise ValueError(
                f'split_target_patch_size must contain three positive integers, got {split_target_patch_size}.'
            )
        if any(
            (int(compression) % int(patch) != 0 for compression, patch in zip(
                self.latent_compression_thw, self.split_target_patch_size))):
            raise ValueError(
                f'split_target_patch_size must divide latent_compression_thw so 244 leaves map exactly to 488 parent cells; got patch={self.split_target_patch_size}, compression={self.latent_compression_thw}.'
            )
        self.split_target_depth = int(
            self.sparse_depth) if split_target_depth is None else int(
                split_target_depth)

    def configure_rgb_head_runtime(
        self,
        *,
        channels_last_3d: bool = False,
        compile_head: bool = False,
        compile_mode: str = "reduce-overhead",
    ) -> None:
        """Configure optional inference-only RGB head execution optimizations."""
        self._rgb_head_channels_last_3d = bool(channels_last_3d)
        self._compiled_rgb_head = None
        if compile_head:
            if not hasattr(torch, "compile"):
                raise RuntimeError(
                    "RGB head compilation requires torch.compile support.")
            self._compiled_rgb_head = torch.compile(
                self._run_rgb_head_impl,
                mode=str(compile_mode),
                dynamic=False,
            )

    def convert_model_to(self, dtype: str | torch.dtype) -> None:
        target = str_to_dtype(dtype) if isinstance(dtype, str) else dtype
        self.apply(lambda module: convert_module_to(module, target))
        self.pos_embed_488.data = self.pos_embed_488.data.to(target)
        self.child_octant_embed.data = self.child_octant_embed.data.to(target)

    def _zero_link_modules(self, x: torch.Tensor,
                           modules: Sequence[nn.Module]) -> torch.Tensor:
        zero = x.new_zeros(())
        for module in modules:
            for param in module.parameters():
                if param.requires_grad:
                    zero = zero + param.sum().to(dtype=x.dtype) * 0.0
        return x + zero

    def _split_target_488(
        self,
        sparse_input: SparseVideoModelInput | None,
        device: torch.device,
    ) -> torch.Tensor | None:
        if sparse_input is None:
            return None
        meta = sparse_input.meta
        if meta.coord_hwt_bounds is None:
            raise ValueError(
                "OctVideoSparseDecoder requires coord_hwt_bounds to align 244 "
                "leaves with their 488 parent cells.")

        bounds = meta.coord_hwt_bounds.long()
        # T bounds use frames; H/W bounds use finest-patch grid coordinates.
        patch_t, patch_h, patch_w = self.split_target_patch_size
        comp_t, comp_h, comp_w = self.latent_compression_thw
        t = torch.div(bounds[:, 0], int(comp_t), rounding_mode="floor")
        h = torch.div(bounds[:, 1] * int(patch_h),
                      int(comp_h),
                      rounding_mode="floor")
        w = torch.div(bounds[:, 2] * int(patch_w),
                      int(comp_w),
                      rounding_mode="floor")
        depth = meta.depth[:, 0].long()
        rows = (depth == int(
            self.split_target_depth)).nonzero(as_tuple=True)[0]
        batch_size = int(meta.batch_n_token.shape[0])
        target = torch.zeros(
            batch_size,
            self.latent_grid[0],
            self.latent_grid[1],
            self.latent_grid[2],
            dtype=torch.bool,
            device=device,
        )
        if rows.numel() == 0:
            return target

        batch = meta.batch_id[rows, 0].long().to(device=device)
        tt = t[rows].to(device=device)
        hh = h[rows].to(device=device)
        ww = w[rows].to(device=device)
        valid = ((batch >= 0)
                 & (batch < batch_size)
                 & (tt >= 0)
                 & (tt < self.latent_grid[0])
                 & (hh >= 0)
                 & (hh < self.latent_grid[1])
                 & (ww >= 0)
                 & (ww < self.latent_grid[2]))
        if bool(valid.any()):
            target[batch[valid], tt[valid], hh[valid], ww[valid]] = True
        return target

    def _split_loss(self, split_logits: torch.Tensor,
                    target: torch.Tensor | None) -> torch.Tensor | None:
        if target is None:
            return None
        target_f = target.to(dtype=torch.float32)
        pos = target_f.sum()
        neg = target_f.numel() - pos
        if float(pos.detach().item()) > 0.0:
            pos_weight = (neg /
                          pos).clamp(max=float(self.split_pos_weight_max))
        else:
            pos_weight = target_f.new_tensor(1.0)
        return F.binary_cross_entropy_with_logits(
            split_logits.float(),
            target_f,
            pos_weight=pos_weight,
        )

    def _project_488_to_canvas(self, x488: torch.Tensor,
                               split_mask: torch.Tensor) -> torch.Tensor:
        bsz, lt, lh, lw, _ = x488.shape
        patches = self.leaf_proj_488(x488.reshape(bsz * lt * lh * lw,
                                                  self.dim))
        patches = patches.view(bsz, lt, lh, lw, self.canvas_channels, 4, 4, 4)
        leaf_mask = (~split_mask).to(dtype=patches.dtype).view(
            bsz, lt, lh, lw, 1, 1, 1, 1)
        patches = patches * leaf_mask
        return (patches.permute(0, 4, 1, 5, 2, 6, 3,
                                7).contiguous().view(bsz, self.canvas_channels,
                                                     lt * 4, lh * 4, lw * 4))

    def _expand_children(
        self,
        x488: torch.Tensor,
        split_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        split_idx = split_mask.nonzero(as_tuple=False)
        if split_idx.numel() == 0:
            return (
                x488.new_zeros((0, self.dim)),
                torch.zeros((0, 4), dtype=torch.long, device=x488.device),
            )
        parent = x488[split_mask]
        child = self.child_proj(parent).view(parent.shape[0], 8, self.dim)
        child = child + self.child_octant_embed.to(
            dtype=child.dtype, device=child.device).view(1, 8, self.dim)
        child_spatial = split_idx[:, 1:].unsqueeze(
            1) * 2 + self.child_offsets.view(1, 8, 3)
        child_batch = split_idx[:, 0].view(-1, 1, 1).expand(-1, 8, 1)
        coords = torch.cat([child_batch, child_spatial], dim=2).reshape(-1, 4)
        return child.reshape(-1, self.dim), coords

    def _project_244_to_canvas(
        self,
        canvas: torch.Tensor,
        child_x: torch.Tensor,
        child_coords: torch.Tensor,
    ) -> torch.Tensor:
        direct = self.direct_canvas_write and not self.training and not torch.is_grad_enabled()
        if child_x.shape[0] == 0:
            if direct:
                return canvas
            canvas = self._zero_link_modules(
                canvas,
                [self.child_proj, self.blocks_244, self.leaf_proj_244],
            )
            return canvas + self.child_octant_embed.sum().to(
                dtype=canvas.dtype) * 0.0
        patches = self.leaf_proj_244(child_x).view(child_x.shape[0],
                                                   self.canvas_channels, 2, 2,
                                                   2)
        b = child_coords[:, 0].view(-1, 1).expand(-1, 8).reshape(-1)
        base = child_coords[:, 1:].view(-1, 1, 3) * 2
        pos = (base + self.child_offsets.view(1, 8, 3)).reshape(-1, 3)
        values = patches.permute(0, 2, 3, 4,
                                 1).reshape(-1, self.canvas_channels)
        if direct:
            canvas.permute(0, 2, 3, 4, 1)[b, pos[:, 0], pos[:, 1], pos[:, 2]] = values.to(canvas.dtype)
            return canvas
        canvas_bthwc = canvas.permute(0, 2, 3, 4, 1).contiguous()
        canvas_bthwc[b, pos[:, 0], pos[:, 1],
                     pos[:, 2]] = values.to(dtype=canvas_bthwc.dtype)
        return canvas_bthwc.permute(0, 4, 1, 2, 3).contiguous()

    def _sort_global_244_children(
        self,
        child_x: torch.Tensor,
        child_coords: torch.Tensor,
        batch_size: int,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Sort child tokens once; keep coordinates aligned for direct canvas write."""
        if child_x.shape[0] == 0:
            return []
        batch_ids = child_coords[:, 0].long()
        sorted_sequences = []
        for batch_index in range(int(batch_size)):
            rows = torch.nonzero(batch_ids == batch_index,
                                 as_tuple=False).flatten()
            if rows.numel() == 0:
                continue
            coords = child_coords[rows, 1:].long()
            keys = self.child_morton_keys[coords[:, 0], coords[:, 1],
                                          coords[:, 2]]
            sorted_rows = rows[torch.argsort(keys, stable=True)]
            sorted_sequences.append(
                (child_x[sorted_rows], child_coords[sorted_rows]))
        return sorted_sequences

    def _run_global_244_conv1d(
        self,
        sorted_sequences: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run Conv1d on sorted per-sample sequences without restoring order."""
        if not sorted_sequences:
            return (
                self.child_octant_embed.new_zeros((0, self.dim)),
                torch.zeros((0, 4),
                            dtype=torch.long,
                            device=self.child_octant_embed.device),
            )
        counts = [
            int(sequence.shape[0]) for sequence, _coords in sorted_sequences
        ]
        max_count = max(counts)
        padded = torch.nn.utils.rnn.pad_sequence(
            [sequence for sequence, _coords in sorted_sequences],
            batch_first=True,
        )
        valid_mask = (torch.arange(max_count,
                                   device=padded.device).view(1, 1, max_count)
                      < torch.tensor(counts,
                                     device=padded.device).view(-1, 1, 1))
        padded = padded.transpose(1, 2).contiguous()
        for block in self.blocks_244:
            padded = block(padded, valid_mask=valid_mask)
        padded = padded.transpose(1, 2)
        outputs = [padded[index, :count] for index, count in enumerate(counts)]
        coords = [
            sequence_coords for _sequence, sequence_coords in sorted_sequences
        ]
        return torch.cat(outputs, dim=0), torch.cat(coords, dim=0)

    def forward(self,
                z: torch.Tensor,
                *,
                sparse_input: SparseVideoModelInput | None = None,
                use_teacher_split: bool | None = None,
                return_aux: bool = False,
                profile_stages: bool = False):
        if z.ndim != 3:
            raise ValueError(
                f'z must be (B, N, C), got shape={tuple(z.shape)}.')
        expected_n = self.latent_grid[0] * self.latent_grid[
            1] * self.latent_grid[2]
        if z.shape[1] != expected_n:
            raise ValueError(
                f'Expected {expected_n} latent tokens for grid={self.latent_grid}, got {z.shape[1]}.'
            )
        if z.shape[2] != self.latent_channels:
            raise ValueError(
                f'Expected latent channel C={self.latent_channels}, got {z.shape[2]}.'
            )
        bsz, _, _ = z.shape
        lt, lh, lw = self.latent_grid
        timer = StageTimer(bool(profile_stages), z.device)
        self.last_stage_timings = {}
        x = timer.run(
            'latent_projection_position',
            lambda: self.input_proj(z).view(bsz, lt, lh, lw, self.dim) + self.
            pos_embed_488.to(device=z.device, dtype=z.dtype))
        x = timer.run('stage488', lambda: self._run_blocks_488(x))
        split_logits, target, split_loss, split_mask, canvas, child_x, child_coords = timer.run(
            'split_and_child_expand',
            lambda: self._split_and_expand(x, sparse_input, use_teacher_split))
        sorted_sequences = timer.run(
            'stage244_morton_gather',
            lambda: self._sort_global_244_children(child_x, child_coords, bsz))
        child_x, child_coords = timer.run(
            'stage244_conv1d_blocks',
            lambda: self._run_global_244_conv1d(sorted_sequences))
        canvas = timer.run(
            'canvas_244_write',
            lambda: self._project_244_to_canvas(canvas, child_x, child_coords))
        reconstruction = timer.run('rgb_head',
                                   lambda: self._run_rgb_head(canvas))
        self.last_stage_timings = timer.seconds
        if not return_aux:
            return reconstruction
        aux = {
            'split_loss_weight':
            reconstruction.new_tensor(float(self.split_loss_weight)),
            'split_488_pred_count':
            split_logits.new_tensor(
                float((torch.sigmoid(split_logits.float())
                       >= float(self.split_threshold)).sum().item())),
            'split_488_used_count':
            split_logits.new_tensor(float(split_mask.sum().item())),
            'child_244_count':
            split_logits.new_tensor(float(child_x.shape[0])),
            'canvas_channels':
            split_logits.new_tensor(float(self.canvas_channels))
        }
        if target is not None:
            aux['split_488_teacher_count'] = split_logits.new_tensor(
                float(target.sum().item()))
        if split_loss is not None:
            aux['split_loss'] = split_loss
        if return_aux:
            return (reconstruction, aux)
        return reconstruction

    def _run_blocks_488(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks_488:
            x = block(x)
        return x

    def _split_and_expand(self, x, sparse_input, use_teacher_split):
        split_logits = self.split_head(x).squeeze(-1)
        if use_teacher_split is None:
            use_teacher_split = bool(self.training
                                     and self.teacher_force_split_train)
        target = self._split_target_488(sparse_input, x.device) if self.training or use_teacher_split else None
        split_loss = self._split_loss(split_logits, target) if self.training else None
        if bool(use_teacher_split) and target is not None:
            split_mask = target
        else:
            split_mask = torch.sigmoid(split_logits.float()) >= float(
                self.split_threshold)
        canvas = self._project_488_to_canvas(x, split_mask)
        child_x, child_coords = self._expand_children(x, split_mask)
        return split_logits, target, split_loss, split_mask, canvas, child_x, child_coords

    def _run_rgb_head_impl(self, canvas: torch.Tensor) -> torch.Tensor:
        if self._rgb_head_channels_last_3d:
            canvas = canvas.contiguous(memory_format=torch.channels_last_3d)
        y = self.head_pre(canvas)
        y = F.interpolate(y, scale_factor=(1, 2, 2), mode="nearest")
        return self.head_post(y)

    def _run_rgb_head(self, canvas: torch.Tensor) -> torch.Tensor:
        if self._compiled_rgb_head is not None and canvas.is_cuda and not self.training and not torch.is_grad_enabled():
            return self._compiled_rgb_head(canvas)
        return self._run_rgb_head_impl(canvas)
