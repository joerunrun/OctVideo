from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from octvideo.modules.attention import (
    AttentionMode, )
from octvideo.modules.dense_token_residual import DenseVoxelTokenEncoder
from octvideo.modules.norm import LayerNormFP32
from octvideo.modules.sparse_hierarchy import SparseVideoGraphDownsample
from octvideo.modules.transformer import SparseVideoTransformerBlock
from octvideo.modules.utils import convert_module_to
from octvideo.representations.sparse_video import (
    SparseVideo,
    SparseVideoInputMeta,
    SparseVideoModelInput,
)
from playground.models.mixed_precision import PrecisionConvertibleModel
from playground.trainers.utils import str_to_dtype


def _pool_tokens_by_batch(x: torch.Tensor,
                          meta: SparseVideoInputMeta) -> torch.Tensor:
    """Mean-pool tokens per batch instance using ``meta.batch_id`` and ``batch_n_token``."""
    bsz = int(meta.batch_n_token.shape[0])
    dim = x.shape[1]
    if x.shape[0] == 0:
        return x.new_zeros((bsz, dim))

    bid = meta.batch_id[:, 0].long()
    out = x.new_zeros((bsz, dim))
    out.index_add_(0, bid, x)
    counts = meta.batch_n_token[:, 0].to(device=x.device,
                                         dtype=x.dtype).clamp(min=1)
    return out / counts.unsqueeze(1)


class DepthEmbedding(nn.Module):
    """Small MLP that maps integer octree depth to a token-scale embedding."""

    def __init__(self, dim: int, max_depth: int = 16) -> None:
        super().__init__()
        if max_depth <= 0:
            raise ValueError(f"max_depth must be positive, got {max_depth}.")
        self.max_depth = int(max_depth)
        self.net = nn.Sequential(
            nn.Linear(1, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, depth: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        if depth.ndim != 2 or depth.shape[1] != 1:
            raise ValueError(
                f"meta.depth must be (N, 1), got shape={tuple(depth.shape)}.")
        d = depth.to(dtype=torch.float32)
        if d.numel() > 0:
            d_min = float(d.min().item())
            d_max = float(d.max().item())
            if d_min < 0 or d_max > self.max_depth:
                raise ValueError(
                    f"meta.depth must be in [0, {self.max_depth}], got min={d_min}, max={d_max}."
                )
        d = (d / float(self.max_depth)).to(dtype=dtype)
        return self.net(d)


def _resolve_per_layer_drop_path(depth: int,
                                 drop_path_rate: float) -> List[float]:
    rate = float(drop_path_rate)
    if not 0.0 <= rate < 1.0:
        raise ValueError(
            f"drop_path_rate must be in [0, 1), got {drop_path_rate}.")
    if depth == 1:
        return [rate]
    return [rate * i / float(depth - 1) for i in range(depth)]


def _resolve_stage_layout(
    depth: int,
    stage_depths: Sequence[int] | None,
    downsample_target_depths: Sequence[int] | None,
) -> tuple[List[int], List[int]]:
    if stage_depths is None:
        if downsample_target_depths is not None:
            raise ValueError(
                "downsample_target_depths requires stage_depths to define "
                "the intermediate stages.")
        return [int(depth)], []

    stages = [int(value) for value in stage_depths]
    if not stages or any(value <= 0 for value in stages):
        raise ValueError(
            f"stage_depths must contain positive integers, got {stage_depths!r}."
        )
    if sum(stages) != int(depth):
        raise ValueError(
            f"stage_depths must sum to depth={depth}, got {stages} with sum={sum(stages)}."
        )

    if downsample_target_depths is None:
        if len(stages) != 1:
            raise ValueError(
                "multi-stage SparseVideoViT requires one downsample target depth "
                "between each pair of stages.")
        return stages, []

    targets = [int(value) for value in downsample_target_depths]
    if len(targets) != len(stages) - 1:
        raise ValueError(
            "downsample_target_depths length must equal len(stage_depths) - 1, "
            f"got targets={targets}, stage_depths={stages}.")
    if any(value <= 0 for value in targets):
        raise ValueError(
            f"downsample_target_depths must contain positive integers, got {targets}."
        )
    return stages, targets


class SparseVideoQueryPool(nn.Module):
    """Single-query attention pooling over per-sample sparse-video tokens."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}.")
        self.dim = int(dim)
        self.query = nn.Parameter(torch.empty(1, dim))
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.scale = float(dim)**-0.5
        nn.init.normal_(self.query, std=0.02)

    def convert_query_to(self, dtype: torch.dtype) -> None:
        self.query.data = self.query.data.to(dtype)

    def forward(self, x: torch.Tensor,
                meta: SparseVideoInputMeta) -> torch.Tensor:
        bsz = int(meta.batch_n_token.shape[0])
        if bsz == 0:
            return x.new_zeros((0, self.dim))
        if x.shape[0] == 0:
            return x.new_zeros((bsz, self.dim))

        bid = meta.batch_id[:, 0].long()
        query = self.query.to(device=x.device, dtype=x.dtype).expand(bsz, -1)
        q = self.q_proj(query)
        k = self.k_proj(x)
        v = self.v_proj(x)

        pooled = []
        for b in range(bsz):
            mask = bid == b
            if not bool(mask.any()):
                pooled.append(x.new_zeros((self.dim, )))
                continue
            k_b = k[mask]
            v_b = v[mask]
            scores = (k_b.float() * q[b:b + 1].float()).sum(dim=1) * self.scale
            attn = torch.softmax(scores, dim=0).to(dtype=v_b.dtype)
            pooled.append((v_b * attn.unsqueeze(1)).sum(dim=0))
        return torch.stack(pooled, dim=0)


class SparseVideoViT(PrecisionConvertibleModel):
    """Patch-attention classifier with sibling pooling and query readout.

    Inputs are packed OctVideo leaf descriptors. Multi-stage layouts require
    hierarchical token metadata for parameter-free sibling pooling.
    Optional dense token residuals are pooled using the same leaf bounds.
    """

    def __init__(self,
                 in_features: int,
                 dim: int,
                 depth: int,
                 num_heads: int,
                 *,
                 num_classes: Optional[int] = None,
                 attn_chunk_size: int = 4,
                 embed_drop: float = 0.0,
                 mlp_ratio: float = 4.0,
                 attn_mode: AttentionMode = 'patch',
                 use_checkpoint: bool = False,
                 use_rope: bool = False,
                 rope_freq: Tuple[float, float] = (1.0, 10000.0),
                 qk_rms_norm: bool = False,
                 qkv_bias: bool = True,
                 attn_drop: float = 0.0,
                 proj_drop: float = 0.0,
                 drop_path_rate: float = 0.0,
                 ln_affine: bool = True,
                 use_depth_embed: bool = True,
                 max_depth_embed: int = 16,
                 pooling: str = 'mean',
                 stage_depths: Sequence[int] | None = None,
                 downsample_target_depths: Sequence[int] | None = None,
                 dense_token_encoder: dict | None = None,
                 dtype: torch.dtype | str = torch.float32) -> None:
        super().__init__()
        if depth <= 0:
            raise ValueError(f'depth must be positive, got {depth}.')
        if in_features <= 0 or dim <= 0:
            raise ValueError('in_features and dim must be positive.')
        if attn_mode != 'patch':
            raise ValueError(
                "The released classifier supports attn_mode='patch' only.")
        self.in_features = in_features
        self.dim = dim
        self.depth = depth
        self.num_classes = num_classes
        self.attn_mode = attn_mode
        self.stage_depths, self.downsample_target_depths = _resolve_stage_layout(
            depth, stage_depths, downsample_target_depths)
        if pooling not in {'mean', 'query'}:
            raise ValueError(
                f"pooling must be 'mean' or 'query', got {pooling!r}.")
        self.pooling = pooling
        self.dtype = dtype if isinstance(dtype,
                                         torch.dtype) else str_to_dtype(dtype)
        self.patch_embed = nn.Linear(in_features, dim)
        dense_cfg = dict(dense_token_encoder or {})
        dense_enabled = bool(dense_cfg.pop('enabled', False))
        if dense_enabled:
            start_epoch = int(dense_cfg.pop('start_epoch', -1))
            dense_out_dim = int(dense_cfg.pop('out_dim', dim))
            if dense_out_dim != int(dim):
                raise ValueError(
                    f'dense_token_encoder out_dim must equal model dim={dim}, got {dense_out_dim}.'
                )
            self.dense_token_encoder = DenseVoxelTokenEncoder(
                out_dim=dense_out_dim,
                patch_size=dense_cfg.pop('patch_size', (4, 8, 8)),
                sparse_depth=int(dense_cfg.pop('sparse_depth', 5)),
                hidden_channels=int(dense_cfg.pop('hidden_channels', 24)),
                num_layers=int(dense_cfg.pop('num_layers', 2)),
                stem_mode=str(dense_cfg.pop('stem_mode', 'conv')),
                conv_mode=str(dense_cfg.pop('conv_mode', 'separable')),
                pool_stats=dense_cfg.pop('pool_stats', ('mean', )),
                max_depth=int(dense_cfg.pop('max_depth', max_depth_embed)),
                residual_scale_init=float(
                    dense_cfg.pop('residual_scale_init', 1.0)),
                start_epoch=max(0, start_epoch))
            self.register_buffer('dense_token_activation_epoch',
                                 torch.tensor(start_epoch, dtype=torch.long),
                                 persistent=True)
            if dense_cfg:
                raise ValueError(
                    f'Unsupported dense_token_encoder keys: {sorted(dense_cfg)}'
                )
        else:
            self.dense_token_encoder = None
        self.depth_embed = DepthEmbedding(
            dim, max_depth=max_depth_embed) if use_depth_embed else None
        self.pos_drop = nn.Dropout(
            embed_drop) if embed_drop > 0 else nn.Identity()
        drop_path_rates = _resolve_per_layer_drop_path(depth, drop_path_rate)
        self.blocks = nn.ModuleList([
            SparseVideoTransformerBlock(channels=dim,
                                        patch_size=attn_chunk_size,
                                        num_heads=num_heads,
                                        mlp_ratio=mlp_ratio,
                                        attn_mode=attn_mode,
                                        use_checkpoint=use_checkpoint,
                                        use_rope=use_rope,
                                        rope_freq=rope_freq,
                                        qk_rms_norm=qk_rms_norm,
                                        qkv_bias=qkv_bias,
                                        attn_drop=attn_drop,
                                        proj_drop=proj_drop,
                                        ln_affine=ln_affine,
                                        drop_path=drop_path_rates[i])
            for i in range(depth)
        ])
        self.downsamples = nn.ModuleList([
            SparseVideoGraphDownsample(dim,
                                       dim,
                                       norm_type='none',
                                       act_type='none',
                                       target_depth=target_depth)
            for target_depth in self.downsample_target_depths
        ])
        self.norm = LayerNormFP32(dim, elementwise_affine=ln_affine, eps=1e-06)
        self.head: Optional[nn.Linear]
        if num_classes is not None:
            self.head = nn.Linear(dim, num_classes)
        else:
            self.head = None
        self.query_pool = SparseVideoQueryPool(
            dim) if pooling == 'query' and num_classes is not None else None
        self.last_stage_token_counts: List[int] = []
        self.convert_model_to(self.dtype)

    def convert_model_to(self, dtype: torch.dtype) -> None:
        self.dtype = dtype
        self.apply(lambda module: convert_module_to(module, dtype))
        if getattr(self, "query_pool", None) is not None:
            self.query_pool.convert_query_to(dtype)

    @staticmethod
    def _is_dense_residual_state_key(key: str) -> bool:
        return key == "dense_token_activation_epoch" or key.startswith(
            "dense_token_encoder.")

    def load_state_dict(self,
                        state_dict,
                        strict: bool = True,
                        assign: bool = False):
        if self.dense_token_encoder is not None:
            current = self.state_dict()
            missing = set(current) - set(state_dict)
            if missing and all(
                    self._is_dense_residual_state_key(key) for key in missing):
                merged = dict(current)
                merged.update(state_dict)
                state_dict = merged
        return super().load_state_dict(state_dict,
                                       strict=strict,
                                       assign=assign)

    @property
    def requires_dense_video(self) -> bool:
        return self.dense_token_encoder is not None

    def set_dense_token_activation_epoch(self, epoch: int) -> None:
        if self.dense_token_encoder is None:
            return
        epoch = int(epoch)
        if epoch < 0:
            raise ValueError(
                f"dense token activation epoch must be non-negative, got {epoch}."
            )
        self.dense_token_activation_epoch.fill_(epoch)
        self.dense_token_encoder.set_start_epoch(epoch)

    def set_current_epoch(self, epoch: int) -> None:
        if self.dense_token_encoder is None:
            return
        activation_epoch = int(self.dense_token_activation_epoch.item())
        if activation_epoch < 0:
            raise RuntimeError(
                "dense token residual activation epoch is not initialized; "
                "the classifier trainer must configure it before the first forward."
            )
        self.dense_token_encoder.set_start_epoch(activation_epoch)
        self.dense_token_encoder.set_current_epoch(int(epoch))

    def dense_token_residual_is_active(self) -> bool:
        return bool(self.dense_token_encoder is not None
                    and int(self.dense_token_activation_epoch.item()) >= 0
                    and self.dense_token_encoder.is_active())

    def forward_tokens(
        self,
        tokens: torch.Tensor,
        meta: SparseVideoInputMeta,
        *,
        video: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if tokens.ndim != 2:
            raise ValueError(
                f"tokens must be 2D, got shape={tuple(tokens.shape)}.")
        if tokens.shape[0] == 0 and tokens.shape[1] == 0:
            tokens = tokens.new_zeros((0, self.in_features))
        elif tokens.shape[1] != self.in_features:
            raise ValueError(
                f"tokens feature dim must equal in_features={self.in_features}, got {tokens.shape[1]}."
            )
        if self.downsamples and (meta.chunk_id is None
                                 or meta.local_shuffled_key is None
                                 or meta.token_order != "hierarchical"):
            raise ValueError(
                "SparseVideoViT intermediate downsampling requires hierarchical "
                "sparse-video metadata. Build inputs with token_order='hierarchical'."
            )

        p = next(self.parameters(), None)
        if p is not None:
            tokens = tokens.to(device=p.device, dtype=self.dtype)
            meta = meta.to(device=p.device)

        x = self.patch_embed(tokens)
        if self.dense_token_encoder is not None:
            if video is None:
                raise ValueError(
                    "SparseVideoViT dense_token_encoder requires the augmented dense video."
                )
            x = x + self.dense_token_encoder(video, meta).to(dtype=x.dtype)
        if self.depth_embed is not None:
            x = x + self.depth_embed(meta.depth, dtype=x.dtype)
        x = self.pos_drop(x)

        token_counts = []
        block_index = 0
        for stage_index, stage_depth in enumerate(self.stage_depths):
            token_counts.append(int(x.shape[0]))
            for _ in range(stage_depth):
                x = self.blocks[block_index](x, meta)
                block_index += 1
            if stage_index < len(self.downsamples):
                x, meta = self.downsamples[stage_index](x, meta)
        self.last_stage_token_counts = token_counts
        x = self.norm(x)
        if self.head is None:
            return x
        if self.pooling == "query":
            if self.query_pool is None:
                raise RuntimeError(
                    "query pooling requested but query_pool is not initialized."
                )
            pooled = self.query_pool(x, meta)
        else:
            pooled = _pool_tokens_by_batch(x, meta)
        return self.head(pooled)

    def forward(
        self,
        image: torch.Tensor | SparseVideoModelInput | SparseVideo,
        meta: Optional[SparseVideoInputMeta] = None,
        *,
        video: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if meta is not None:
            if not isinstance(image, torch.Tensor):
                raise TypeError(
                    "forward(tokens, meta) expects `tokens` to be a torch.Tensor."
                )
            return self.forward_tokens(image, meta, video=video)

        if isinstance(image, SparseVideoModelInput):
            return self.forward_tokens(image.tokens, image.meta, video=video)

        if isinstance(image, SparseVideo):
            model_input = image.build_model_input(token_order="hierarchical")
            return self.forward_tokens(model_input.tokens,
                                       model_input.meta,
                                       video=video)

        raise TypeError(
            "forward() expects either (tokens, meta), a SparseVideoModelInput, or a SparseVideo."
        )

    def forward_sparse(self, sparse: SparseVideo) -> torch.Tensor:
        return self.forward(sparse)
