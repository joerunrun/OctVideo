from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn

from octvideo.representations.sparse_video import SparseVideoModelInput
from VAE.decoder import OctVideoSparseDecoder
from VAE.losses import gaussian_kl_loss

from .encoder import OctVideoEncoder, OctVideoEncoderPrecompute
from .resampler import OctVideoEncoderOutput
from .config import (
    DEFAULT_LATENT_COMPRESSION_THW,
    DEFAULT_OUTPUT_THW,
    DEFAULT_SPARSE_DEPTH,
    DEFAULT_SPARSE_PATCH_SIZE,
    DEFAULT_TOKEN_DIM,
)


@dataclass
class OctVideoVAEOutput:
    reconstruction: torch.Tensor
    hidden: torch.Tensor
    mu: torch.Tensor
    logvar: torch.Tensor
    z: torch.Tensor
    cls_logits: None
    kl_loss: torch.Tensor
    decoder_aux: dict[str, Any] | None = None


class OctVideoVAE(nn.Module):
    """Morton Conv1D/copy-pool VAE with an aligned sparse decoder."""

    def __init__(
        self,
        *,
        output_thw: Sequence[int] = DEFAULT_OUTPUT_THW,
        latent_compression_thw: Sequence[int] = DEFAULT_LATENT_COMPRESSION_THW,
        sparse_patch_size: Sequence[int] = DEFAULT_SPARSE_PATCH_SIZE,
        sparse_depth: int = DEFAULT_SPARSE_DEPTH,
        token_dim: int = DEFAULT_TOKEN_DIM,
        dim: int = 128,
        latent_channels: int = 16,
        relative_position_hidden_dim: int = 64,
        validate_resampling: bool = False,
        encoder_type: str = "conv1d",
        conv1d_dim: int = 512,
        conv1d_depth: int = 8,
        conv1d_kernel_size: int = 7,
        conv1d_mlp_ratio: float = 4.0,
        conv1d_dilations: Sequence[int] | None = None,
        conv1d_order: str = "morton",
        resample_mode: str = "copy_pool",
        latent_grid_depth: int = 1,
        latent_grid_kernel_size: int = 3,
        latent_grid_mlp_ratio: float = 1.0,
        dense_token_encoder: dict[str, Any] | None = None,
        dense_latent_residual: dict[str, Any] | None = None,
        parallel_dense_latent_residual: bool = False,
        latent_source: str = "fused",
        decoder_type: str = "sparse",
        sparse_decoder: dict[str, Any] | None = None,
        dtype: str | torch.dtype = "float32",
        **unused_kwargs,
    ) -> None:
        super().__init__()
        if unused_kwargs:
            keys = ", ".join(sorted(unused_kwargs))
            raise TypeError(f"Unsupported OctVideoVAE args: {keys}")
        encoder_type = str(encoder_type).lower()
        if encoder_type == "conv1d":
            self.encoder = OctVideoEncoder(
                output_thw=output_thw,
                latent_compression_thw=latent_compression_thw,
                sparse_patch_size=sparse_patch_size,
                sparse_depth=int(sparse_depth),
                in_features=int(token_dim),
                conv1d_dim=int(conv1d_dim),
                conv1d_depth=int(conv1d_depth),
                conv1d_kernel_size=int(conv1d_kernel_size),
                conv1d_mlp_ratio=float(conv1d_mlp_ratio),
                conv1d_dilations=conv1d_dilations,
                conv1d_order=str(conv1d_order),
                resample_mode=str(resample_mode),
                latent_grid_depth=int(latent_grid_depth),
                latent_grid_kernel_size=int(latent_grid_kernel_size),
                latent_grid_mlp_ratio=float(latent_grid_mlp_ratio),
                dense_token_encoder=dense_token_encoder,
                dense_latent_residual=dense_latent_residual,
                parallel_dense_latent_residual=bool(parallel_dense_latent_residual),
                latent_source=str(latent_source),
                dim=int(dim),
                latent_channels=int(latent_channels),
                relative_position_hidden_dim=int(relative_position_hidden_dim),
                validate_resampling=bool(validate_resampling),
            )
        else:
            raise ValueError(
                "unsupported encoder_type={!r}; the maintained model requires 'conv1d'.".format(
                    encoder_type
                )
            )
        self.decoder_type = str(decoder_type).lower()
        if self.decoder_type == "sparse":
            decoder_args = dict(sparse_decoder or {})
            decoder_args.setdefault("sparse_depth", int(sparse_depth))
            decoder_args.setdefault("split_target_depth", int(sparse_depth))
            decoder_args.setdefault("split_target_patch_size", tuple(int(value) for value in sparse_patch_size))
            self.decoder = OctVideoSparseDecoder(
                output_thw=tuple(int(value) for value in output_thw),
                latent_compression_thw=tuple(int(value) for value in latent_compression_thw),
                latent_channels=int(latent_channels),
                dtype=dtype,
                **decoder_args,
            )
        else:
            raise ValueError(
                f"unsupported decoder_type={decoder_type!r}; the released decoder is 'sparse'."
            )

    def convert_model_to(self, dtype: str | torch.dtype) -> None:
        if isinstance(dtype, str):
            dtype = {
                "fp32": torch.float32,
                "float32": torch.float32,
                "fp16": torch.float16,
                "float16": torch.float16,
                "bf16": torch.bfloat16,
                "bfloat16": torch.bfloat16,
            }[dtype]
        self.to(dtype=dtype)

    def set_current_epoch(self, epoch: int) -> None:
        setter = getattr(self.encoder, "set_current_epoch", None)
        if setter is not None:
            setter(int(epoch))

    def get_last_layer(self) -> torch.Tensor:
        """Return the final RGB projection weight."""
        return self.decoder.head_post[-1].weight

    def encode(
        self,
        sparse_input: SparseVideoModelInput,
        video: torch.Tensor | None = None,
        dense_precompute: OctVideoEncoderPrecompute | None = None,
    ) -> OctVideoEncoderOutput:
        return self.encoder(
            sparse_input,
            video=video,
            dense_precompute=dense_precompute,
        )

    def begin_encode_precompute(
        self,
        video: torch.Tensor,
    ) -> OctVideoEncoderPrecompute | None:
        return self.encoder.begin_dense_precompute(video)

    def decode(
        self,
        z: torch.Tensor,
        *,
        sparse_input: SparseVideoModelInput | None = None,
        use_teacher_split: bool | None = None,
        return_aux: bool = False,
        profile_stages: bool = False,
    ):
        return self.decoder(
            z,
            sparse_input=sparse_input,
            use_teacher_split=use_teacher_split,
            return_aux=return_aux,
            profile_stages=profile_stages,
        )

    def forward(
        self,
        _video: torch.Tensor,
        sparse_input: SparseVideoModelInput,
        memory_profile_stage=None,
        use_teacher_split: bool | None = None,
        dense_precompute: OctVideoEncoderPrecompute | None = None,
    ) -> OctVideoVAEOutput:
        encoded = self.encode(
            sparse_input,
            video=_video,
            dense_precompute=dense_precompute,
        )
        if memory_profile_stage is not None:
            memory_profile_stage("after_local_244_encoder")
        reconstruction, decoder_aux = self.decode(
            encoded.z,
            sparse_input=sparse_input,
            use_teacher_split=use_teacher_split,
            return_aux=True,
        )
        if memory_profile_stage is not None:
            memory_profile_stage("after_decoder")
        return OctVideoVAEOutput(
            reconstruction=reconstruction,
            hidden=encoded.hidden,
            mu=encoded.mu,
            logvar=encoded.logvar,
            z=encoded.z,
            cls_logits=None,
            kl_loss=gaussian_kl_loss(encoded.mu, encoded.logvar),
            decoder_aux=decoder_aux,
        )
