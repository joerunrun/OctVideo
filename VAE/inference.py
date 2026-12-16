"""Inference orchestration on normalized, device-resident BCTHW videos.

No host synchronization, transfers, metrics or timing belong in this module.
"""
from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class SparseInputBuilder:
    patch_size: tuple
    depth: int
    full_depth: int
    error_threshold: object
    error_norm: str = "max"
    dtype: torch.dtype = torch.float16
    build_parent_grid_map: bool = True

    @torch.no_grad()
    def __call__(self, video, *, profile=None):
        from octvideo.representations.static_builder import build_static_topdown_rgb_grad12_model_input
        if video.ndim != 5 or video.shape[1] != 3 or not video.is_floating_point():
            raise ValueError("Expected normalized floating-point BCTHW RGB")
        context = torch.autocast("cuda", enabled=False) if video.is_cuda else nullcontext()
        with context:
            return build_static_topdown_rgb_grad12_model_input(
                list(video.to(dtype=self.dtype).unbind(0)),
                patch_size=self.patch_size, depth=self.depth, full_depth=self.full_depth,
                error_threshold=self.error_threshold, error_norm=self.error_norm,
                device=str(video.device),
                profile=profile, token_order="morton", build_parent_grid_map=self.build_parent_grid_map,
            )


def configure_inference_head(model, enabled=True):
    """Compile the fixed RGB head only on CUDA inference models; keep profiling opt-out."""
    if not isinstance(model, torch.nn.Module) or model.training:
        return
    decoder = getattr(model, "decoder", None)
    configure = getattr(decoder, "configure_rgb_head_runtime", None)
    if configure is None:
        return
    enabled = enabled and next(decoder.parameters()).is_cuda
    if enabled != (decoder._compiled_rgb_head is not None):
        configure(compile_head=enabled, channels_last_3d=False)


class VAEInference:
    def __init__(self, model, builder, dtype=torch.bfloat16):
        self.model, self.builder, self.dtype = model, builder, dtype
        configure_inference_head(model)

    def autocast(self, video):
        return (torch.autocast("cuda", dtype=self.dtype)
                if video.is_cuda and self.dtype not in (None, torch.float32) else nullcontext())

    @torch.no_grad()
    def begin(self, video):
        with self.autocast(video):
            return self.model.begin_encode_precompute(video)

    @torch.no_grad()
    def build(self, video):
        return self.builder(video)

    @torch.no_grad()
    def encode(self, video, sparse, *, precompute=None):
        with self.autocast(video):
            return self.model.encode(sparse, video=video, dense_precompute=precompute).mu

    @torch.no_grad()
    def decode(self, latent):
        with self.autocast(latent):
            return self.model.decode(latent, use_teacher_split=False, return_aux=False)

    def vae(self, video, sparse, *, precompute=None, encode_only=False):
        latent = self.encode(video, sparse, precompute=precompute)
        return latent if encode_only else (latent, self.decode(latent))

    @torch.no_grad()
    def __call__(self, video, *, encode_only=False):
        precompute = self.begin(video)
        sparse = self.build(video)
        return self.vae(video, sparse, precompute=precompute, encode_only=encode_only)


def tile_layout(video, size, overlap=0):
    if video.ndim != 5 or video.shape[0] != 1 or not 0 <= overlap < size:
        raise ValueError("Expected one BCTHW video and size > overlap >= 0")
    h, w = video.shape[-2:]
    def starts(length):
        return list(range(0, max(length - size, 0) + size - overlap,
                          size - overlap)) or [0]
    ys, xs = starts(h), starts(w)
    return [(y, x) for y in ys for x in xs], (ys[-1] + size, xs[-1] + size)


def tile_batches(video, size, batch_size, overlap=0):
    if batch_size < 1:
        raise ValueError("tile batch size must be positive")
    coords, (h, w) = tile_layout(video, size, overlap)
    source = video if (h, w) == video.shape[-2:] else F.pad(
        video, (0, w - video.shape[-1], 0, h - video.shape[-2], 0, 0), mode="replicate")
    for start in range(0, len(coords), batch_size):
        group = coords[start:start + batch_size]
        tiles = [source[..., y:y + size, x:x + size] for y, x in group]
        yield (tiles[0] if len(tiles) == 1 else torch.cat(tiles)), group


@torch.no_grad()
def reconstruct_tiled(runtime, video, *, tile_size=256, batch_size=4, overlap=0):
    """GPU input -> build + VAE + GPU stitching, including internal padding."""
    coords, (h, w) = tile_layout(video, tile_size, overlap)
    if batch_size < 1:
        raise ValueError("tile batch size must be positive")
    if video.shape[-2:] == (tile_size, tile_size):
        latent, reconstruction = runtime(video)
        if reconstruction.shape != video.shape:
            raise ValueError("Single-tile reconstruction must match the input shape")
        return reconstruction.float(), [list(latent.shape)], coords
    canvas = video.new_zeros((*video.shape[:-2], h, w), dtype=torch.float32)
    weights = video.new_zeros((1, 1, 1, h, w)) if overlap else None
    shapes = []
    for batch, group in tile_batches(video, tile_size, batch_size, overlap):
        latent, reconstruction = runtime(batch)
        if reconstruction.shape != batch.shape:
            raise ValueError(f"Reconstruction shape {reconstruction.shape} != input {batch.shape}")
        shapes.extend([[1, *latent.shape[1:]] for _ in group])
        for value, (y, x) in zip(reconstruction, group):
            if weights is None:
                canvas[..., y:y + tile_size, x:x + tile_size] = value
            else:
                canvas[..., y:y + tile_size, x:x + tile_size] += value
                weights[..., y:y + tile_size, x:x + tile_size] += 1
    if weights is not None:
        canvas.div_(weights.clamp_min_(1))
    return canvas[..., :video.shape[-2], :video.shape[-1]], shapes, coords
