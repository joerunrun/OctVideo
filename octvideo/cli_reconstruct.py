"""Reconstruct a local video with the K400 OctVideo VAE, without a dataset."""
import argparse
from pathlib import Path

import imageio.v2 as iio
import numpy as np
import torch

from VAE.pretrained import DEFAULT_WEIGHTS, load_vae
from VAE.inference import reconstruct_tiled
from VAE.clip_io import clips


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_WEIGHTS)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--tile-batch-size", type=int, help="Tiles per forward pass (default: 4 on CUDA, 1 on CPU)")
    args = p.parse_args()
    batch_size = args.tile_batch_size
    if batch_size is None:
        batch_size = 4 if torch.device(args.device).type == "cuda" else 1
    if batch_size < 1:
        p.error("--tile-batch-size must be positive")
    output = args.output or args.input.with_name(args.input.stem + "_reconstructed.mp4")
    if not args.input.is_file() or args.input.resolve() == output.resolve():
        p.error("Provide an existing input video and a different output path.")
    vae = load_vae(args.checkpoint, device=args.device)
    from VAE.losses import denormalize_imagenet_video

    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with iio.get_reader(str(args.input), "ffmpeg") as reader:
        meta = reader.get_meta_data()
        pixel_format = "yuv444p" if any(n % 2 for n in meta["size"]) else "yuv420p"
        with iio.get_writer(str(output), fps=meta["fps"], codec="libx264",
                            macro_block_size=1, pixelformat=pixel_format) as writer:
            for video, valid in clips(reader, args.device):
                reconstruction, _, _ = reconstruct_tiled(vae, video, tile_size=256, overlap=0, batch_size=batch_size)
                for t in range(valid):
                    rgb = denormalize_imagenet_video(reconstruction[:, :, t:t+1])[0, :, 0]
                    writer.append_data(np.from_dlpack(rgb.mul(255).round().byte().permute(1, 2, 0).contiguous().cpu()))
                count += valid
    if not count:
        raise ValueError("No readable video frames.")
    print(f"{output}: {count} frames")


if __name__ == "__main__":
    main()
