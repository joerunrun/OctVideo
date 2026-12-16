"""Build OctVideo tiles at native resolution and reconstruct without weights."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw
import imageio.v2 as iio
import numpy as np
import torch

from VAE.clip_io import clips
from VAE.inference import tile_batches
from VAE.losses import denormalize_imagenet_video
from octvideo.api import build_rgb, reconstruct_rgb


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("--output", type=Path, default=Path("octvideo-example"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--tile-batch-size", type=int)
    args = p.parse_args()
    gpu = torch.device(args.device).type == "cuda"
    batch_size = (4 if gpu else 1) if args.tile_batch_size is None else args.tile_batch_size
    if batch_size < 1 or args.video.resolve() == (args.output / "reconstruction.mp4").resolve():
        p.error("Provide a positive tile batch size and a separate output path")
    counts = torch.zeros(7, dtype=torch.long, device=args.device)
    tile_count = frames = 0
    args.output.mkdir(parents=True, exist_ok=True)
    with iio.get_reader(str(args.video), "ffmpeg") as reader:
        info = reader.get_meta_data()
        pix = "yuv444p" if any(n % 2 for n in info["size"]) else "yuv420p"
        with iio.get_writer(str(args.output / "reconstruction.mp4"), fps=info["fps"],
                            codec="libx264", macro_block_size=1, pixelformat=pix) as writer:
            for video, valid in clips(reader, args.device):
                h, w = video.shape[-2:]
                canvas = torch.empty_like(video)
                if not frames:
                    rgb = denormalize_imagenet_video(video[:, :, :1])[0, :, 0]
                    overlay = Image.fromarray(np.from_dlpack(rgb.mul(255).round().byte().permute(1, 2, 0).contiguous().cpu()))
                    draw = ImageDraw.Draw(overlay)
                for tiles, coords in tile_batches(video, 256, batch_size):
                    sparse = build_rgb(tiles)
                    pred = reconstruct_rgb(sparse)
                    depth = sparse.meta.depth[:, 0].long()
                    counts += depth.bincount(minlength=7)
                    tile_count += len(coords)
                    for item, (y, x) in zip(pred, coords):
                        canvas[..., y:y+256, x:x+256] = item[..., :min(256,h-y), :min(256,w-x)]
                    if not frames:
                        bounds = sparse.meta.coord_hwt_bounds
                        rows = bounds[:, 0] == 0
                        boxes = torch.cat((sparse.meta.batch_id[rows], bounds[rows]), dim=1).tolist()
                        for b, _, y0, x0, _, y1, x1 in boxes:
                            y, x = coords[b]
                            draw.rectangle((x+4*x0, y+4*y0, x+4*x1-1, y+4*y1-1), outline=(255,210,45))
                if not frames:
                    overlay.save(args.output / "partition.png")
                for t in range(valid):
                    rgb = denormalize_imagenet_video(canvas[:, :, t:t+1])[0, :, 0]
                    writer.append_data(np.from_dlpack(rgb.mul(255).round().byte().permute(1, 2, 0).contiguous().cpu()))
                frames += valid
    if not frames:
        raise ValueError("No readable frames")
    hist = counts.tolist()
    stats = dict(frames=frames, tiles=tile_count, dense_cells=65536*tile_count,
                 leaves=sum(hist), leaves_by_depth={d: hist[d] for d in range(3, 7)})
    (args.output / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(stats)


if __name__ == "__main__":
    main()
