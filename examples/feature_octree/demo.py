"""RGB | MobileNet features | OctVideo feature reconstruction."""
import argparse
from itertools import islice
from pathlib import Path
from time import perf_counter

import cv2
import imageio.v2 as iio
import numpy as np
import torch
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from .tree import from_grid


def threshold_for_ratio(grid, ratio):
    """Calibrate on cached features; octree branching makes leaf counts discrete."""
    target = max(1, round(grid[0, 0].numel() * ratio))
    lo, hi = 0., grid.abs().amax().item() ** 2
    best = (float("inf"), hi)
    for _ in range(28):
        mid = (lo + hi) / 2
        n = from_grid(grid, mid).num_leaves
        best = min(best, (abs(n - target), mid))
        if best[0] <= max(3, target * .0005):
            break
        if n > target:
            lo = mid
        else:
            hi = mid
    return best[1]


def pca_pair(grid, recon):
    def rows(x):
        return x[0].permute(1, 2, 3, 0)
    source = rows(grid)
    mean = source.mean((0, 1, 2))
    flat = (source - mean).flatten(0, 2)
    _, vectors = torch.linalg.eigh(flat.T @ flat)
    axes = vectors[:, -3:].flip(1)
    low, high = torch.quantile(flat @ axes, flat.new_tensor([0.01, 0.99]), dim=0)
    def color(x):
        rgb = (((rows(x) - mean) @ axes - low) / (high-low).clamp_min(1e-8)).clamp(0, 1)
        return np.from_dlpack((rgb * 255).round().byte().cpu().contiguous())
    return color(grid), color(recon)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path, nargs="?", default=Path(__file__).with_name("media") / "dance-twirl-native.mp4")
    p.add_argument("--channels", type=int, choices=(24, 48), default=24)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--output", type=Path, default=Path("feature-octree.mp4"))
    budget = p.add_mutually_exclusive_group()
    budget.add_argument("--threshold", type=float, help="Maximum feature MSE; default: 10%% of mean channel variance")
    budget.add_argument("--leaf-ratio", type=float, help="Tune threshold to retain approximately this fraction of grid sites")
    p.add_argument("--edges", action="store_true", help="Outline leaves on the reconstructed features")
    args = p.parse_args()
    if args.leaf_ratio is not None and not 0 < args.leaf_ratio <= 1:
        p.error("--leaf-ratio must be in (0, 1]")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA requested but unavailable")
    def timestamp():
        if device == "cuda":
            torch.cuda.synchronize()
        return perf_counter()
    if args.output.resolve() == args.video.resolve():
        p.error("Input and output must differ")
    frames = []
    with iio.get_reader(str(args.video), "ffmpeg") as reader:
        fps = reader.get_meta_data()["fps"]
        for frame in islice(reader, 16):
            frames.append(frame)
    if not frames:
        p.error("No readable frames")

    stop, stride = {24: (4, 8), 48: (9, 16)}[args.channels]
    net = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT).features[:stop].eval().to(device)
    mean = torch.tensor([.485, .456, .406], device=device)[:, None, None]
    std = torch.tensor([.229, .224, .225], device=device)[:, None, None]
    start = timestamp()
    features = []
    for frame in frames:
        x = torch.from_dlpack(frame.copy()).permute(2, 0, 1).to(device, torch.float32) / 255
        features.append(net(((x - mean) / std)[None]))
    grid = torch.stack(features, dim=2)
    extracted = timestamp()
    threshold = args.threshold
    if args.leaf_ratio is not None:
        threshold = threshold_for_ratio(grid, args.leaf_ratio)
    elif threshold is None:
        threshold = 0.1 * grid.var((2, 3, 4), unbiased=False).mean().item()
    build_start = timestamp()
    tree = from_grid(grid, threshold)
    built = timestamp()
    recon = tree.to_grid()
    original, fitted = pca_pair(grid, recon)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    pw = min(640, w)
    pw += pw % 2
    ph = max(2, 2 * round(pw*h/w/2))
    with iio.get_writer(str(args.output), fps=fps, codec="libx264", macro_block_size=2) as writer:
        for t, frame in enumerate(frames):
            panels = [cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_AREA)] + [cv2.resize(colors[t].repeat(stride,0).repeat(stride,1)[:h,:w], (pw, ph), interpolation=cv2.INTER_NEAREST)
                                for colors in (original, fitted)]
            if args.edges:
                for s, corners, _ in tree.levels:
                    if s == 1:
                        continue
                    for _, _, y, x in corners[(corners[:, 1] <= t) & (t < corners[:, 1]+s)].tolist():
                        cv2.rectangle(panels[2], (stride*x*pw//w, stride*y*ph//h),
                                      (stride*(x+s)*pw//w-1, stride*(y+s)*ph//h-1), (245,245,245), 1)
            strip = np.concatenate(panels, axis=1)
            strip = cv2.copyMakeBorder(strip, 32, 0, 0, 0, cv2.BORDER_CONSTANT, value=(28,28,28))
            for i, label in enumerate((f"RGB {w}x{h}", f"MobileNet {args.channels}ch / PCA",
                                       f"OctVideo / {tree.num_leaves:,} leaves ({tree.num_leaves/grid[0,0].numel():.1%})")):
                cv2.putText(strip, label, (i*pw+10, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (240,240,240), 1, cv2.LINE_AA)
            writer.append_data(strip)
    print(f"{args.output}: {grid[0, 0].numel()} cells -> {tree.num_leaves} leaves; "
          f"threshold={threshold:.5g}, grid MSE={(grid-recon).square().mean():.5g}; "
          f"{device} extraction={extracted-start:.3f}s, build={built-build_start:.3f}s")


if __name__ == "__main__":
    main()
