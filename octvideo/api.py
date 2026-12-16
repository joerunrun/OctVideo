"""Weight-free tensor API for normalized RGB video tiles."""
import torch

from VAE.inference import SparseInputBuilder
from .representations.topdown.grad12 import decode_rgb_grad12_patch


def build_rgb(video, thresholds=(0.7, 0.8, 1.0)):
    """Build leaves for ImageNet-normalized RGB tiles, shape [B,3,32,256,256]."""
    if video.ndim != 5 or video.shape[1:] != (3, 32, 256, 256):
        raise ValueError("Expected [B,3,32,256,256]; use octvideo-represent for arbitrary-size files.")
    build = SparseInputBuilder((2, 4, 4), 6, 3, thresholds,
                               dtype=torch.float16 if video.is_cuda else torch.float32,
                               build_parent_grid_map=False)
    return build(video)


def reconstruct_rgb(sparse):
    """Reconstruct normalized BCTHW RGB tiles from build_rgb output."""
    batch_size = sparse.meta.batch_n_token.shape[0]
    # Index tile blocks (not individual voxels) so each depth takes one scatter.
    out = sparse.tokens.new_empty((batch_size, 32, 256, 256, 3), dtype=torch.float32)
    bounds = sparse.meta.coord_hwt_bounds
    for d in range(3, 7):
        s = 1 << (6 - d)
        rows = sparse.meta.depth[:, 0] == d
        patches = sparse.tokens[rows].reshape(-1, 12, 2, 4, 4)
        if not patches.shape[0]:
            continue
        t, y, x = bounds[rows, :3].long().unbind(1)
        cells = out.view(batch_size, 16//s, 2*s, 64//s, 4*s, 64//s, 4*s, 3)
        cells.permute(0, 1, 3, 5, 7, 2, 4, 6)[sparse.meta.batch_id[rows, 0].long(), t//(2*s), y//s, x//s] = decode_rgb_grad12_patch(patches.float(), s)
    return out.permute(0, 4, 1, 2, 3)
