"""Piecewise-affine octree on a dense B,C,T,H,W feature grid."""
from dataclasses import dataclass
import math

import torch


def _basis(size, ref):
    axis = torch.arange(size, device=ref.device)
    offsets = torch.cartesian_prod(axis, axis, axis)
    ones = ref.new_ones((len(offsets), 1))
    basis = (torch.cat((ones, offsets.to(ref.dtype) / (size - 1) - 0.5), 1)
             if size > 1 else ones)
    return offsets, basis


def _index(corners, offsets):
    t, h, w = (corners[:, None, 1:] + offsets).unbind(-1)
    return corners[:, :1], t, h, w


@dataclass
class FeatureTree:
    shape: tuple
    # side length, [batch,t,h,w] origins, [leaf,coefficient,channel] fits
    levels: list

    @property
    def num_leaves(self):
        return sum(len(corners) for _, corners, _ in self.levels)

    def to_grid(self):
        b, c, t, h, w = self.shape
        out = self.levels[0][2].new_empty((b, t, h, w, c))
        for size, corners, fits in self.levels:
            offsets, basis = _basis(size, fits)
            out[_index(corners, offsets)] = basis @ fits
        return out.permute(0, 4, 1, 2, 3)


@torch.no_grad()
def from_grid(features, threshold):
    """Fit full dyadic cubes; fringe cells are handled at smaller scales without padding.

    threshold is the maximum mean squared fit residual across positions and channels.
    Returns float32 coefficients (float64 for float64 input). No encoder dependency.
    """
    if features.ndim != 5 or not features.is_floating_point() or min(features.shape) < 1:
        raise ValueError("Expected a nonempty floating-point [B,C,T,H,W] grid")
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and nonnegative")
    b, _, t, h, w = features.shape
    grid = features.permute(0, 2, 3, 4, 1)
    if grid.dtype != torch.float64:
        grid = grid.float()
    if not grid.isfinite().all():
        raise ValueError("Nonfinite features")
    covered = torch.zeros((b, t, h, w), device=grid.device, dtype=torch.bool)
    levels = []
    for power in reversed(range(min(t, h, w).bit_length())):
        s = 1 << power
        free = ~covered[:, :t-s+1:s, :h-s+1:s, :w-s+1:s]
        corners = free.nonzero()
        if not len(corners):
            continue
        corners[:, 1:] *= s
        offsets, basis = _basis(s, grid)
        blocks = grid[_index(corners, offsets)]
        # Centered coordinates make the four least-squares basis columns orthogonal.
        if s == 1:
            fits = blocks
        else:
            fits = (basis.T / basis.square().sum(0)[:, None]) @ blocks
            keep = (basis @ fits - blocks).square().mean((1, 2)) <= threshold
            corners, fits = corners[keep], fits[keep]
        if len(corners):
            levels.append((s, corners, fits))
            covered[_index(corners, offsets)] = True
    return FeatureTree(tuple(features.shape), levels)
