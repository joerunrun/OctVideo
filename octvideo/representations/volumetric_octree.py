import torch
from collections import defaultdict
from typing import List, Literal, Optional, Tuple

from ocnn.octree import Octree
from ocnn.octree.shuffled_key import key2xyz

VideoFeatureMode = Literal["rgb_grad12"]


def _validate_video_feature_mode(feature_mode: str) -> VideoFeatureMode:
    if feature_mode != "rgb_grad12":
        raise ValueError(
            "The released representation requires feature_mode='rgb_grad12', "
            f"got {feature_mode!r}.")
    return feature_mode


class VolumetricOctree(Octree):
    """Octree with video / volumetric patch storage alongside ocnn topology.

    Standard ocnn ``features[d]`` rows align with ``nnum_nempty[d]`` only. Video
    patches for merged parents often sit on nodes with ``children[d][i] == -1``
    (ocnn ``split=0``); those are stored in ``video_patch`` / ``video_patch_mask``
    indexed by full ``keys[d]`` row (length ``nnum[d]``).
    """

    def __init__(self,
                 depth: int,
                 full_depth: int = 2,
                 batch_size: int = 1,
                 device="cpu",
                 **kwargs):
        super().__init__(depth=depth,
                         full_depth=full_depth,
                         batch_size=batch_size,
                         device=device,
                         **kwargs)
        self.video_patch: Optional[List[Optional[torch.Tensor]]] = None
        self.video_patch_error: Optional[List[Optional[torch.Tensor]]] = None
        self.video_patch_mask: Optional[List[Optional[
            torch.BoolTensor]]] = None
        self.video_feature_mode: VideoFeatureMode = "rgb_grad12"
        # t_valid: number of input video frames that are actually valid.
        # When input T is shorter than expected, populate_topdown_rgb_grad12 pads with zeros on time
        # and uses this value to avoid merging using padded regions.
        self.t_valid: Optional[int] = None
        # video_patch_mask_full: True only for nodes whose associated patch is fully within
        # [0, t_valid) along the time axis. Used by populate_topdown_rgb_grad12 to ignore padded areas
        # during merge error computation.
        self.video_patch_mask_full: Optional[List[Optional[
            torch.BoolTensor]]] = None
        # Leaf metadata cache (lazy): coordinates/depth for all leaves defined by
        # video_patch_mask across depths. Patch features are intentionally NOT cached.
        self._leaf_index: Optional[
            torch.LongTensor] = None  # (N,2): [depth,row_i]
        self._leaf_coord: Optional[
            torch.
            LongTensor] = None  # (N,3) finest-grid corner indices (T,H,W)
        self._leaf_depth: Optional[torch.LongTensor] = None  # (N,1)

    def reset(self):
        super().reset()
        self.video_patch = None
        self.video_patch_error = None
        self.video_patch_mask = None
        self.video_feature_mode = "rgb_grad12"
        self.t_valid = None
        self.video_patch_mask_full = None
        self._leaf_index = None
        self._leaf_coord = None
        self._leaf_depth = None

    def _invalidate_leaf_metadata_cache(self) -> None:
        self._leaf_index = None
        self._leaf_coord = None
        self._leaf_depth = None

    @staticmethod
    def _local_coords(span: int, *, device: torch.device,
                      dtype: torch.dtype) -> torch.Tensor:
        if span <= 0:
            raise ValueError(f"span must be positive, got {span}.")
        if span == 1:
            return torch.zeros(1, device=device, dtype=dtype)
        return torch.linspace(-0.5,
                              0.5,
                              steps=span,
                              device=device,
                              dtype=dtype)

    @classmethod
    def _decode_rgb_grad12_patch(cls, feat: torch.Tensor,
                                 span: int) -> torch.Tensor:
        """Decode RGB+gradient patch features to an RGB block at the requested span."""
        if feat.ndim != 5 or feat.shape[1] != 12:
            raise ValueError(
                f"expected (P, 12, pt, ph, pw), got {tuple(feat.shape)}.")
        base = feat[:, 0:3]
        grad_t = feat[:, 3:6]
        grad_h = feat[:, 6:9]
        grad_w = feat[:, 9:12]
        ct = cls._local_coords(span, device=feat.device, dtype=feat.dtype)
        ch = cls._local_coords(span, device=feat.device, dtype=feat.dtype)
        cw = cls._local_coords(span, device=feat.device, dtype=feat.dtype)

        rgb = (base[:, :, :, None, :, None, :, None] +
               grad_t[:, :, :, None, :, None, :, None] *
               ct.view(1, 1, 1, span, 1, 1, 1, 1) +
               grad_h[:, :, :, None, :, None, :, None] *
               ch.view(1, 1, 1, 1, 1, span, 1, 1) +
               grad_w[:, :, :, None, :, None, :, None] *
               cw.view(1, 1, 1, 1, 1, 1, 1, span))
        p_b, _, pt, _, ph, _, pw, _ = rgb.shape
        return rgb.contiguous().view(p_b, 3, pt * span, ph * span, pw * span)

    def _to_video_write_finest_vectorized(self, out: torch.Tensor,
                                          idx_t: torch.LongTensor, n: int,
                                          pt: int, ph: int, pw: int) -> None:
        """Fill all depth-``depth`` leaves via one grid view + advanced indexing."""
        if idx_t.numel() == 0:
            return
        dmax = self.depth
        c_ch = out.shape[0]
        patches = self.video_patch[dmax][idx_t]
        patches = self._decode_rgb_grad12_patch(patches, span=1)
        keys_sel = self.keys[dmax][idx_t]
        x, y, z, _ = key2xyz(keys_sel, dmax)
        v_grid = out.view(c_ch, n, pt, n, ph, n,
                          pw).permute(1, 3, 5, 0, 2, 4, 6)
        v_grid[x.long(), y.long(), z.long()] = patches.to(out.dtype)

    def _to_video_write_coarse_batched(self, out: torch.Tensor,
                                       coarse_by_depth: dict[int,
                                                             torch.LongTensor],
                                       pt: int, ph: int, pw: int) -> None:
        """Evaluate and write coarse leaf descriptors, grouped by depth."""
        if not coarse_by_depth:
            return
        for d in sorted(coarse_by_depth.keys(), reverse=True):
            idx_t = coarse_by_depth[d]
            span = 1 << self.depth - d
            patches = self.video_patch[d][idx_t]
            pu, phu, pwu = (span * pt, span * ph, span * pw)
            big = self._decode_rgb_grad12_patch(patches, span=span)
            keys_sel = self.keys[d][idx_t]
            xh, yh, zh, _ = key2xyz(keys_sel, d)
            x_idx = xh.long()
            y_idx = yh.long()
            z_idx = zh.long()
            grid = 1 << d
            c_ch = out.shape[0]
            v_grid = out.view(c_ch, grid, pu, grid, phu, grid,
                              pwu).permute(1, 3, 5, 0, 2, 4, 6)
            v_grid[x_idx, y_idx, z_idx] = big.to(out.dtype)

    def to_video(self,
                 patch_size: Tuple[int, int, int],
                 *,
                 dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Reconstruct dense RGB frames by evaluating the stored leaf descriptors."""
        if self.video_patch is None or self.video_patch_mask is None:
            raise ValueError(
                'Missing video_patch buffers; call populate_topdown_rgb_grad12 first.'
            )
        pt, ph, pw = (int(patch_size[0]), int(patch_size[1]),
                      int(patch_size[2]))
        if min(pt, ph, pw) <= 0:
            raise ValueError(f'patch_size must be positive, got {patch_size}.')
        dmax = self.depth
        vp = self.video_patch[dmax]
        if vp is None:
            raise ValueError('video_patch[depth] is not initialized.')
        c_ch, pt_s, ph_s, pw_s = (vp.shape[1], vp.shape[2], vp.shape[3],
                                  vp.shape[4])
        if c_ch != 12:
            raise ValueError(
                f'rgb_grad12 expects 12 stored channels, got {c_ch}.')
        if (pt, ph, pw) != (pt_s, ph_s, pw_s):
            raise ValueError(
                f'patch_size {(pt, ph, pw)} does not match stored patch shape {(pt_s, ph_s, pw_s)} on finest level.'
            )
        n = 1 << self.depth
        out_dtype = dtype if dtype is not None else vp.dtype
        out_channels = 3
        out = torch.zeros(out_channels,
                          n * pt,
                          n * ph,
                          n * pw,
                          device=self.device,
                          dtype=out_dtype)
        dmax = self.depth
        mask_finest = self.video_patch_mask[dmax]
        finest_idx = mask_finest.nonzero(as_tuple=True)[0]
        self._to_video_write_finest_vectorized(out, finest_idx, n, pt, ph, pw)
        coarse_by_depth: dict[int, torch.LongTensor] = {}
        for d in range(self.full_depth, dmax):
            mask_d = self.video_patch_mask[d]
            if mask_d is None or not mask_d.any():
                continue
            coarse_by_depth[d] = mask_d.nonzero(as_tuple=True)[0]
        self._to_video_write_coarse_batched(out, coarse_by_depth, pt, ph, pw)
        if self.t_valid is not None and self.t_valid < out.shape[1]:
            out = out[:, :self.t_valid]
        return out

    def gather_leaf_patch_features(
        self, ) -> Tuple[torch.Tensor, torch.LongTensor, torch.LongTensor]:
        """Concatenate all video-representation leaves into flat features and metadata.

        A *leaf* is any node with ``video_patch_mask[d][i]`` True (same as leaves used
        by :meth:`to_video`). Rows are ordered by increasing octree depth ``d`` (0 to
        ``self.depth``), then by node row index ``i``.

        **Coordinates** are integer **corner** indices of each leaf cell on the
        **finest** octree grid (depth ``self.depth``): for a leaf at depth ``d``
        with ``(x, y, z) = key2xyz(key, d)`` in ``[0, 2^d)``, the finest indices are
        ``(x << (D-d), y << (D-d), z << (D-d))`` with ``D = self.depth``. Axes follow
        :meth:`populate_topdown_rgb_grad12` (``x -> T``, ``y -> H``, ``z -> W``).

        Returns:
            features: ``(N, C * pt * ph * pw)`` with patches from ``video_patch[d]``
                flattened in channel-major then spatial order ``(pt, ph, pw)``.
            coord: ``(N, 3)`` int64 finest-grid corner indices ``(T, H, W)``.
            depth: ``(N, 1)`` int64, octree depth ``d`` per row.

        Raises:
            ValueError: If ``video_patch`` / ``video_patch_mask`` are missing.
        """
        if self.video_patch is None or self.video_patch_mask is None:
            raise ValueError(
                "Missing video_patch buffers; call populate_topdown_rgb_grad12 first."
            )

        leaf_index, coord, depth_t = self.gather_leaf_metadata()
        if leaf_index.numel() == 0:
            d0 = self.depth
            vp0 = self.video_patch[d0]
            if vp0 is None:
                c_flat = 0
            else:
                _, c_ch, pt, ph, pw = vp0.shape
                c_flat = int(c_ch * pt * ph * pw)
            z = torch.zeros(0, c_flat, device=self.device, dtype=torch.float32)
            return z, coord, depth_t

        feat_chunks: List[torch.Tensor] = []
        # leaf_index: (N,2) [depth,row]
        for d in range(self.depth + 1):
            sel = leaf_index[:, 0] == d
            if not bool(sel.any()):
                continue
            rows = leaf_index[sel, 1]
            vp = self.video_patch[d]
            if vp is None:
                continue
            patches = vp[rows]
            k = patches.shape[0]
            flat_dim = patches.shape[1] * patches.shape[2] * patches.shape[
                3] * patches.shape[4]
            feat_chunks.append(patches.reshape(k, flat_dim))

        if not feat_chunks:
            d0 = self.depth
            vp0 = self.video_patch[d0]
            if vp0 is None:
                c_flat = 0
            else:
                _, c_ch, pt, ph, pw = vp0.shape
                c_flat = int(c_ch * pt * ph * pw)
            z = torch.zeros(0, c_flat, device=self.device, dtype=torch.float32)
            return z, coord, depth_t

        features = torch.cat(feat_chunks, dim=0)
        return features, coord, depth_t

    def gather_leaf_patch_errors(self) -> torch.Tensor:
        """Return one stored fit-error scalar per sparse leaf in leaf order."""
        if self.video_patch is None or self.video_patch_mask is None:
            raise ValueError(
                "Missing video_patch buffers; call populate_topdown_rgb_grad12 first."
            )
        leaf_index, _, _ = self.gather_leaf_metadata()
        if leaf_index.numel() == 0:
            return torch.zeros(0, 1, device=self.device, dtype=torch.float32)

        err_chunks: List[torch.Tensor] = []
        for d in range(self.depth + 1):
            sel = leaf_index[:, 0] == d
            if not bool(sel.any()):
                continue
            rows = leaf_index[sel, 1]
            if self.video_patch_error is None or self.video_patch_error[
                    d] is None:
                err = torch.zeros(rows.numel(),
                                  1,
                                  device=self.device,
                                  dtype=torch.float32)
            else:
                err = self.video_patch_error[d][rows].view(-1, 1)
            err_chunks.append(err)
        if not err_chunks:
            return torch.zeros(0, 1, device=self.device, dtype=torch.float32)
        return torch.cat(err_chunks, dim=0)

    def gather_leaf_metadata(
        self, ) -> Tuple[torch.LongTensor, torch.LongTensor, torch.LongTensor]:
        """Return cached leaf metadata (index, coord, depth) for all sparse leaves.

        A *leaf* is any node with ``video_patch_mask[d][i]`` True. This method caches:
        - leaf_index: ``(N, 2)`` long tensor storing ``[depth, row_index]``
        - coord: ``(N, 3)`` long tensor of finest-grid corner indices (T, H, W)
        - depth: ``(N, 1)`` long tensor of octree depths

        Patch features are intentionally not cached.
        """
        if self.video_patch is None or self.video_patch_mask is None:
            raise ValueError(
                "Missing video_patch buffers; call populate_topdown_rgb_grad12 first."
            )
        if self._leaf_index is not None and self._leaf_coord is not None and self._leaf_depth is not None:
            return self._leaf_index, self._leaf_coord, self._leaf_depth

        idx_chunks: List[torch.LongTensor] = []
        coord_chunks: List[torch.LongTensor] = []
        depth_chunks: List[torch.LongTensor] = []

        for d in range(self.depth + 1):
            mask = self.video_patch_mask[d]
            vp = self.video_patch[d]
            if mask is None or vp is None or not mask.any():
                continue
            idx = mask.nonzero(as_tuple=True)[0]
            k = int(idx.numel())
            if k == 0:
                continue
            dd = torch.full((k, 1), d, dtype=torch.long, device=self.device)
            idx_chunks.append(torch.cat([dd, idx.view(k, 1)], dim=1))

            keys_sel = self.keys[d][idx]
            xh, yh, zh, _ = key2xyz(keys_sel, d)
            d_max = int(self.depth)
            shift = d_max - int(d)
            scale = 1 << shift
            ix = xh.long() * scale
            iy = yh.long() * scale
            iz = zh.long() * scale
            coord = torch.stack([ix, iy, iz], dim=-1)
            coord_chunks.append(coord)
            depth_chunks.append(dd.to(dtype=torch.long))

        if not idx_chunks:
            z_idx = torch.zeros(0, 2, dtype=torch.long, device=self.device)
            z_coord = torch.zeros(0, 3, dtype=torch.long, device=self.device)
            z_dep = torch.zeros(0, 1, dtype=torch.long, device=self.device)
            self._leaf_index, self._leaf_coord, self._leaf_depth = z_idx, z_coord, z_dep
            return z_idx, z_coord, z_dep

        leaf_index = torch.cat(idx_chunks, dim=0)
        coord = torch.cat(coord_chunks, dim=0)
        depth_t = torch.cat(depth_chunks, dim=0)

        self._leaf_index = leaf_index
        self._leaf_coord = coord
        self._leaf_depth = depth_t
        return leaf_index, coord, depth_t

    def __repr__(self) -> str:
        info = [
            f"{self.__class__.__name__}(",
            f"  depth={self.depth},",
            f"  full_depth={self.full_depth},",
            f"  batch_size={self.batch_size},",
            f"  device={self.device},",
            f"  video_feature_mode={self.video_feature_mode!r},",
        ]
        # Show nnum and number of octants at each level as a summary
        if hasattr(self, "nnum"):
            nnum_str = ', '.join(
                str(self.nnum[d].item()) for d in range(self.depth + 1))
            info.append(f"  nnum: [{nnum_str}]")
        if hasattr(self, 'key'):
            key_str = '\n'.join(f'    {d}: {self.keys[d]}'
                                for d in range(self.depth + 1))
            info.append(f"  keys: [\n{key_str}\n  ]")
        info.append(")")
        return "\n".join(info)
