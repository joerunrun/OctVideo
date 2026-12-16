"""Fused all-level fits, leaf packing and direct copy-pool routing."""
import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    @triton.jit
    def _fit(rgb, features, cell_errors, OFFSET: tl.constexpr, T: tl.constexpr, H: tl.constexpr,
             W: tl.constexpr, PT: tl.constexpr, PH: tl.constexpr, PW: tl.constexpr,
             S: tl.constexpr, DENOM: tl.constexpr, MSE: tl.constexpr, BLOCK: tl.constexpr):
        program = tl.program_id(0)
        cells: tl.constexpr = PT * PH * PW
        node, cell = program // cells, program % cells
        gh: tl.constexpr = H // (PH * S)
        gw: tl.constexpr = W // (PW * S)
        c = tl.arange(0, 4)[:, None]
        i = tl.arange(0, BLOCK)[None, :]
        dt, dh, dw = i // (S * S), (i // S) % S, i % S
        t = node // (gh * gw) * PT * S + cell // (PH * PW) * S + dt
        h = (node // gw) % gh * PH * S + (cell // PW) % PH * S + dh
        w = node % gw * PW * S + cell % PW * S + dw
        valid = (c < 3) & (i < S * S * S)
        value = tl.load(rgb + ((c * T + t) * H + h) * W + w, valid, other=0).to(tl.float32)
        ct, ch, cw = dt / (S - 1) - 0.5, dh / (S - 1) - 0.5, dw / (S - 1) - 0.5
        base = tl.sum(value, 1) / (S * S * S)
        gt = tl.sum(tl.where(valid, value * ct, 0), 1) / DENOM
        g_h = tl.sum(tl.where(valid, value * ch, 0), 1) / DENOM
        g_w = tl.sum(tl.where(valid, value * cw, 0), 1) / DENOM
        residual = value - (base[:, None] + gt[:, None] * ct + g_h[:, None] * ch + g_w[:, None] * cw)
        if MSE:
            error = tl.sum(tl.sum(tl.where(valid, residual * residual, 0), 1), 0) / (3 * S * S * S)
        else:
            error = tl.max(tl.max(tl.where(valid, tl.abs(residual), 0), 1), 0)
        tl.store(cell_errors + (OFFSET + node) * cells + cell, error)
        channel = tl.arange(0, 4)
        address = (OFFSET + node) * 12 * cells + channel * cells + cell
        tl.store(features + address, base, channel < 3)
        tl.store(features + address + 3 * cells, gt, channel < 3)
        tl.store(features + address + 6 * cells, g_h, channel < 3)
        tl.store(features + address + 9 * cells, g_w, channel < 3)

    @triton.jit
    def _leaves(errors, ancestors, depths, inverse, leaf, split_parent,
                N: tl.constexpr, LEVELS: tl.constexpr, FULL: tl.constexpr,
                DEPTH: tl.constexpr, PARENT_OFFSET: tl.constexpr, THRESHOLDS: tl.constexpr, BLOCK: tl.constexpr):
        node = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        d = tl.load(depths + node, node < N, other=DEPTH)
        reached = node < N
        own_split = tl.full((BLOCK,), False, tl.int1)
        for k in tl.static_range(LEVELS):
            ancestor = tl.load(ancestors + node * LEVELS + k, (node < N) & (d >= FULL + k), other=0)
            error = tl.load(errors + ancestor, (node < N) & (d >= FULL + k), other=0)
            split = ~(error <= THRESHOLDS[k])
            reached &= (d <= FULL + k) | split
            own_split |= (d == FULL + k) & split
        position = tl.load(inverse + node, node < N, other=0)
        tl.store(leaf + position, (reached & ~own_split).to(tl.int32), node < N)
        tl.store(split_parent + node - PARENT_OFFSET, (reached & own_split).to(tl.int32),
                 (node < N) & (d == DEPTH - 1))

    @triton.jit
    def _compact(leaf, prefix, permutation, selected, N: tl.constexpr, BLOCK: tl.constexpr):
        position = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = (position < N) & (tl.load(leaf + position, position < N, other=0) != 0)
        row = tl.load(prefix + position, valid, other=0)
        node = tl.load(permutation + position, valid, other=0)
        tl.store(selected + row, node, valid)

    @triton.jit
    def _pack(rgb, features, selected, starts, depths, tokens, coords, bounds, out_depth,
              T: tl.constexpr, H: tl.constexpr, W: tl.constexpr, PT: tl.constexpr,
              PH: tl.constexpr, PW: tl.constexpr, DEPTH: tl.constexpr, FRAMES: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        node = tl.load(selected + row)
        d = tl.load(depths + node)
        t0, h0, w0 = tl.load(starts + node * 3), tl.load(starts + node * 3 + 1), tl.load(starts + node * 3 + 2)
        f = tl.arange(0, BLOCK)
        cells: tl.constexpr = PT * PH * PW
        valid = f < 12 * cells
        if d < DEPTH:
            value = tl.load(features + node * 12 * cells + f, valid, other=0).to(tl.float32)
        else:
            component, cell = f // cells, f % cells
            c = component % 3
            t = t0 * PT + cell // (PH * PW)
            h = h0 * PH + (cell // PW) % PH
            w = w0 * PW + cell % PW
            direction = component // 3
            batch_start = (t // FRAMES) * FRAMES
            tm = tl.where(direction == 1, tl.maximum(t - 1, batch_start), t)
            tp = tl.where(direction == 1, tl.minimum(t + 1, batch_start + FRAMES - 1), t)
            hm = tl.where(direction == 2, tl.maximum(h - 1, 0), h)
            hp = tl.where(direction == 2, tl.minimum(h + 1, H - 1), h)
            wm = tl.where(direction == 3, tl.maximum(w - 1, 0), w)
            wp = tl.where(direction == 3, tl.minimum(w + 1, W - 1), w)
            low = tl.load(rgb + ((c * T + tm) * H + hm) * W + wm, valid, other=0).to(tl.float32)
            high = tl.load(rgb + ((c * T + tp) * H + hp) * W + wp, valid, other=0).to(tl.float32)
            interior = tl.where(direction == 1, (t > batch_start) & (t < batch_start + FRAMES - 1),
                                tl.where(direction == 2, (h > 0) & (h < H - 1), (w > 0) & (w < W - 1)))
            value = tl.where(direction == 0, low, (high - low) * tl.where(interior, 0.5, 1.0))
        tl.store(tokens + row * 12 * cells + f, value, valid)
        span = 1 << (DEPTH - d)
        tl.store(coords + row * 3, t0 * PT)
        tl.store(coords + row * 3 + 1, h0)
        tl.store(coords + row * 3 + 2, w0)
        tl.store(bounds + row * 6, t0 * PT)
        tl.store(bounds + row * 6 + 1, h0)
        tl.store(bounds + row * 6 + 2, w0)
        tl.store(bounds + row * 6 + 3, (t0 + span) * PT)
        tl.store(bounds + row * 6 + 4, h0 + span)
        tl.store(bounds + row * 6 + 5, w0 + span)
        tl.store(out_depth + row, d)

    @triton.jit
    def _route(ancestors, inverse, leaf, prefix, split_flags, split_prefix, owner, split_ids,
               children, P: tl.constexpr, OFFSET: tl.constexpr, FINE_OFFSET: tl.constexpr,
               GH: tl.constexpr, GW: tl.constexpr, LEVELS: tl.constexpr, BLOCK: tl.constexpr):
        parent = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        owner_row = tl.full((BLOCK,), -1, tl.int32)
        for k in tl.static_range(LEVELS):
            node = tl.load(ancestors + (OFFSET + parent) * LEVELS + k, parent < P, other=0)
            position = tl.load(inverse + node, parent < P, other=0)
            is_leaf = tl.load(leaf + position, parent < P, other=0) != 0
            row = tl.load(prefix + position, parent < P, other=-1)
            owner_row = tl.where(is_leaf, row, owner_row)
        tl.store(owner + parent, owner_row, parent < P)
        split = (parent < P) & (tl.load(split_flags + parent, parent < P, other=0) != 0)
        row = tl.load(split_prefix + parent, split, other=0)
        tl.store(split_ids + row, parent, split)
        octant = tl.arange(0, 8)[None, :]
        t = (parent // (GH * GW))[:, None] * 2 + octant // 4
        h = ((parent // GW) % GH)[:, None] * 2 + (octant // 2) % 2
        w = (parent % GW)[:, None] * 2 + octant % 2
        node = FINE_OFFSET + (t * (GH * 2) + h) * (GW * 2) + w
        position = tl.load(inverse + node, split[:, None], other=0)
        child_row = tl.load(prefix + position, split[:, None], other=0)
        tl.store(children + row[:, None] * 8 + octant, child_row, split[:, None])


def build_cuda(video, layout, patch, depth, full_depth, thresholds, error_norm, routing):
    if triton is None:
        raise ImportError("morton_static CUDA construction requires Triton.")
    from ..sparse_video import SparseVideoInputMeta, SparseVideoModelInput, SparseVideoParentGridMap
    t, h, w = video.shape[1:]
    pt, ph, pw = patch
    cells = pt * ph * pw
    coarse_count = layout["offsets"][-1]
    features = video.new_empty((coarse_count, 12 * cells))
    cell_errors = torch.empty((coarse_count, cells), device=video.device, dtype=torch.float32)
    for k, grid in enumerate(layout["grids"][:-1]):
        span = 1 << (depth - full_depth - k)
        denom = sum((i / (span - 1) - 0.5) ** 2 for i in range(span)) * span**2
        count = grid[0] * grid[1] * grid[2]
        _fit[(count * cells,)](video, features, cell_errors, layout["offsets"][k], t, h, w,
                               pt, ph, pw, span, denom, error_norm == "mse",
                               triton.next_power_of_2(span**3))
    errors = cell_errors.mean(1) if error_norm == "mse" else cell_errors.amax(1)
    leaf = torch.empty(layout["count"], device=video.device, dtype=torch.int32)
    parent_count = coarse_count - layout["offsets"][-2]
    split_flags = torch.empty(parent_count, device=video.device, dtype=torch.int32)
    _leaves[(triton.cdiv(layout["count"], 256),)](
        errors, layout["ancestors"], layout["depths"],
        layout["inverse"], leaf, split_flags, layout["count"], depth - full_depth,
        full_depth, depth, layout["offsets"][-2], tuple(thresholds), 256)
    prefix = leaf.cumsum(0, dtype=torch.int32) - 1
    split_prefix = split_flags.cumsum(0, dtype=torch.int32) - 1
    extents = (layout["origins_sorted"] * leaf[:, None]).amax(0) + 1
    # The only data-dependent host read: exact output sizes and legacy extents.
    count, split_count, st, sh, sw = torch.cat([prefix[-1:] + 1, split_prefix[-1:] + 1, extents]).cpu().tolist()
    selected = torch.empty(count, device=video.device, dtype=torch.int32)
    _compact[(triton.cdiv(layout["count"], 256),)](leaf, prefix, layout["permutation"], selected, layout["count"], 256)
    tokens = video.new_empty((count, 12 * cells))
    coords = torch.empty((count, 3), device=video.device, dtype=torch.long)
    bounds = torch.empty((count, 6), device=video.device, dtype=torch.long)
    depths = torch.empty((count, 1), device=video.device, dtype=torch.long)
    _pack[(count,)](video, features, selected, layout["starts"], layout["depths"], tokens,
                     coords, bounds, depths, t, h, w, pt, ph, pw, depth, layout["frames"],
                     triton.next_power_of_2(12 * cells))
    parent_map = None
    if routing:
        owner = torch.empty(parent_count, device=video.device, dtype=torch.long)
        split_ids = torch.empty(split_count, device=video.device, dtype=torch.long)
        children = torch.empty((split_count, 8), device=video.device, dtype=torch.long)
        grid = layout["grids"][-2]
        _route[(triton.cdiv(parent_count, 128),)](
            layout["ancestors"], layout["inverse"], leaf, prefix, split_flags, split_prefix,
            owner, split_ids, children, parent_count, layout["offsets"][-2], coarse_count,
            grid[1], grid[2], depth - full_depth, 128)
        parent_map = SparseVideoParentGridMap(depth - 1, grid, 1, owner, split_ids, children)
    meta = SparseVideoInputMeta(coords, depths, torch.zeros_like(depths),
                               leaf.reshape(layout["batch_size"], -1).sum(1, dtype=torch.long)[:, None],
                               (st, sh, sw), coord_hwt_bounds=bounds, token_order="morton",
                               parent_grid_map=parent_map)
    return SparseVideoModelInput(tokens, meta)
