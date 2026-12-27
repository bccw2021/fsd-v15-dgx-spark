"""Request-local geometry reuse and exact support of the Cruise wide-view sweep.

The model sweeps depth planes across four observed times of one camera.
Only pixels outside the wide source can be replaced by this lookup. Their 3x3 votes need a one-pixel halo,
and each vote uses up to four coarse grid cells via bilinear interpolation.
Do not prune any history, change depth or rewrite the stored draft.
"""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from V3.turn import retrieve


def _cached_grid(original, info):
    """Reuse only the immediate second read within the same draft/prior pair."""
    pending = None

    def grid(depth, intrinsics, trajectory):
        nonlocal pending
        # DriveShot.depth_m produces a fresh view on each access. Retaining
        # its base until the next call precludes data-pointer recycling.
        if not isinstance(intrinsics, np.ndarray) or not isinstance(trajectory, np.ndarray) or depth.is_inference():
            return original(depth, intrinsics, trajectory)
        key = (depth.data_ptr(), depth._version, depth.dtype, depth.device,
               depth.shape, depth.stride(), intrinsics.shape, intrinsics.dtype, intrinsics.tobytes(),
               trajectory.shape, trajectory.dtype, trajectory.tobytes())
        if pending is not None and pending[0] == key:
            _, _, values, versions = pending
            pending = None
            if all(t._version == version for t, version in zip(values, versions, strict=True)):
                info['reused_grids'] += 1
                return values
        result = original(depth, intrinsics, trajectory)
        if not any(t.is_inference() for t in result):
            pending = (key, depth, result, tuple(t._version for t in result))
        return result
    return grid


def _support(outside):
    # Coarse sample i has centre 4*i + 1.5, so +/- one cell from
    # floor(x/4) strictly covers every bilinear interpolation tap.
    votes = F.max_pool2d(outside[:, None].float(), 3, 1, 1)
    coarse = F.max_pool2d(F.max_pool2d(votes, 4), 3, 1, 1)
    return votes[:, 0].bool(), coarse[:, 0].bool()


def _sites(needed):
    # The dense layout has a multiple of 64 spatial sites. Keep that
    # alignment for channel reductions and trim padding before writing.
    ids = needed.flatten().nonzero().flatten()
    count = ids.numel()
    if count == 0:
        raise ValueError("empty sweep")
    tail = (-count) % 64
    if tail:
        ids = torch.cat((ids, ids[-1:].expand(tail)))
    return ids, count


def _rays(k, camera, step, ids):
    # Form the dense rotation product first. Its reduction order and its
    # floating-point precision must be identical even on a single-pixel gap.
    direction, origin = retrieve.raymap(k, camera, step)
    cells = direction.shape[2] * direction.shape[3]
    d = direction.reshape(4, -1, 3).index_select(1, ids)
    o = origin.reshape(4, -1, 3).index_select(1, ids // cells)
    return d[:, None, None], o[:, None, None]


def _sweep(k, camera, inv, features, needed, info):
    # Keep the vendor sweep and its tie-breaking. Only the sampled rays
    # shrink. Restore the exact dense shapes before bilinear interpolation.
    selected, count = _sites(needed)
    info.update(coarse_sites=count, coarse_dense=needed.numel(), coarse_padded=selected.numel())
    if selected.numel() >= needed.numel():
        return retrieve.sweep(k, camera, inv, features)
    rays = _rays(k, camera, 4, selected)
    with patch.object(retrieve, 'raymap', lambda *args: rays):
        z, confidence = retrieve.sweep(k, camera, inv, features)
    full_z = z.new_zeros(needed.shape)
    full_confidence = confidence.new_zeros((4, *needed.shape))
    indices = selected[:count]
    full_z.view(-1).index_copy_(0, indices, z.flatten()[:count])
    full_confidence.view(4, -1).index_copy_(1, indices, confidence.reshape(4, -1)[:, :count])
    return full_z, full_confidence


def _sparse_lookup(encoder, shot, wide, grid, raw, outside, info):
    """Same equations as V3.turn.retrieve.lookup on the required pixels."""
    current, retrieved = torch.zeros_like(outside), torch.zeros_like(outside)
    ids = outside.flatten(1).any(1).nonzero().flatten()
    if not ids.numel():
        return raw, current, retrieved, dict(skipped='no out-of-frame queries')
    k, p, inv, features, meta = retrieve.observe(encoder, shot, wide)
    camera = p[:, None] @ wide.new_tensor(shot.poses_m[1:])[ids][None]
    votes, coarse = _support(outside[ids])
    z, confidence = _sweep(k, camera, inv, features, coarse, info)
    indices, count = _sites(votes)
    info.update(vote_sites=count, vote_dense=votes.numel(), vote_padded=indices.numel())
    direction, origin = _rays(k, camera, 1, indices)
    z = F.interpolate(z[:, None], scale_factor=4, mode='bilinear', align_corners=False)[:, 0]
    conf = F.interpolate(confidence, scale_factor=4, mode='bilinear', align_corners=False)
    depth = z.flatten().index_select(0, indices)
    certainty = conf.reshape(4, -1).index_select(1, indices)
    xyz = direction[:, 0, 0] * depth[None, :, None] + origin[:, 0, 0]
    coord, valid = retrieve.project(k, xyz)
    observed = retrieve.read_plane(inv[:, None], coord)[:, 0]
    err = (observed * xyz[..., 2] - 1).abs()
    candidates = retrieve.read_plane(wide, coord)
    geom = certainty * valid * (1 - err / .22).clamp_min(0)
    agreement = torch.zeros_like(geom)
    for offset in (1, 2, 3):
        diff = (candidates - candidates.roll(offset, 0)).abs().mean(1)
        agreement = torch.maximum(agreement, geom.roll(offset, 0) * (1 - diff / .35).clamp_min(0))
    quality = geom * agreement.sqrt() * wide.new_tensor([.84, .90, .96, 1.])[:, None]
    best, choice = quality.max(0)
    idx = indices[:count]
    vote = torch.zeros_like(votes)
    vote.view(-1).index_copy_(0, idx, best[:count] > .095)
    passed = F.avg_pool2d(vote.float()[:, None], 3, 1, 1)[:, 0] > .5
    good = (vote & passed & outside[ids]).flatten().index_select(0, idx)
    choice = choice[:count]
    values = candidates[:, :, :count].gather(0, choice[None, None].expand(1, 3, -1))[0]
    # Scatter by original frame index. raw may have a non-contiguous layout.
    area = votes.shape[-2] * votes.shape[-1]
    f, y, x = ids[idx // area], (idx % area) // votes.shape[-1], idx % votes.shape[-1]
    pix = raw.permute(0, 2, 3, 1)
    pix[f, y, x] = torch.where(good[:, None], values.T, pix[f, y, x])
    retrieved[f, y, x] = good & (choice != 3)
    current[f, y, x] = good & (choice == 3)
    counts = torch.stack([(good & (choice == i)).sum() for i in range(4)] + [outside.sum()]).tolist()
    meta.update(source_pixels=counts[:4], queries=counts[4], unresolved=counts[4]-sum(counts[:4]), planes=48)
    return raw, current, retrieved, meta


@contextmanager
def apply(model, mode, info):
    """Serial worker only. No state survives the context or another prediction."""
    if mode == 'off':
        yield
        return
    if mode not in ('grid', 'coarse', 'sparse'):
        raise ValueError('draft mode ' + str(mode))
    from V3 import bridge
    from V3.continuity import source
    original_lookup, original_fill = source.lookup, source.fill
    original_sweep = retrieve.sweep
    info.update(reused_grids=0, empty_fill=0)

    def fill(raw, void, grid, expanded):
        if not void.any():
            if expanded.shape != (608, 832, 3) or expanded.dtype != np.uint8:
                raise ValueError('invalid expanded image')
            info['empty_fill'] += 1
            return raw, torch.zeros_like(void)
        return original_fill(raw, void, grid, expanded)

    def lookup(encoder, shot, wide, grid, raw, outside):
        args = (encoder, shot, wide, grid, raw, outside)
        if mode == 'sparse':
            return _sparse_lookup(*args, info)
        if mode == 'grid':
            return original_lookup(*args)
        def reduced(k, camera, inv, features):
            ids = outside.flatten(1).any(1).nonzero().flatten()
            _, needed = _support(outside[ids])
            with patch.object(retrieve, 'sweep', original_sweep):
                return _sweep(k, camera, inv, features, needed, info)
        with patch.object(retrieve, 'sweep', reduced):
            return original_lookup(*args)

    grid = _cached_grid(bridge.observation_grid, info)
    with patch.object(bridge, 'observation_grid', grid), patch.object(source, 'lookup', lookup), \
         patch.object(source, 'fill', fill):
        yield
