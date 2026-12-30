"""Depth-constrained inverse road warp. All measurements stop at the cutoff."""
import numpy as np
import torch
import torch.nn.functional as F

# The camera matrix and detection boxes use the centre crop's coordinates.
_Y, _X = np.mgrid[0:256, 0:448]
_PATCH = np.s_[136:218:4, 64:384:4]


def _protection(obs):
    """Protect the full cutoff vehicle footprint, with an additional soft margin."""
    free = np.ones((256, 448), np.float32)
    for obj in obs.get('objects', ()):
        l, t, r, b = obj['box']
        x0 = max(0, int(l) - 22)
        x1 = min(448, int(r) + 23)
        y0 = max(0, int(t) - 22)
        y1 = min(256, int(b) + 23)
        if x1 <= x0 or y1 <= y0:
            continue
        patch = np.s_[y0:y1, x0:x1]
        x, y = _X[patch], _Y[patch]
        dist = np.maximum.reduce((l - x, x - r, t - y, y - b))
        u = np.clip((dist - 8.) / 12., 0., 1.)
        free[patch] = np.minimum(free[patch], u * u * (3. - 2. * u))
    return free


def _fit(K, samples, free):
    """Fit 1/z = n @ inv(K) @ pixel on unoccluded road, n @ point = 1."""
    z = samples.astype(np.float64, copy=False)
    keep = (free[_PATCH] == 1.) & np.isfinite(z) & (z > 2.) & (z < 90.)
    if keep.sum() < 320:
        return None
    z = z[keep]
    u, v = _X[_PATCH][keep], _Y[_PATCH][keep]
    rays = np.stack((u, v, np.ones_like(u)), 1) @ np.linalg.inv(K).T
    # Iteratively suppress non-road points by their fractional depth residual.
    w = np.ones_like(z)
    for _ in range(5):
        n, _, rank, _ = np.linalg.lstsq(rays * w[:, None], w / z, rcond=None)
        if rank != 3:
            return None
        residual = np.abs(z * (rays @ n) - 1.)
        w = .04 / np.maximum(.04, residual)
    inside = residual < .12
    if (inside.mean() < .70 or np.ptp(u[inside]) < 150 or np.ptp(v[inside]) < 52
            or not (.32 <= n[1] <= 1.25) or abs(n[0]) > .12 * n[1]
            or abs(n[2]) > .13 * n[1]):
        return None
    return n, int(inside.sum()), len(z)


def _map(K, poses, n):
    """Target ray r -> X = t + Rr/(n @ Rr), with t tangent to the fitted road."""
    t = np.array(poses[:, :3, 3], dtype=np.float64, copy=True)
    # Drive gives planar translations. Lift only the sampling plane to model
    # camera pitch and grade. Never mutate the requested position or rotation.
    t[:, 1] = -(n[0] * t[:, 0] + n[2] * t[:, 2]) / n[1]
    ray = poses[:, :3, :3] @ np.linalg.inv(K)
    return K @ (np.eye(3) + t[:, :, None] * n) @ ray


def _ramp(v):
    t = v.clamp(0., 1.)
    return t.square() * (3. - 2. * t)


def correct(loc, mask, K, pose, depth, obs, d, mode):
    """Return centre-normalized coordinates and mask; leave unsupported pixels alone."""
    if mode not in ('mild', 'full'):
        raise ValueError('unknown road policy')
    if depth.shape != (256, 448) or loc.shape != (8, 256, 448, 2):
        raise ValueError('expected one depth frame and eight inverse grids')
    info = d['road_plane'] = dict(mode=mode, enabled=False)
    if pose[-1, 2, 3] <= .25:
        info['reason'] = 'stopped'
        return loc, mask
    free = _protection(obs)
    K = np.asarray(K, dtype=np.float64)
    fit = _fit(K, depth[_PATCH].detach().float().cpu().numpy(), free)
    if fit is None:
        info['reason'] = 'insufficient plane support'
        return loc, mask
    n, count, total = fit
    info.update(normal_per_m=n.tolist(), inliers=count, samples=total)
    # Only the lower image can contain the road. Both the baseline and proposed
    # source locations must clear the foreground, including moving vehicles.
    lo, hi = 116, 244
    y, x = torch.meshgrid(torch.arange(lo, hi, device=loc.device),
                          torch.arange(448, device=loc.device), indexing='ij')
    pix = torch.stack((x, y, torch.ones_like(y)), -1).float()
    H = loc.new_tensor(_map(K, pose[1:], n))
    q = torch.einsum('nij,hwj->nhwi', H, pix)
    xy = q[..., :2] / q[..., 2:].clamp_min(.05)
    proposal = (xy + .5) / loc.new_tensor([224., 128.]) - 1.
    old = loc[:, lo:hi]
    bank = loc.new_tensor(free)
    # Sample a smooth road-support field in the original camera. occluded or
    # invalid depth is excluded, even inside the fitted road footprint.
    direction = n @ np.linalg.inv(K)
    inv = loc.new_tensor(direction[0] * _X + direction[1] * _Y + direction[2])
    valid = torch.isfinite(depth) & (depth > 2.) & (depth < 120.) & (inv > 0.)
    support = torch.where(valid, _ramp((.28 - (depth * inv - 1.).abs()) / .18), 0.)
    source = torch.stack((bank, bank * support))[None].expand(len(loc), -1, -1, -1)
    sampled = F.grid_sample(source, proposal, align_corners=False)[:, 1]
    previous = F.grid_sample(source[:, :1], old, align_corners=False)[:, 0]
    centre = _ramp((165. + .65 * (y - 120.) - (x - 223.5).abs()) / 44.)
    road = centre * _ramp((y - lo) / 24.) * _ramp((hi - y) / 26.)
    # At the image boundary retain the history retrieval path for newly exposed areas.
    margin = _ramp((1. - proposal.abs().amax(-1)) * 9.)
    alpha = sampled * previous * bank[lo:hi] * road * margin * (q[..., 2] > .05)
    if mode == 'mild':
        alpha = alpha * .5
    out = loc.clone()
    out[:, lo:hi] = torch.lerp(old, proposal, alpha[..., None])
    used = mask.clone()
    used[:, lo:hi] |= alpha > 0
    info.update(enabled=True, mean_weight=float(alpha.mean()))
    return out, used
