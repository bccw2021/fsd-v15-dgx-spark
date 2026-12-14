"""Causal, long-trajectory adapter for the frozen P0 retrieval and detail heads.

Depth is optical-axis Z in metres. Target c2w translations are MiniWorld units.
Historical cameras use straight-line integration of *past* CAN speed. No future
image, predicted RGB, true future pose or visibility annotation is required.
"""
import numpy as np
import torch
from torch.nn import functional as F

from .geometry import UNITS_PER_METRE
GH, GW = 16, 28
PATCHES = GH * GW
SUB = 4  # z-buffer: 4 x 4 samples per token
PH, PW = GH * SUB, GW * SUB
SAMPLES = PH * PW


def _travel(times, speeds):
    age = times[-1] - times
    if speeds is None:
        # Do not silently register an untracked history as a stationary scene.
        return age[-1:], np.zeros(1)
    v = np.asarray(speeds, np.float64)
    if v.shape != times.shape or not np.isfinite(v).all() or (v < 0).any():
        raise ValueError("Expected one nonnegative measured speed per observation")
    ds = .5 * (v[1:] + v[:-1]) * np.diff(times)
    return age, np.r_[np.cumsum(ds[::-1])[::-1], 0.]


def _sources(depths, K, travel):
    device = depths.device
    n, height, width = depths.shape
    # The raster for K is 448 x 256. A lower-res depth map covers the same FOV.
    v, u = torch.meshgrid(torch.arange(PH, device=device),
                          torch.arange(PW, device=device), indexing="ij")
    ix = ((u + .5) * width / PW).long().clamp_max(width-1)
    iy = ((v + .5) * height / PH).long().clamp_max(height-1)
    z = depths[:, iy, ix].reshape(n, -1).float()
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    x = (((u.flatten()+.5)*4-.5-cx)/fx)*z
    y = (((v.flatten()+.5)*4-.5-cy)/fy)*z
    z0 = z - torch.as_tensor(travel, device=device, dtype=z.dtype)[:, None]
    ok = torch.isfinite(z) & (z > .5) & (z < 250.) & (z0 > .5)
    xyz = torch.stack((x, y, z0), -1).masked_fill(~ok[..., None], 0.)
    patch_ok = ok.reshape(n, GH, SUB, GW, SUB).any((2, 4))
    return xyz, ok, patch_ok


def _project(xyz, valid, patch_ok, poses, K):
    """Return up to four historical centres for each target patch and camera.

    Resolve collisions separately per frame, then across frames. Keep positions
    seen by the cutoff view or supported by at least two older observations.
    Ties use a stable source index and prefer recent observations.
    """
    b, n = len(poses), len(xyz)
    dev = xyz.device
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    center = poses[:, None, :3, 3] / UNITS_PER_METRE
    local = (xyz.reshape(1, -1, 3) - center) @ poses[:, :3, :3]
    x, y, z = local.reshape(b, n, SAMPLES, 3).unbind(-1)
    u = ((fx*x/z.clamp_min(.5)+cx+.5)/4).floor().long()
    v = ((fy*y/z.clamp_min(.5)+cy+.5)/4).floor().long()
    ok = valid[None] & (z > .5) & (u >= 0) & (u < PW) & (v >= 0) & (v < PH)
    dst = (v*PW+u).masked_fill(~ok, 0)
    d = torch.full_like(z, torch.inf)
    d.scatter_reduce_(2, dst, z.masked_fill(~ok, torch.inf), reduce="amin")
    nearest = d.amin(1, keepdim=True)
    on_surface = torch.isfinite(d) & (d <= 1.2*nearest+.25)
    seen_now = on_surface[:, -1]
    historical = on_surface[:, :-1].sum(1) >= 2
    supported = seen_now | historical
    # Map each surviving sample back to its source patch. A secondary reduce
    # gives deterministic ties even when many source pixels hit the same cell.
    is_front = ok & (z == d.gather(2, dst))
    src = torch.arange(SAMPLES, device=dev)
    src = (src//PW//SUB)*GW + src%PW//SUB
    patch = torch.full_like(dst, PATCHES)
    patch.scatter_reduce_(2, dst, torch.where(is_front, src, PATCHES), reduce="amin")
    def cells(t):
        return t.reshape(b, n, GH, SUB, GW, SUB).permute(0, 2, 4, 1, 3, 5).reshape(
            b*PATCHES, n, SUB*SUB)
    def fraction(t):
        return t.reshape(b, GH, SUB, GW, SUB).float().mean((2, 4)).flatten()
    good = cells(on_surface & supported[:, None])
    hits = good.sum(-1)
    # Choose the valid sample nearest each token centre. Equal distances
    # resolve by raster order. Keep at most one centre per historical time.
    loc = torch.arange(SUB*SUB, device=dev)
    distance = (2*(loc//SUB)+1-SUB)**2 + (2*(loc%SUB)+1-SUB)**2
    central = torch.where(good, distance, 1000).argmin(-1, keepdim=True)
    src_idx = cells(patch).gather(2, central).squeeze(-1)
    rank = hits*(n+1)+torch.arange(n, device=dev)
    times = rank.topk(min(4, n), dim=1).indices
    weights = hits.gather(1, times)
    idx = src_idx.gather(1, times)
    if n < 4:
        pad = (0, 4-n)
        idx, times, weights = (F.pad(x, pad) for x in (idx, times, weights))
    mass = weights.float()/hits.sum(1, keepdim=True).clamp_min(1)
    offsets = torch.arange(25, device=dev)
    col = idx[..., None]%GW+offsets%5-2
    row = idx[..., None]//GW+offsets//5-2
    ids = times[..., None]*PATCHES+row*GW+col
    valid_ids = ((weights[..., None] > 0) & (col >= 0) & (col < GW)
                 & (row >= 0) & (row < GH))
    valid_ids &= patch_ok.flatten()[ids.clamp(0, n*PATCHES-1)]
    ids = ids.masked_fill(~valid_ids, -1).reshape(-1, 100)
    # Query cutoff E3/F12 at a ray-aligned location. Clip only the query,
    # never the projected evidence or its confidence.
    p = torch.arange(PATCHES, device=dev)
    ray = torch.stack(((p%GW*16+7.5-cx)/fx, (p//GW*16+7.5-cy)/fy,
                       torch.ones_like(p)), 1)
    world = ray @ poses[:, :3, :3].transpose(1, 2)
    col = ((fx*world[..., 0]/world[..., 2].clamp_min(1e-6)+cx+.5)/16).floor()
    row = ((fy*world[..., 1]/world[..., 2].clamp_min(1e-6)+cy+.5)/16).floor()
    edge = (row.clamp(0, GH-1)*GW+col.clamp(0, GW-1)).long().flatten()
    counts = torch.stack([seen_now.sum(1), (historical & ~seen_now).sum(1),
                          supported.sum(1)], 1)
    return ids, mass, fraction(supported), edge, counts


def _read(reader, detail, phase, h, progress, yaw_sign):
    """P0 cross-attention with global progress, retaining its actual trained heads.

    The existing Detail and PhaseReader operate on two groups of four. For a
    four-frame tail, their zero-initialized scatter buffer leaves group 2 empty.
    No invented frame is evaluated, pooled into the last group, or decoded.
    """
    gate = h["gate"][0]
    pos = (gate > 0).nonzero().flatten()
    groups = len(progress)//4
    if not len(pos):
        return gate.new_zeros(groups, 64, GH, GW)
    ids = h["ids"][0][pos]
    good = ids >= 0
    index = ids.clamp_min(0)
    bank = h["bank"]
    centres = bank[index[:, 12::25]]
    keep = good[:, 12::25, None]
    anchor = (centres*keep).sum(1)/keep.sum(1).clamp_min(1)
    edge = h["cutoff"][h["edge"][pos]]
    j = pos//PATCHES
    dt = progress[j]
    xyat = torch.stack([(pos%GW-13.5)/14, ((pos//GW)%GH-7.5)/8,
                        dt, yaw_sign[j]*dt, gate[pos]], 1)
    q = reader.query(torch.cat([edge, anchor, xyat], 1)).view(-1, 1, 4, 16)
    mass = h["mass"][pos].repeat_interleave(25, dim=1)
    delta = reader.offset_xy[None].expand(len(pos), -1, -1)
    inputs = torch.cat([delta/2, h["age"][index//PATCHES, None], mass[..., None]], -1)
    k = (reader.key(bank)[index]+reader.offset(inputs)).reshape(-1, 100, 4, 16)
    v = reader.value(bank)[index].reshape(-1, 100, 4, 16)
    prior = -.32*delta.square().sum(-1)+.35*mass.clamp_min(.01).log()
    logits = (q*k).sum(-1)*.25+prior[..., None]
    attn = logits.masked_fill(~good[..., None], -torch.inf).softmax(1)
    values = F.silu((attn[..., None]*v).sum(1).flatten(1))*gate[pos, None]
    aligned = values.new_zeros(groups*4*PATCHES, 64).index_copy_(0, pos, values)
    pooled = aligned.view(groups, 4, GH, GW, 64).mean(1).permute(0, 3, 1, 2)
    w = attn.mean(-1)
    correction, _ = detail(h, 1, "contrast", w, pos)
    ordered = phase(reader, detail, h, 1, w, pos)
    return pooled + correction[:groups] + ordered[:groups]


@torch.no_grad()
def detail_condition(reader, detail, phase, early, late, depths, times, poses, K, speeds=None):
    """Produce [1,1+(T-1)/4,64,16,28] in source order for 9, 61 or 121 views."""
    times, poses, K = (np.asarray(x, np.float64) for x in (times, poses, K))
    n, total = len(times), len(poses)
    if (n not in (1, 4, 16) or times.shape != (n,) or not np.all(np.diff(times) > 0)
            or not np.isfinite(times).all() or depths.ndim != 3 or len(depths) != n
            or early.shape != (n, 384, GH, GW) or early.shape != late.shape
            or early.device != late.device or depths.device != early.device):
        raise ValueError("Invalid observed history")
    if (total not in (9, 61, 121) or poses.shape != (total, 4, 4)
            or not np.isfinite(poses).all() or not np.allclose(poses[0], np.eye(4), atol=1e-5)
            or K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0):
        raise ValueError("Expected an anchored camera path and pixel intrinsics")
    age, travel = _travel(times, speeds)
    dev = early.device
    with torch.autocast(device_type=dev.type, enabled=False):
        camera = torch.as_tensor(poses, device=dev, dtype=torch.float32)
        intr = torch.as_tensor(K, device=dev, dtype=torch.float32)
        count = len(age)
        xyz, valid, patch_ok = _sources(depths[-count:], intr, travel)
        e, f = [F.layer_norm(x[-count:].float().movedim(1, -1), (384,))
                for x in (early, late)]
        if not (torch.isfinite(e).all() and torch.isfinite(f).all()):
            raise ValueError("Nonfinite observed feature")
        bank = torch.cat([e, f], -1).reshape(-1, 768)
        hp = e - F.avg_pool2d(e.movedim(-1, 1), 3, 1, 1, count_include_pad=False).movedim(1, -1)
        h = dict(bank=bank, hp=hp.reshape(-1, 384), cutoff=bank[-PATCHES:],
                 age=torch.as_tensor(age, device=dev, dtype=torch.float32))
        out = [e.new_zeros(1, 64, GH, GW)]
        counts = []
        for start in range(1, total, 8):
            part = camera[start:start+8]
            ids, mass, gate, edge, seen = _project(xyz, valid, patch_ok, part, intr)
            h.update(ids=ids[None], mass=mass, gate=gate[None], edge=edge)
            dt = torch.arange(start, start+len(part), device=dev).float()/(total-1)
            out.append(_read(reader, detail, phase, h, dt, part[:, 0, 2].sign()))
            counts.append(seen)
        feature = torch.cat(out)[None]
        if not torch.isfinite(feature).all():
            raise RuntimeError("Nonfinite P0 conditioning")
        counts = torch.cat(counts).cpu().tolist()
    stats = dict(internal_frames=total, target_frames=len(counts),
                 groups=(total-1)//4, source_frames=count,
                 observations=n, units_per_metre=UNITS_PER_METRE,
                 past_motion="trapezoidal_CAN_straight" if count > 1 else "cutoff_only",
                 historical_travel_m=travel.tolist(), subpixels_per_frame=SAMPLES,
                 support_columns=["cutoff", "history_only", "union"],
                 support=counts, coverage=sum(r[2] for r in counts)/((total-1)*SAMPLES),
                 geometry="predicted Z, static scene, approximate visibility; unsupported cells zero",
                 readout="P0 retrieval + Detail + PhaseReader, global time; cutoff included")
    return feature, stats
