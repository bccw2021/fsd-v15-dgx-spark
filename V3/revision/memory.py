"""Read three past observations into the cutoff camera. No forecast or label inputs."""
import numpy as np
import torch
from torch.nn import functional as F


def _project(k, inv, distance, shift, stride):
    """Map a cutoff ray to a past image. Static world, constant-curvature arc.

    The current camera centre in the old frame is approximated by the path
    length along the mid-heading. Vertical image shift models small pitch.
    Keep axial depth separate from Euclidean range.
    """
    h, w = inv.shape
    y, x = torch.meshgrid(torch.arange(h, device=inv.device),
                          torch.arange(w, device=inv.device), indexing="ij")
    fx, fy = k[0, 0], k[1, 1]
    rx = ((x + .5) * stride - .5 - k[0, 2]) / fx
    ry = ((y + .5) * stride - .5 - k[1, 2]) / fy
    yaw = (shift[..., 0] / fx).atan()[..., None, None]
    d = distance[:, None, None, None]
    tx, tz = d * (yaw * .5).sin(), d * (yaw * .5).cos()
    a = yaw.cos() - rx * yaw.sin()
    den = (a + tz * inv).clamp_min(.01)
    u = (rx * yaw.cos() + yaw.sin() + tx * inv) / den * fx + k[0, 2]
    v = (ry * fy + shift[..., 1, None, None] * a) / den + k[1, 2]
    grid = torch.stack(((u + .5) * (2 / (w * stride)) - 1,
                        (v + .5) * (2 / (h * stride)) - 1), -1)
    return grid, a, tz


def _registration(rgb, k, inv, distance):
    """Robust direct alignment across scales, simultaneously for all past frames."""
    grey = rgb.mean(1, keepdim=True)
    shift = rgb.new_zeros(3, 2)
    # Candidate displacements are in native pixel units at the optical axis.
    for stride, step, radius in ((8, 8., 14), (4, 2., 3), (2, .5, 3)):
        ref = F.avg_pool2d(grey, stride)
        h, w = ref.shape[-2:]
        texture = (ref[-1] - F.avg_pool2d(ref[-1], 3, 1, 1, count_include_pad=False)).abs()
        weight = .15 + (texture * 24).clamp_max(1.)
        vertical = 1 if stride == 8 else radius
        offsets = torch.cartesian_prod(torch.arange(-radius, radius + 1, device=rgb.device),
                                       torch.arange(-vertical, vertical + 1, device=rgb.device))
        candidates = shift[:, None] + step * offsets
        coarse = F.avg_pool2d(inv[None], stride)[0]
        grid, _, _ = _project(k, coarse, distance, candidates, stride)
        old = F.grid_sample(ref[:3], grid.flatten(1, 2), align_corners=False, padding_mode="border")
        cost = (old.reshape(3, -1, h, w) - ref[-1]).abs().clamp_max(.12)
        cost = torch.where((grid.abs() <= 1).all(-1), cost, .08)
        loss = (cost * weight).mean((-2, -1))
        # Resolve untextured ties toward the smallest rotation.
        loss += 1.e-7 * candidates.square().sum(-1)
        shift = candidates.gather(1, loss.argmin(1)[:, None, None].expand(-1, 1, 2))[:, 0]
    return shift


def _blend(weights):
    # The cutoff has unit weight and always retains at least half of the result.
    total = weights.sum(0)
    return weights / (total + total.clamp_min(1.))


@torch.no_grad()
def retrieve(shot):
    """Return fused block-12 features, axial metres, central-pixel-preserving wide RGB and evidence.

    The four inputs must be consecutive 10 Hz samples, oldest to newest. All
    geometry and matching stay on the feature device. Missing cutoff depth
    stays +inf. A past observation cannot by itself establish visibility.
    """
    times = np.asarray(shot.history_times_s, float)
    speeds = np.asarray(shot.history_speed_mps, float)
    if (times.shape != (4,) or speeds.shape != (4,) or not np.isfinite([times, speeds]).all()
            or (np.abs(np.diff(times) - .1) > .035).any() or (speeds < 0).any() or (speeds > 70).any()):
        raise ValueError("Expected four continuous observations and measured speeds")
    wide = shot.history_wide_rgb
    hist = shot.history_feature
    depth = shot.history_depth_m
    anchor = shot.feature
    if (wide.shape != (4, 256, 832, 3) or wide.dtype != np.uint8 or hist.shape != (4, 384, 16, 28)
            or depth.shape != (4, 256, 448) or depth.device != hist.device
            or anchor.shape != (1, 384, 16, 28) or anchor.data_ptr() != hist[-1].data_ptr()):
        raise ValueError("Missing or inconsistent cutoff observation")
    increment = .5 * (speeds[1:] + speeds[:-1]) * np.diff(times)
    distance = hist.new_tensor(increment[::-1].cumsum()[::-1].copy(), dtype=torch.float32)
    k = hist.new_tensor(shot.K, dtype=torch.float32)
    k[0, 2] += 192
    rgb = torch.as_tensor(wide, device=hist.device).permute(0, 3, 1, 2).float() / 255.
    valid = torch.isfinite(depth) & (depth > .5)
    inv = torch.where(valid, depth.reciprocal(), 0.)
    # The outer bands have no depth prediction. Use a rotation-only hypothesis
    # there and require a strong local RGB match before touching any pixels.
    wide_inv = F.pad(inv[-1], (192, 192))
    shift = _registration(rgb, k, wide_inv, distance)
    grid, a, tz = _project(k, wide_inv, distance, shift[:, None], 1)
    grid = grid[:, 0]
    old_rgb = F.grid_sample(rgb[:3], grid, align_corners=False, padding_mode="border")
    residual = old_rgb - rgb[-1]
    diff = residual.abs().amax(1)
    patch = F.avg_pool2d(diff, 5, 1, 2, count_include_pad=False)
    inside = (grid.abs() <= 1).all(-1)
    age = rgb.new_tensor(times[-1] - times[:3])
    reliability = torch.exp(-age[:, None, None] / .3) * inside
    # Prevent ghosts. Preserve all 448 central columns exactly, permit only
    # a small, jointly supported correction at the sides in low-contrast areas.
    contrast = F.max_pool2d(rgb[-1], 3, 1, 1) + F.max_pool2d(-rgb[-1], 3, 1, 1)
    trusted = (patch < .04) & (diff < .05) & inside & (contrast.amax(0) < .09)
    trusted[:, :, 192:640] = False
    rgb_weight = _blend(reliability * trusted * (trusted.sum(0) >= 2))
    rgb_delta = (rgb_weight[:, None] * residual).sum(0).clamp(-2 / 255., 2 / 255.)
    output = ((rgb[-1] + rgb_delta).clamp(0, 1) * 255).round().byte().permute(1, 2, 0)

    # Intrinsic centres differ by 192 pixels. Projected samples outside the
    # older centre crop have no depth/feature support. Never blend across them.
    centre = grid[:, :, 192:640] * rgb.new_tensor([832 / 448, 1.])
    past_inv = F.grid_sample(inv[:3, None], centre, mode="nearest", align_corners=False)[:, 0]
    # Old optical depth = a * cutoff optical depth + tz.
    old_to_now = past_inv * a[:, 0, :, 192:640] / (1 - tz[:, 0] * past_inv).clamp_min(.01)
    rel = (old_to_now - inv[-1]).abs() / inv[-1].clamp_min(.005)
    support = (past_inv > 0) & valid[-1] & (old_to_now > 0) & (rel < .25)
    quality = reliability[:, :, 192:640] * torch.exp(-patch[:, :, 192:640] / .055)
    quality = quality * support * (1 - rel * 4).clamp_min(0.)
    depth_weight = _blend(quality)
    fused_inv = inv[-1] + (depth_weight * (old_to_now - inv[-1])).sum(0)
    fused_depth = torch.where(depth_weight.sum(0) > 0, fused_inv.reciprocal(),
                              torch.where(valid[-1], depth[-1], torch.inf))

    # Read each past token at the confidence-weighted location of the 16x16
    # support in its patch. Check semantic agreement before mixing channels.
    coverage = F.avg_pool2d(quality[:, None], 16)
    coords = F.avg_pool2d(centre.permute(0, 3, 1, 2) * quality[:, None], 16)
    token_grid = (coords / coverage.clamp_min(1e-6)).permute(0, 2, 3, 1)
    past_features = F.grid_sample(hist[:3], token_grid, padding_mode="border", align_corners=False)
    similarity = F.cosine_similarity(past_features, anchor, dim=1)
    token_weight = _blend(coverage[:, 0] * ((similarity - .25) / .55).clamp(0., 1.))
    feature_delta = (token_weight[:, None] * (past_features - anchor)).sum(0, keepdim=True)
    feature = anchor + feature_delta

    yaw = torch.rad2deg(torch.atan(shift[:, 0] / k[0, 0]))
    evidence = torch.stack((age, distance, yaw, shift[:, 1], support.float().mean((1, 2)),
                            token_weight.mean((1, 2)), depth_weight.mean((1, 2)),
                            rgb_weight.mean((1, 2))), -1)
    names = ("age_s", "travel_m", "yaw_right_deg", "vertical_px", "depth_support",
             "feature_weight", "depth_weight", "wide_weight")
    history = [dict(index=i, **dict(zip(names, values))) for i, values in enumerate(evidence.tolist())]
    measured = valid[-1] & (depth[-1] <= 120)
    change = torch.where(measured, (depth[-1] - fused_depth).abs(), 0.)
    meta = dict(history=history, feature_delta_rms=float(feature_delta.square().mean().sqrt()),
                depth_delta_m=float(change.sum() / measured.sum().clamp_min(1)),
                rgb_delta_mae=float((output.float() - rgb[-1].permute(1, 2, 0) * 255).abs().mean()),
                invalid_depth_pixels=int((~valid[-1]).sum()))
    return feature, fused_depth, output.contiguous().cpu().numpy(), meta
