"""Offline, camera-only trajectory research model. All trainable weights start random.

Run with python depth_bev_network.py [--device cuda] [--full-size]
[--apple-encoder]. The optional frozen image encoder uses local Depth Pro 2-S weights.
Forward inputs are float32. RGB is in [0,1], K uses input-image pixel centers.
The caller supplies synchronized, rectified inputs and exposure-time transforms.
Coordinates in the vehicle frame are forward, left, up (meters). Grid rows
increase forward and columns increase left. Positive yaw turns left.
"""

import argparse
import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Grid:
    forward_min: float = -16.0
    left_min: float = -32.0
    cell: float = 0.5
    rows: int = 160
    cols: int = 128
    low: float = -3.0
    high: float = 4.0


def warp_previous(previous, previous_from_current, grid):
    """Sample the previous map at the previous-frame location of each current cell.

    previous_from_current is [B,3,3], a planar homogeneous rigid transform.
    Bilinear sampling uses cell centers. Values outside the previous map are zero.
    """
    row, col = torch.meshgrid(torch.arange(grid.rows, device=previous.device),
                              torch.arange(grid.cols, device=previous.device), indexing="ij")
    x = grid.forward_min + (row + 0.5) * grid.cell
    y = grid.left_min + (col + 0.5) * grid.cell
    xy1 = torch.stack((x, y, torch.ones_like(x))).reshape(3, -1)
    source = previous_from_current @ xy1
    u = 2 * (source[:, 1] - grid.left_min) / (grid.cell * grid.cols) - 1
    v = 2 * (source[:, 0] - grid.forward_min) / (grid.cell * grid.rows) - 1
    uv = torch.stack((u, v), dim=-1).reshape(-1, grid.rows, grid.cols, 2)
    return F.grid_sample(previous, uv, align_corners=False, padding_mode="zeros")


class SpatialProjection(nn.Module):
    def __init__(self, channels, grid):
        super().__init__()
        self.grid = grid
        self.channels = channels
        self.register_buffer("centers_m", torch.arange(3, 66, 2, dtype=torch.float32))

    def forward(self, features, depth_logits, intrinsic, vehicle_from_camera, camera_valid):
        """Inputs per step: [B,V,C,h,w], [B,V,33,h,w], K, pose and [B,V] mask."""
        batch, views, channels, height, width = features.shape
        grid = self.grid
        bins = self.centers_m.numel()
        # Last class means no usable depth in range. It contributes no feature.
        probs = depth_logits.softmax(dim=2)[:, :, :bins].flatten(-2)
        row, col = torch.meshgrid(torch.arange(height, device=features.device),
                                  torch.arange(width, device=features.device), indexing="ij")
        xy1 = torch.stack((16 * col + 7.5, 16 * row + 7.5,
                           torch.ones_like(row))).reshape(3, -1)
        linear_size = grid.rows * grid.cols
        acc = features.new_zeros(batch, channels, linear_size)
        mass = features.new_zeros(batch, 1, linear_size)
        for camera in range(views):
            # An invalid view may carry a singular K and a nonfinite pose.
            valid = camera_valid[:, camera, None, None]
            k = torch.where(valid, intrinsic[:, camera], torch.eye(3, device=features.device))
            pose = torch.where(valid, vehicle_from_camera[:, camera],
                               torch.eye(4, device=features.device))
            rays = torch.linalg.solve(k, xy1.expand(batch, -1, -1))
            directions = pose[:, :3, :3] @ rays
            points = (directions[:, :, None] * self.centers_m[None, None, :, None]
                      + pose[:, :3, 3, None, None])
            ix = ((points[:, 0] - grid.forward_min) / grid.cell).floor().long()
            iy = ((points[:, 1] - grid.left_min) / grid.cell).floor().long()
            keep = ((ix >= 0) & (ix < grid.rows) & (iy >= 0) & (iy < grid.cols)
                    & (points[:, 2] >= grid.low) & (points[:, 2] < grid.high) & valid)
            index = (ix * grid.cols + iy).clamp(0, linear_size - 1).flatten(1)
            weight = torch.where(keep, probs[:, camera], 0.0)
            values = features[:, camera].flatten(-2).unsqueeze(2) * weight[:, None]
            acc.scatter_add_(2, index[:, None].expand(-1, channels, -1), values.flatten(2))
            mass.scatter_add_(2, index[:, None], weight.reshape(batch, 1, -1))
        mean = acc / mass.clamp_min(1e-6)
        return torch.cat((mean, mass.log1p()), dim=1).reshape(
            batch, channels + 1, grid.rows, grid.cols)


class ConvGRU(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gates = nn.Conv2d(2 * channels, 2 * channels, 3, padding=1)
        self.candidate = nn.Conv2d(2 * channels, channels, 3, padding=1)

    def forward(self, current, previous):
        reset, update = self.gates(torch.cat((current, previous), dim=1)).sigmoid().chunk(2, dim=1)
        new = self.candidate(torch.cat((current, reset * previous), dim=1)).tanh()
        return previous + update * (new - previous)


class DepthPro2ImageEncoder(nn.Module):
    """Convert the last Apple patch features to a trainable 96-channel image map."""

    def __init__(self):
        super().__init__()
        from depthpro2_reference_depth import ROOT, DepthPro2
        from depth_pro_2.model import IMAGENET_MEAN, IMAGENET_STD

        model = DepthPro2.from_pretrained(str(ROOT / "models" / "DepthPro2-S"),
                                          strict=True, local_files_only=True)
        self.encoder = model.encoder.requires_grad_(False).eval()
        self.adapter = nn.Conv2d(self.encoder.embed_dim, 96, 1)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, rgb):
        with torch.no_grad():
            normalized = (rgb - self.mean) / self.std
            features = []
            # Apple's encode() treats dimension zero as time. Separate calls
            # keep samples, cameras and timestamps independent until projection.
            for frame in normalized.split(1):
                taps, (rows, cols) = self.encoder.encode(frame)
                # encode() already removed the class and register tokens.
                features.append(taps[-1].transpose(1, 2).reshape(1, -1, rows, cols))
            patches = torch.cat(features)
        return self.adapter(patches)


class DepthBEVNetwork(nn.Module):
    """Time-ordered input, one set of trajectory and display predictions per time step."""
    def __init__(self, grid=None, channels=64, apple_encoder=False):
        super().__init__()
        self.grid = grid or Grid()
        self.image_encoder = DepthPro2ImageEncoder() if apple_encoder else nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=4), nn.GroupNorm(8, 32), nn.SiLU(),
            nn.Conv2d(32, 64, 2, stride=2), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 96, 2, stride=2), nn.GroupNorm(8, 96), nn.SiLU(),
            nn.Conv2d(96, 96, 3, padding=1), nn.GroupNorm(8, 96), nn.SiLU())
        self.appearance = nn.Conv2d(96, channels, 1)
        self.depth = nn.Conv2d(96, 33, 1)
        self.project = SpatialProjection(channels, self.grid)
        self.mix = nn.Conv2d(channels + 1, channels, 1)
        self.temporal = ConvGRU(channels)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.planner = nn.Sequential(nn.Linear(16 * channels + 5, 256), nn.SiLU(),
                                     nn.Linear(256, 3 * (8 * 2 + 1)))
        self.display = nn.Sequential(nn.Conv2d(channels, 32, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(32, 2, 1))

    def forward(self, rgb, intrinsic, vehicle_from_camera, previous_from_current,
                route_and_speed, camera_valid=None):
        """[B,T,V,3,H,W], [B,T,V,3,3], [B,T,V,4,4], [B,T,3,3], [B,T,5].

        The route is four-way one-hot (left/straight/right/unspecified); append
        current forward speed in m/s. Missing views have a false validity flag.
        Start a fresh sequence at scene boundaries. Step zero ignores the old pose.
        """
        batch, times, views, colors, height, width = rgb.shape
        if not times or not views or colors != 3 or height % 16 or width % 16:
            raise ValueError("Expected nonempty clips, RGB and image dimensions divisible by 16")
        if camera_valid is None:
            camera_valid = torch.ones((batch, times, views), dtype=torch.bool, device=rgb.device)
        rgb = torch.where(camera_valid[..., None, None, None], rgb, 0.0)
        features = self.image_encoder(rgb.reshape(-1, 3, height, width))
        def per_view(x):
            return x.reshape(batch, times, views, *x.shape[1:])
        depth = per_view(self.depth(features))
        appearance = per_view(self.appearance(features))
        tracks, scores, displays = [], [], []
        for t in range(times):
            xyz = self.project(appearance[:, t], depth[:, t], intrinsic[:, t],
                               vehicle_from_camera[:, t], camera_valid[:, t])
            current = self.mix(xyz)
            old = (torch.zeros_like(current) if t == 0 else
                   warp_previous(hidden, previous_from_current[:, t], self.grid))
            hidden = self.temporal(current, old)
            inputs = torch.cat((self.pool(hidden).flatten(1), route_and_speed[:, t]), dim=1)
            outputs = self.planner(inputs).reshape(batch, 3, 17)
            delta = outputs[:, :, :16].reshape(batch, 3, 8, 2)
            tracks.append(delta.cumsum(dim=2))
            scores.append(outputs[:, :, 16])
            displays.append(self.display(hidden))
        return {"paths_m": torch.stack(tracks, 1), "path_logits": torch.stack(scores, 1),
                "display_logits": torch.stack(displays, 1), "depth_logits": depth}


def reference_depth_loss(logits, depth_m, camera_valid=None):
    """Dense teacher maps [B,T,V,H,W] at student size. Ignore mixed/invalid blocks.

    By design this loss trains only in-range depth. Separately verified background
    targets can train class 32 with cross entropy. Missing pixels are not sky labels.
    """
    batch, times, views, classes, h, w = logits.shape
    if classes != 33 or depth_m.shape != (batch, times, views, h * 16, w * 16):
        raise ValueError("Depth maps must match input pixels, and logits must use 33 classes")
    patches = depth_m.reshape(batch, times, views, h, 16, w, 16).transpose(-3, -2).flatten(-2)
    valid = torch.isfinite(patches) & (patches >= 2) & (patches < 66)
    filtered = torch.where(valid, patches, float("nan"))
    median = filtered.nanmedian(dim=-1).values
    lo = torch.where(valid, patches, float("inf")).amin(-1)
    hi = torch.where(valid, patches, -float("inf")).amax(-1)
    accept = (valid.sum(-1) >= 192) & ((hi - lo) <= torch.maximum(
        torch.full_like(median, 2), 0.1 * median))
    if camera_valid is not None:
        accept = accept & camera_valid[..., None, None]
    targets = ((median.nan_to_num() - 2) / 2).floor().long().clamp(0, 31)
    costs = F.cross_entropy(logits.reshape(-1, classes, h, w),
                            targets.reshape(-1, h, w), reduction="none").reshape_as(targets)
    return (costs * accept).sum() / accept.sum().clamp_min(1), accept.sum()


def check_depth_pair(image_path, depth_path, apple_encoder=False, device="cpu"):
    """Fit just the depth path for one step on an aligned RGB/teacher pair."""
    import numpy as np
    from PIL import Image, ImageOps

    depth = np.load(depth_path, allow_pickle=False)
    if depth.ndim != 2:
        raise ValueError("Expected one H by W float depth map in meters")
    with Image.open(image_path) as image:
        height, width = depth.shape
        # Labels are for a full-frame resize. Crop identical right/bottom strips
        # from both arrays to keep the patch grid exactly aligned.
        rgb = ImageOps.exif_transpose(image).convert("RGB").resize(
            (width, height), Image.Resampling.LANCZOS)
        rgb = torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float() / 255
    h, w = (height // 16) * 16, (width // 16) * 16
    if not h or not w:
        raise ValueError("Image and depth map must contain a full 16 by 16 patch")
    labels = torch.as_tensor(depth[:h, :w], dtype=torch.float32)[None, None, None]
    torch.manual_seed(17)
    model = DepthBEVNetwork(apple_encoder=apple_encoder).to(device)
    rgb, labels = rgb.to(device), labels.to(device)
    parameters = [p for p in model.image_encoder.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD([*parameters, *model.depth.parameters()], lr=1e-3)
    logits = model.depth(model.image_encoder(rgb[None, :, :h, :w]))[:, None, None]
    loss, count = reference_depth_loss(logits, labels)
    if not count:
        raise ValueError("No usable reference-depth patches in this image")
    loss.backward()
    grad = parameters[0].grad.norm().item()
    if not math.isfinite(grad) or grad <= 0:
        raise ValueError("No finite depth gradient at the image encoder")
    optimizer.step()
    print(f"Aligned RGB and depth: {w} x {h}. Used {count.item()}/{h*w//256} patches.")
    layer = "Apple feature adapter" if apple_encoder else "first convolution"
    print(f"Depth loss: {loss.item():.5f}; {layer} gradient norm: {grad:.5f}.")
    print("One offline training step on the depth path. No checkpoint saved.")


def smoke(full_size=False, apple_encoder=False, device="cpu"):
    torch.manual_seed(17)
    # Miniature inputs for a quick CPU test, or the proposed design dimensions.
    grid = Grid() if full_size else Grid(-4, -8, 1, 24, 16)
    h, w, views, times = (256, 448, 6, 4) if full_size else (64, 96, 2, 2)
    model = DepthBEVNetwork(grid, apple_encoder=apple_encoder).to(device).eval()
    rgb = torch.rand(1, times, views, 3, h, w)
    k = torch.tensor([[w, 0, (w - 1) / 2], [0, w, (h - 1) / 2], [0, 0, 1.]])
    intrinsic = k.expand(1, times, views, 3, 3)
    # Synthetic camera axes: right/down/forward. First camera faces forward.
    front = torch.tensor([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
    poses = torch.eye(4).repeat(1, times, views, 1, 1)
    for i in range(views):
        angle = i * 2 * math.pi / views
        c, s = math.cos(angle), math.sin(angle)
        yaw = torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
        poses[:, :, i, :3, :3] = yaw @ front
    poses[..., 2, 3] = 1.5
    motion = torch.eye(3).repeat(1, times, 1, 1)
    motion[:, 1:, 0, 2] = 1.0
    condition = torch.tensor([0., 1., 0., 0., 4.]).expand(1, times, 5)
    rgb, intrinsic, poses, motion, condition = (tensor.to(device) for tensor in
                                               (rgb, intrinsic, poses, motion, condition))
    with torch.no_grad():
        output = model(rgb, intrinsic, poses, motion, condition)
    if not all(tensor.isfinite().all() for tensor in output.values()):
        raise ValueError("Nonfinite predictions")
    for name, tensor in output.items():
        print(name, tuple(tensor.shape))
    if apple_encoder:
        encoder = model.image_encoder
        independent = rgb[0, 0, :2].clone()
        with torch.no_grad():
            initial = encoder(independent)
            independent[1] = 1 - independent[1]
            changed = encoder(independent)
            torch.testing.assert_close(initial[0], changed[0], rtol=0, atol=0)
        encoder.train()
        assert not encoder.encoder.training
        updates = encoder(independent[:1])
        updates.square().mean().backward()
        assert all(p.grad is None for p in encoder.encoder.parameters())
        assert torch.isfinite(encoder.adapter.weight.grad).all() and encoder.adapter.weight.grad.norm() > 0
        print("Depth Pro 2-S patch channels:", encoder.encoder.embed_dim,
              "-> adapted map:", tuple(updates.shape), "(independent frames, frozen weights, adapter gradient verified)")
    reference = torch.full((1, times, views, h, w), 10., device=device)
    logits = output["depth_logits"].detach().requires_grad_()
    loss, used = reference_depth_loss(logits, reference)
    loss.backward()
    assert used == times * views * (h // 16) * (w // 16) and logits.grad.abs().sum() > 0
    print("Synthetic reference-depth gradient and valid block count verified:", used.item())
    cell = torch.zeros(1, 1, grid.rows, grid.cols, device=device)
    cell[0, 0, 8, 6] = 1
    aligned = warp_previous(cell, motion[:, 1], grid)
    assert aligned[0, 0, 8 - round(1 / grid.cell), 6] > 0.999
    print("A fixed object moves back by one meter in the new vehicle frame.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full-size", action="store_true")
    mode.add_argument("--depth-pair", nargs=2, metavar=("RGB", "DEPTH_NPY"),
                      help="Exercise one training step with a full-frame teacher depth map")
    parser.add_argument("--apple-encoder", action="store_true",
                        help="Use the frozen local Depth Pro 2-S image encoder")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable in this PyTorch environment")
    if args.depth_pair:
        check_depth_pair(*args.depth_pair, apple_encoder=args.apple_encoder, device=args.device)
    else:
        smoke(args.full_size, args.apple_encoder, args.device)
