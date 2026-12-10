"""Spatial UVE adapter for the pinned MiniWorld pose model.

The original pose encoder parameter names are retained. Conditions travel as
explicit tensors, including through checkpoint recomputation and KV calls; no
hooks or mutable per-forward context are used. This adds conditioning, not a
new RGB codec, depth estimator, or multi-camera architecture.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class UVEConditioner(nn.Module):
    """Map masked spatial features to the existing six-part AdaLN modulation."""

    def __init__(self, feature_channels: int, hidden_size: int, bottleneck: int = 64, patch_size: int = 1):
        super().__init__()
        if min(feature_channels, hidden_size, bottleneck, patch_size) <= 0:
            raise ValueError("Adapter dimensions must be positive")
        self.feature_channels = feature_channels
        self.patch_size = patch_size
        self.feature_norm = nn.LayerNorm(feature_channels)
        self.input_proj = nn.Conv2d(feature_channels + 1, bottleneck, patch_size, stride=patch_size)
        self.output_proj = nn.Conv2d(bottleneck, 6 * hidden_size, 1)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, features: Tensor, valid: Tensor) -> Tensor:
        if features.ndim != 5 or features.shape[2] != self.feature_channels:
            raise ValueError(f"Expected [B,T,{self.feature_channels},H,W] UVE features")
        if valid.shape != (*features.shape[:2], 1, *features.shape[-2:]):
            raise ValueError("Validity must have shape [B,T,1,H,W]")
        b, t, c, h, w = features.shape
        mask = valid.to(features.dtype).clamp(0, 1)
        # Invalid geometry may contain NaNs. Mask before LayerNorm as 0*NaN
        # would otherwise poison valid predictions and parameter gradients.
        features = torch.where(mask > 0, features, torch.zeros_like(features))
        features = self.feature_norm(features.permute(0, 1, 3, 4, 2)).permute(0, 1, 4, 2, 3)
        x = torch.cat([features * mask, mask], dim=2).reshape(b * t, c + 1, h, w)
        out = self.output_proj(F.silu(self.input_proj(x)))
        support = F.avg_pool2d(mask.reshape(b * t, 1, h, w), self.patch_size, self.patch_size)
        # Keep the original pose-modulation compute dtype under autocast.
        # FP32 validity would otherwise promote even an all-zero BF16 adapter
        # to FP32 and alter the frozen backbone's downstream AdaLN arithmetic.
        out = out * support.to(out.dtype)
        return out.reshape(b, t, out.shape[1], out.shape[2], out.shape[3]).permute(0, 1, 3, 4, 2).reshape(b, -1, out.shape[1])


class PoseWithUVE(nn.Module):
    """Delegate the old pose path with unchanged state keys, plus spatial UVE."""

    def __init__(self, pose_encoder: nn.Module, feature_channels: int = 384, bottleneck: int = 64):
        super().__init__()
        self.patchify = pose_encoder.patchify
        self.res_mlp = pose_encoder.res_mlp
        self.to_mod = pose_encoder.to_mod
        self.pose_channels = int(self.patchify.in_channels)
        kernel = self.patchify.kernel_size
        if kernel[0] != kernel[1] or self.patchify.stride != kernel:
            raise ValueError("Expected a square non-overlapping upstream pose patchifier")
        self.uve_conditioner = UVEConditioner(feature_channels, self.patchify.out_channels, bottleneck, kernel[0])
        self.uve_conditioner.to(device=self.patchify.weight.device, dtype=self.patchify.weight.dtype)

    def forward(self, condition: Tensor, b: int, grid_t: int) -> Tensor:
        expected = self.pose_channels + self.uve_conditioner.feature_channels + 1
        if condition.ndim != 5 or condition.shape[:2] != (b, grid_t):
            raise ValueError("Expected [B,T,C,H,W] conditioning matching the video")
        if condition.shape[2] not in (self.pose_channels, expected):
            raise ValueError(f"Expected {self.pose_channels} pose channels or {expected} packed channels")
        pose = condition[:, :, :self.pose_channels]
        y = self.patchify(pose.reshape(b * grid_t, self.pose_channels, *pose.shape[-2:]))
        y = y.reshape(b, grid_t, y.shape[1], y.shape[2], y.shape[3]).permute(0, 1, 3, 4, 2).reshape(b, -1, y.shape[1])
        result = self.to_mod(y + self.res_mlp(y))
        if condition.shape[2] == expected:
            features = condition[:, :, self.pose_channels:-1]
            result = result + self.uve_conditioner(features, condition[:, :, -1:]).to(result.dtype)
        return result


def pack_spatial_condition(pose_rays: Tensor, features: Tensor, valid: Tensor) -> Tensor:
    """Pack rays + UVE + validity; resize only spatial dimensions if needed.

    Camera intrinsics, feature geometry and timestamps must already refer to
    the same image/query view. Resampling a grid does not perform reprojection.
    The caller must supply only features available at the prediction cutoff.
    """
    if pose_rays.ndim != 5 or features.ndim != 5 or valid.ndim != 5:
        raise ValueError("All conditions must have shape [B,T,C,H,W]")
    if features.shape[:2] != pose_rays.shape[:2] or valid.shape[:2] != pose_rays.shape[:2] or valid.shape[2] != 1:
        raise ValueError("Condition batch/time dimensions must match; validity needs one channel")
    if features.shape[-2:] != valid.shape[-2:]:
        raise ValueError("Feature and validity source grids must match")
    if features.device != pose_rays.device or valid.device != pose_rays.device:
        raise ValueError("All conditions must be on the same device")
    b, t, c, h, w = features.shape
    target = pose_rays.shape[-2:]
    mask = valid.to(dtype=pose_rays.dtype).clamp(0, 1)
    features = features.to(dtype=pose_rays.dtype)
    features = torch.where(mask > 0, features, torch.zeros_like(features))
    if (h, w) != target:
        # Normalize by interpolated support to avoid shrinking features at
        # missing-data boundaries; nearest mask retains explicit validity.
        weighted = F.interpolate((features * mask).reshape(b * t, c, h, w), size=target, mode="bilinear", align_corners=False)
        support = F.interpolate(mask.reshape(b * t, 1, h, w), size=target, mode="bilinear", align_corners=False)
        features = (weighted / support.clamp_min(1e-6)).reshape(b, t, c, *target)
        mask = F.interpolate(mask.reshape(b * t, 1, h, w), size=target, mode="nearest").reshape(b, t, 1, *target)
    features = torch.where(mask > 0, features, torch.zeros_like(features))
    return torch.cat([pose_rays, features, mask], dim=2)


def inject_uve_conditioner(denoiser_or_net: nn.Module, feature_channels: int = 384, bottleneck: int = 64, freeze_base: bool = True) -> UVEConditioner:
    """Install after loading base weights; return the new trainable adapter.

    Existing keys are unchanged, including ``net.pose_encoder.patchify.*``.
    Added keys are under ``net.pose_encoder.uve_conditioner.*`` (without
    ``net.`` when called on a bare model). For resume, inject before loading
    the complete experiment state dict and restore its optimizer state.
    """
    net = getattr(denoiser_or_net, "net", denoiser_or_net)
    if isinstance(getattr(net, "pose_encoder", None), PoseWithUVE):
        raise ValueError("UVE conditioner is already installed")
    if getattr(net, "pose_encoder", None) is None:
        raise ValueError("UVE adapter requires a MiniWorld pose-conditioned model")
    if freeze_base:
        denoiser_or_net.requires_grad_(False)
    net.pose_encoder = PoseWithUVE(net.pose_encoder, feature_channels, bottleneck)
    return net.pose_encoder.uve_conditioner
