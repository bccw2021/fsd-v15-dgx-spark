"""Same NavDP weights; deterministic positional interpolation for replay tests.

The trainable depth ViT resizes a small positional embedding. CUDA bicubic
backward uses nondeterministic accumulation. Compute only that interpolation
on CPU, preserving autograd and moving its result back to the input device.
Equations follow the bundled NavDP depth_anything_v2/dinov2.py implementation.
"""
import math
from types import MethodType
import torch
from torch.nn import functional as F
from scripts.navdp_depthpro2_model import NavDPDepthPro2


def positional_interpolation_cpu(self, x, w, h):
    count = self.pos_embed.shape[1] - 1
    if x.shape[1] - 1 == count and w == h:
        return self.pos_embed
    position = self.pos_embed.float().to('cpu')
    dim = x.shape[-1]
    side = math.isqrt(count)
    if side * side != count:
        raise ValueError('Expected square pretrained positional grid')
    w0 = w // self.patch_size + self.interpolate_offset
    h0 = h // self.patch_size + self.interpolate_offset
    patches = F.interpolate(position[:, 1:].reshape(1, side, side, dim).permute(0, 3, 1, 2),
                            scale_factor=(float(w0)/side, float(h0)/side), mode='bicubic',
                            antialias=self.interpolate_antialias)
    if patches.shape[-2:] != (int(w0), int(h0)):
        raise ValueError('Position interpolation shape mismatch')
    patches = patches.permute(0, 2, 3, 1).reshape(1, -1, dim)
    return torch.cat((position[:, :1], patches), dim=1).to(device=x.device, dtype=x.dtype)


class NavDPOnline(NavDPDepthPro2):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.depth_encoder.interpolate_pos_encoding = MethodType(positional_interpolation_cpu, self.depth_encoder)
