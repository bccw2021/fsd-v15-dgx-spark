"""Depth Pro 2 features shared by planning and the original depth decoder.

The upstream encode() dimension zero is TIME, not a batch. This module batches
independent single-image calls without cross-image attention. At cross-frame
blocks the prefix is retained exactly as in upstream's one-frame path.
"""
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'Depth Pro 2/code/src'))
from depth_pro_2 import DepthPro2
from depth_pro_2.model import IMAGENET_MEAN, IMAGENET_STD
from scripts.navdp_intern_data import digest


def independent_taps(encoder, x):
    """Differentiable, stateless batching of upstream encode(x[i:i+1])."""
    grid = (x.shape[-2] // encoder.patch_size, x.shape[-1] // encoder.patch_size)
    rope = encoder.rope.get_embed(shape=grid)
    tokens = encoder.embed(x)
    taps = []
    for i, block in enumerate(encoder.blocks):
        updated = block(tokens, rope=rope)
        if i in encoder.cross_frame_blocks:
            tokens = torch.cat((tokens[:, :encoder.num_prefix_tokens],
                                updated[:, encoder.num_prefix_tokens:]), dim=1)
        else:
            tokens = updated
        if i in encoder.reassembled_blocks:
            taps.append(tokens[:, encoder.num_prefix_tokens:])
    return taps, grid


class DepthPro2UVE(nn.Module):
    def __init__(self, model_dir=None, frozen=True):
        super().__init__()
        self.model_dir = Path(model_dir or ROOT / 'Depth Pro 2/models/DepthPro2-S')
        self.model = DepthPro2.from_pretrained(str(self.model_dir), strict=True, local_files_only=True)
        self.model.requires_grad_(False).eval()
        self.frozen = frozen
        if not frozen:
            # Deliberate last-block-only fine-tuning; never enabled for caches.
            self.model.encoder.blocks[-1].requires_grad_(True)
        self.register_buffer('mean', torch.tensor(IMAGENET_MEAN)[None, :, None, None])
        self.register_buffer('std', torch.tensor(IMAGENET_STD)[None, :, None, None])

    def train(self, mode=True):
        super().train(mode)
        # No batch-dependent stochastic layers in the feature contract.
        self.model.eval()
        return self

    def normalize(self, rgb):
        if rgb.ndim != 4 or rgb.shape[-1] != 3 or rgb.dtype != torch.uint8:
            raise ValueError('Expected independent uint8 RGB images [N,H,W,3]')
        if rgb.shape[1] % 32 or rgb.shape[2] % 32:
            raise ValueError('This feature contract requires H and W multiples of 32')
        return (rgb.permute(0, 3, 1, 2).float()/255. - self.mean)/self.std

    def forward(self, rgb, grid=8, return_taps=False):
        # BF16 batching accumulated ~1% feature RMS drift against the upstream
        # per-image path on this GPU. Keep the UVE in FP32; downstream may use BF16.
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen), torch.autocast(rgb.device.type, enabled=False):
            taps, shape = independent_taps(self.model.encoder, self.normalize(rgb))
            spatial = taps[-1].transpose(1, 2).reshape(len(rgb), -1, *shape)
            pooled = F.adaptive_avg_pool2d(spatial, (grid, grid)).flatten(2).transpose(1, 2)
        return (pooled, taps, shape) if return_taps else pooled

    def depth_from_taps(self, taps, shape, focal_px, image_width):
        """Original frozen decoder; optical-axis metres. Requires known intrinsics."""
        focal = torch.as_tensor(focal_px, device=taps[0].device).reshape(-1)
        if focal.numel() != len(taps[0]) or not torch.isfinite(focal).all() or (focal <= 0).any():
            raise ValueError('One finite positive focal length per independent image is required')
        # Head executes in FP32, as in the upstream forward path.
        with torch.autocast(taps[0].device.type, enabled=False):
            inverse = torch.cat([self.model.decode_frame([t[j:j+1].float() for t in taps], shape)
                                 for j in range(len(taps[0]))])
        return focal[:, None, None, None] / (image_width * inverse)

    def signature(self):
        upstream = ROOT / 'Depth Pro 2/code/src/depth_pro_2'
        return {'name': 'Depth Pro 2-S', 'weights_sha256': digest(self.model_dir/'model.safetensors'),
                'config_sha256': digest(self.model_dir/'config.json'), 'frozen': self.frozen,
                'feature': 'last reassembled block patch tokens, prefixes removed',
                'temporal_mode': 'independent_single_frame; downstream uses only observed history',
                'compute_precision': 'fp32, TF32 disabled by runner; optional fp16 storage',
                'batching': 'equivalent to independent upstream one-image encode calls',
                'normalization': {'mean': list(IMAGENET_MEAN), 'std': list(IMAGENET_STD)},
                'implementation_sha256': digest(__file__),
                'upstream_sha256': {str(p.relative_to(upstream)): digest(p) for p in sorted(upstream.rglob('*.py'))}}


class MultiCameraDepthPro2UVE(nn.Module):
    """Shared-weight six-view interface; metric calibration is NOT inferred."""
    def __init__(self, cameras=6, dim=96, slots=16, grid=8):
        super().__init__()
        from uve_reference import SharedVisualEncoder
        self.visual = DepthPro2UVE()
        self.fusion = SharedVisualEncoder(num_cameras=cameras, patch_channels=384, dim=dim, num_slots=slots)
        self.grid = grid

    def forward(self, images, valid):
        if images.ndim != 6 or images.shape[-1] != 3:
            raise ValueError('Expected uint8 [B,T,V,H,W,3]')
        b, t, v, h, w, _ = images.shape
        self.fusion._check_mask(valid, b, t, v)
        flat = images.reshape(-1, h, w, 3)
        mask = valid.flatten()
        observed = self.visual(flat[mask], self.grid)
        patches = observed.new_zeros(b*t*v, self.grid**2, 384)
        patches[mask] = observed
        return self.fusion.encode_patches(patches.reshape(b, t, v, self.grid, self.grid, 384), valid)


def rgb_encoder(weights, device='cuda'):
    return DepthPro2UVE(Path(weights).parent).to(device).eval()


@torch.no_grad()
def encode_rgb(model, rgb, grid=8):
    return model(rgb, grid)
