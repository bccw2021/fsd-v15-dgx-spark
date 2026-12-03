"""Small, unofficial PyTorch example of a shared multi-camera visual encoder.

Run `python uve_reference.py` for a deterministic CPU smoke test. No downloads.
To read a recording, run `python uve_reference.py --clip synced.pt`. Save a dict
with "images": RGB [B,T,V,3,H,W] (uint8 or floats in [0,1]) and optionally
"view_valid": bool [B,T,V]. H and W must be multiples of 16. V has a fixed
ordering across the recording, with the front camera first. Align timestamps
and sample a regular cadence before constructing the clip. A missing view
is supported, but every instant must contain at least one valid camera.

For offline patch features, use SharedVisualEncoder(..., patch_channels=C)
and call model.encode_patches(grid), grid shaped [B,T,V,Hp,Wp,C]. Remove
class/register tokens first and use the backbone's own normalization.

No Tesla weights or driving data are included. The trainable references here
use learned view IDs, normalized image coordinates and a GRU. They are not a
release of Tesla UVE. View IDs assume a fixed rig, not metric calibration.
"""

import argparse

import torch
from torch import nn
from torch.nn import functional as F


class SharedVisualEncoder(nn.Module):
    """RGB or cached patches -> causal shared slots [B,T,num_slots,dim]."""

    def __init__(self, num_cameras=3, patch_channels=96, dim=96, num_slots=16,
                 patch_size=16, num_heads=4):
        super().__init__()
        self.num_cameras = num_cameras
        self.patch_size = patch_size
        self.patch_channels = patch_channels
        self.rgb_patches = nn.Conv2d(3, patch_channels, patch_size, stride=patch_size)
        self.project = nn.Linear(patch_channels, dim)
        self.camera_id = nn.Embedding(num_cameras, dim)
        self.image_position = nn.Sequential(nn.Linear(2, dim), nn.GELU(), nn.Linear(dim, dim))
        self.queries = nn.Parameter(torch.randn(num_slots, dim) * 0.02)
        self.pool_views = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.spatial_norm = nn.LayerNorm(dim)
        self.temporal = nn.GRU(dim, dim, batch_first=True, bidirectional=False)
        self.output_norm = nn.LayerNorm(dim)

    def forward(self, images, view_valid=None):
        if images.ndim != 6 or images.shape[3] != 3:
            raise ValueError("images must have shape [B,T,V,3,H,W]")
        batch, times, views, _, height, width = images.shape
        if min(images.shape) < 1 or height % self.patch_size or width % self.patch_size:
            raise ValueError("nonempty images required; H and W must divide evenly into patches")
        if images.dtype == torch.uint8:
            images = images.to(dtype=self.rgb_patches.weight.dtype) / 255
        elif images.is_floating_point():
            images = images.to(dtype=self.rgb_patches.weight.dtype)
        else:
            raise ValueError("images must be uint8 or floating-point RGB")
        if view_valid is not None:
            self._check_mask(view_valid, batch, times, views)
            images = images.masked_fill(~view_valid[..., None, None, None], 0)
        patches = self.rgb_patches(images.flatten(0, 2))
        grid = patches.permute(0, 2, 3, 1).reshape(batch, times, views,
                                                  height // self.patch_size,
                                                  width // self.patch_size, self.patch_channels)
        return self.encode_patches(grid, view_valid)

    @staticmethod
    def _check_mask(mask, batch, times, views):
        if mask.dtype != torch.bool or mask.shape != (batch, times, views):
            raise ValueError("view_valid must be bool [B,T,V]")
        if not mask.any(dim=-1).all():
            raise ValueError("every timestamp needs at least one valid camera")

    def encode_patches(self, patches, view_valid=None):
        if patches.ndim != 6:
            raise ValueError("patches must have shape [B,T,V,Hp,Wp,C]")
        batch, times, views, h, w, channels = patches.shape
        if min(patches.shape) < 1 or views != self.num_cameras or channels != self.patch_channels:
            raise ValueError("empty input or V/C mismatch with encoder configuration")
        padding = None
        if view_valid is not None:
            self._check_mask(view_valid, batch, times, views)
            patches = patches.masked_fill(~view_valid[..., None, None, None], 0)
            padding = ~view_valid.reshape(batch * times, views).repeat_interleave(h * w, dim=1)

        # Fixed camera order and normalized patch centers. These positions have
        # no metric interpretation in vehicle coordinates.
        x = (torch.arange(w, device=patches.device, dtype=patches.dtype) + 0.5) * 2 / w - 1
        y = (torch.arange(h, device=patches.device, dtype=patches.dtype) + 0.5) * 2 / h - 1
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        positions = self.image_position(torch.stack((xx, yy), dim=-1))
        tokens = self.project(patches) + positions + self.camera_id.weight[:, None, None, :]
        tokens = tokens.reshape(batch * times, views * h * w, -1)

        # Each query gathers patch tokens from all valid cameras at one instant.
        queries = self.queries.expand(batch * times, -1, -1)
        slots, _ = self.pool_views(queries, tokens, tokens, key_padding_mask=padding,
                                   need_weights=False)
        slots = self.spatial_norm(slots + queries)
        num_slots, dim = self.queries.shape
        slots = slots.reshape(batch, times, num_slots, dim)

        # The same recurrent weights process each slot, in past-to-present order.
        sequences = slots.transpose(1, 2).reshape(batch * num_slots, times, dim)
        history, _ = self.temporal(sequences)
        shared = self.output_norm(sequences + history)
        return shared.reshape(batch, num_slots, times, dim).transpose(1, 2).contiguous()


class OfflineHeads(nn.Module):
    """Two toy readouts: future ego-frame XY waypoints and an 8x8 front RGB probe."""

    def __init__(self, dim=96, waypoints=6, num_heads=4):
        super().__init__()
        self.waypoints = waypoints
        self.path = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 2 * waypoints))
        self.pixel_queries = nn.Parameter(torch.randn(64, dim) * 0.02)
        self.read_pixels = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.to_rgb = nn.Linear(dim, 3)

    def forward(self, shared):
        batch, times, _, _ = shared.shape
        path = self.path(shared.mean(dim=2)).reshape(batch, times, self.waypoints, 2)
        slots = shared.flatten(0, 1)
        queries = self.pixel_queries.expand(batch * times, -1, -1)
        pixels, _ = self.read_pixels(queries, slots, slots, need_weights=False)
        rgb = self.to_rgb(pixels).sigmoid().reshape(batch, times, 8, 8, 3)
        return path, rgb.permute(0, 1, 4, 2, 3)


def smoke_test():
    images = torch.rand(2, 4, 3, 3, 32, 48)
    valid = torch.ones(2, 4, 3, dtype=torch.bool)
    valid[0, 1, 2] = False
    encoder = SharedVisualEncoder()
    heads = OfflineHeads()
    shared = encoder(images, valid)
    path, rgb = heads(shared)
    assert shared.shape == (2, 4, 16, 96) and path.shape == (2, 4, 6, 2)
    assert rgb.shape == (2, 4, 3, 8, 8)
    with torch.no_grad():
        changed = images.clone()
        changed[:, 2:] = torch.rand_like(changed[:, 2:])
        torch.testing.assert_close(encoder(changed, valid)[:, :2], shared[:, :2])
        changed = images.clone()
        changed[~valid] = float("nan")
        torch.testing.assert_close(encoder(changed, valid), shared)

    # Dummy labels exercise both gradient paths; they do not establish accuracy.
    rgb_target = F.adaptive_avg_pool2d(images[:, :, 0].flatten(0, 1), (8, 8)).reshape_as(rgb)
    losses = (F.smooth_l1_loss(path, torch.randn_like(path)), F.mse_loss(rgb, rgb_target))
    gradients = []
    for loss in losses:
        gradient, = torch.autograd.grad(loss, encoder.rgb_patches.weight, retain_graph=True)
        assert torch.isfinite(gradient).all() and gradient.norm() > 0
        gradients.append(round(gradient.norm().item(), 6))
    print("shared", tuple(shared.shape), "waypoints", tuple(path.shape), "RGB probe", tuple(rgb.shape))
    print("Causal prefix and missing-camera invariance: PASS")
    print("Shared RGB encoder gradient norms (waypoints, RGB probe):", gradients)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", help="path to a synchronized .pt recording; see module docstring")
    args = parser.parse_args()
    torch.manual_seed(0)
    if not args.clip:
        smoke_test()
        return
    recording = torch.load(args.clip, map_location="cpu", weights_only=True)
    images = recording["images"]
    if images.ndim != 6:
        raise ValueError("recording images must be [B,T,V,3,H,W]")
    encoder = SharedVisualEncoder(num_cameras=images.shape[2]).eval()
    heads = OfflineHeads().eval()
    with torch.inference_mode():
        shared = encoder(images, recording.get("view_valid"))
        path, rgb = heads(shared)
    print("Untrained forward pass. Shared slots, waypoint predictions, RGB probe shapes:")
    print(tuple(shared.shape), tuple(path.shape), tuple(rgb.shape))


if __name__ == "__main__":
    main()
