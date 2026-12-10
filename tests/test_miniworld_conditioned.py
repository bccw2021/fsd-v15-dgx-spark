"""CPU tests on the actual upstream DiT, with no weights or GPU required.

Run in the existing depth environment (which provides upstream imports):
  docker exec -w /work fsd-miniworld-single-20261207 \
    .venvs/depth/bin/python tests/test_miniworld_conditioned.py
These synthetic tests establish implementation correctness, not image quality.
"""

from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "source" / "MiniWorld")]

import torch
from miniworld.miniworld import MiniWorldModel
from miniworld_conditioned import inject_uve_conditioner, pack_spatial_condition
from miniworld_sequential import sample_sequential


def tiny_net():
    torch.manual_seed(1907)
    net = MiniWorldModel(in_channels=4, hidden_size=32, cond_dim=8, depth=2, num_heads=4, patch_size=1, input_size=(2, 3), num_frames=5, cond_per_token=True, cond_dropout_prob=0.0, adaln_lora_dim=8)
    # The upstream fresh initializer deliberately zeros output and attention
    # gates. Nonzero weights are essential for a meaningful cache/gradient test.
    with torch.no_grad():
        for name, param in net.named_parameters():
            if "norm" in name and name.endswith("weight"):
                param.fill_(1)
            else:
                torch.nn.init.normal_(param, std=0.08)
    return net.eval()


def conditions():
    generator = torch.Generator().manual_seed(3207)
    pose = torch.randn(1, 5, 8, 2, 3, generator=generator)
    features = torch.randn(1, 5, 384, 2, 3, generator=generator)
    valid = torch.ones(1, 5, 1, 2, 3)
    valid[:, :, :, 0, 0] = 0
    return pose, features, valid


class MiniWorldConditionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_preserves_base_keys_and_zero_init_outputs(self):
        base = tiny_net()
        adapted = copy.deepcopy(base)
        old = {key: value.clone() for key, value in adapted.state_dict().items()}
        adapter = inject_uve_conditioner(adapted, bottleneck=8)
        for key, value in old.items():
            torch.testing.assert_close(adapted.state_dict()[key], value, rtol=0, atol=0)
        extra = set(adapted.state_dict()) - set(old)
        self.assertTrue(extra)
        self.assertTrue(all(key.startswith("pose_encoder.uve_conditioner.") for key in extra))
        self.assertTrue(all(p.requires_grad for p in adapter.parameters()))
        self.assertTrue(all(not p.requires_grad for name, p in adapted.named_parameters() if "uve_conditioner" not in name))
        pose, features, valid = conditions()
        packed = pack_spatial_condition(pose, features, valid)
        x = torch.randn(1, 4, 5, 2, 3)
        t = torch.full((1, 5), 0.4)
        with torch.no_grad():
            expected = base(x, t, pose, temporal_causal=True, chunk_size=2)
            actual = adapted(x, t, packed, temporal_causal=True, chunk_size=2)
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
            expected, _ = base.forward_with_cache(x[:, :, :2], t[:, :2], pose[:, :2], chunk_size=2)
            actual, _ = adapted.forward_with_cache(x[:, :, :2], t[:, :2], packed[:, :2], chunk_size=2)
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

    def test_frozen_base_checkpointed_gradients_and_resume(self):
        net = tiny_net()
        net.use_checkpoint = True
        adapter = inject_uve_conditioner(net, bottleneck=8)
        net.train()
        pose, features, valid = conditions()
        packed = pack_spatial_condition(pose, features, valid)
        optim = torch.optim.AdamW(adapter.parameters(), lr=1e-3)
        pred = net(torch.randn(1, 4, 5, 2, 3), torch.full((1, 5), 0.5), packed, temporal_causal=True, chunk_size=2)
        loss = (pred - 0.1).square().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(adapter.output_proj.weight.grad).all())
        self.assertGreater(float(adapter.output_proj.weight.grad.abs().sum()), 0)
        self.assertTrue(all(p.grad is None for name, p in net.named_parameters() if "uve_conditioner" not in name))
        optim.step()
        resumed = tiny_net()
        restored_adapter = inject_uve_conditioner(resumed, bottleneck=8)
        resumed.load_state_dict(net.state_dict(), strict=True)
        restored_optim = torch.optim.AdamW(restored_adapter.parameters(), lr=1e-3)
        restored_optim.load_state_dict(optim.state_dict())
        self.assertEqual(len(restored_optim.state), len(optim.state))
        for key, value in net.state_dict().items():
            torch.testing.assert_close(resumed.state_dict()[key], value, rtol=0, atol=0)

    def test_missing_pixels_and_resampling(self):
        net = tiny_net()
        adapter = inject_uve_conditioner(net, bottleneck=8)
        with torch.no_grad():
            adapter.output_proj.weight.normal_(std=0.1)
            adapter.output_proj.bias.fill_(0.3)
        features = torch.full((1, 5, 384, 4, 6), float("nan"))
        valid = torch.zeros(1, 5, 1, 4, 6)
        pose = torch.randn(1, 5, 8, 2, 3)
        packed = pack_spatial_condition(pose, features, valid)
        self.assertTrue(torch.isfinite(packed).all())
        self.assertEqual(tuple(packed.shape), (1, 5, 393, 2, 3))
        torch.testing.assert_close(net.pose_encoder(packed, 1, 5), net.pose_encoder(pose, 1, 5), rtol=0, atol=0)
        constant = torch.full_like(features, 2.0)
        resized = pack_spatial_condition(pose, constant, torch.ones_like(valid))
        torch.testing.assert_close(resized[:, :, 8:-1], torch.full((1, 5, 384, 2, 3), 2.0))

    def test_bfloat16_validity_does_not_promote_pose_modulation(self):
        net = tiny_net()
        original_pose_encoder = net.pose_encoder
        adapter = inject_uve_conditioner(net, bottleneck=8)
        pose, features, valid = conditions()
        self.assertEqual(valid.dtype, torch.float32)
        packed = pack_spatial_condition(pose, features, valid)
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            original = original_pose_encoder(pose, 1, 5)
            delta = adapter(features, valid)
            adapted = net.pose_encoder(packed, 1, 5)
        # Comparing values after float() alone misses the earlier promotion bug.
        self.assertEqual(original.dtype, torch.bfloat16)
        self.assertEqual(delta.dtype, original.dtype)
        self.assertEqual(adapted.dtype, original.dtype)
        torch.testing.assert_close(adapted, original, rtol=0, atol=0)

    def test_uve_affects_model_and_joint_cfg_drops_it(self):
        net = tiny_net()
        adapter = inject_uve_conditioner(net, bottleneck=8)
        with torch.no_grad():
            adapter.output_proj.weight.normal_(std=0.08)
        pose, features, valid = conditions()
        first = pack_spatial_condition(pose, features, valid)
        second = pack_spatial_condition(pose, features.flip(2), valid)
        x = torch.randn(1, 4, 5, 2, 3)
        t = torch.full((1, 5), 0.5)
        a, _ = net.forward_with_cache(x, t, first, chunk_size=2)
        b, _ = net.forward_with_cache(x, t, second, chunk_size=2)
        self.assertGreater(float((a - b).abs().max()), 1e-6)
        drop = torch.ones(1, dtype=torch.bool)
        a, _ = net.forward_with_cache(x, t, first, chunk_size=2, cond_drop=drop)
        b, _ = net.forward_with_cache(x, t, second, chunk_size=2, cond_drop=drop)
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_sequential_cache_matches_full_prefix_with_cfg_and_tail(self):
        net = tiny_net()
        adapter = inject_uve_conditioner(net, bottleneck=8)
        with torch.no_grad():
            adapter.output_proj.weight.normal_(std=0.08)
        net.eval()
        packed = pack_spatial_condition(*conditions())
        generator = torch.Generator().manual_seed(991)
        initial = torch.randn(1, 4, 1, 2, 3, generator=generator)
        noise = torch.randn(1, 4, 5, 2, 3, generator=generator)
        initial_copy, packed_copy, noise_copy = initial.clone(), packed.clone(), noise.clone()
        for scale in (1.0, 1.7):
            options = dict(steps=3, chunk_size=2, noise=noise, cfg_scale=scale, timestep_shift=2.667)
            cached = sample_sequential(net, initial, packed, use_cache=True, **options)
            reference = sample_sequential(net, initial, packed, use_cache=False, **options)
            torch.testing.assert_close(cached.latents, reference.latents, rtol=2e-5, atol=2e-5)
            torch.testing.assert_close(cached.latents[:, :, :1], initial, rtol=0, atol=0)
            self.assertEqual([item["new_rgb_frames"] for item in cached.metadata["chunks"]], [4, 8, 4])
            self.assertEqual([item["denoise_steps"] for item in cached.metadata["chunks"]], [3, 3, 3])
            self.assertFalse(cached.metadata["matches_upstream_async"])
            self.assertEqual(cached.metadata["model_forward_calls"], 12 * (1 if scale == 1 else 2))
        torch.testing.assert_close(initial, initial_copy, rtol=0, atol=0)
        torch.testing.assert_close(packed, packed_copy, rtol=0, atol=0)
        torch.testing.assert_close(noise, noise_copy, rtol=0, atol=0)

    def test_oracle_velocity_reaches_known_clean_endpoint(self):
        # Independent oracle catches a shared sign error that cache-vs-reference
        # agreement cannot detect. Upstream target is clean - noise.
        generator = torch.Generator().manual_seed(47)
        noise = torch.randn(1, 4, 5, 2, 3, generator=generator)
        clean = torch.randn(1, 4, 5, 2, 3, generator=generator)

        class Oracle(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("velocity", clean - noise)

            def forward_with_cache(self, x, t, y, *, current_position_offset=0, **kwargs):
                return self.velocity[:, :, current_position_offset:current_position_offset + x.shape[2]], None

        net = Oracle().eval()
        cond = torch.zeros(1, 5, 1, 2, 3)
        for steps, shift in ((1, 1.0), (3, 2.667), (7, 1.0)):
            result = sample_sequential(net, clean[:, :, :1], cond, noise=noise, steps=steps, timestep_shift=shift, use_cache=False)
            torch.testing.assert_close(result.latents, clean, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
