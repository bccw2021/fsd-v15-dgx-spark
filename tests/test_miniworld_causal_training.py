"""CPU-only matched-context loss, gradient, prefix and actual DiT equivalence tests."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "source/MiniWorld")]

import torch
from torch import nn
import miniworld_causal_training as training


def fixture():
    g = torch.Generator().manual_seed(71)
    sample = {"target_latents": torch.randn(2, 4, 3, 2, 3, generator=g),
              "initial_latent": torch.randn(2, 4, 1, 2, 3, generator=g)}
    cond = torch.randn(2, 3, 8, 2, 3, generator=g)
    return sample, cond


class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        self.values = nn.Parameter(torch.full((1, 4, 3, 2, 3), .2))
        self.calls = []

    def forward(self, x, t, cond):
        self.calls.append((x.detach().clone(), t.detach().clone(), cond.detach().clone()))
        return self.values[:, :, :x.shape[2]].expand_as(x)


def probe_forward(net, x, t, cond):
    return net(x, t, cond)


class MatchedLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def loss(self, net, sample, cond, task=0, seed=17, **kwargs):
        with patch.object(training, "forward_causal_prefix", side_effect=probe_forward):
            return training.matched_flow_loss(net, sample, cond, seed, task, device="cpu", **kwargs)

    def test_exact_noising_sign_time_context_and_prefix(self):
        sample, cond = fixture()
        for task in (0, 1):
            net = Probe()
            loss = self.loss(net, sample, cond, task)
            x, t, used_cond = net.calls[-1]
            current = task + 1
            self.assertEqual(x.shape[2], current + 1)
            torch.testing.assert_close(x[:, :, :1], sample["initial_latent"], rtol=0, atol=0)
            torch.testing.assert_close(t[:, :current], torch.zeros_like(t[:, :current]), rtol=0, atol=0)
            self.assertTrue(torch.all((t[:, current] > 0) & (t[:, current] < 1)))
            torch.testing.assert_close(used_cond, cond[:, :current + 1], rtol=0, atol=0)
            if task == 1:
                torch.testing.assert_close(x[:, :, 1:2], sample["target_latents"][:, :, 1:2], rtol=0, atol=0)
            clean = sample["target_latents"][:, :, current:current + 1]
            g = torch.Generator().manual_seed(17)
            noise = torch.randn(clean.shape, generator=g)
            time = torch.sigmoid(torch.randn(2, generator=g))
            time = 2.667 * time / (1 + 1.667 * time)
            torch.testing.assert_close(t[:, current], time, rtol=0, atol=0)
            expected = (1 - time[:, None, None, None, None]) * clean + time[:, None, None, None, None] * noise
            torch.testing.assert_close(x[:, :, current:current + 1], expected, rtol=0, atol=0)
            torch.testing.assert_close(loss, (.2 - (clean - noise)).square().mean(), rtol=0, atol=0)
            self.assertEqual(loss.dtype, torch.float32)

    def test_gradients_only_score_current_prediction(self):
        sample, cond = fixture()
        sample["target_latents"].requires_grad_()
        sample["initial_latent"].requires_grad_()
        for task in (0, 1):
            net = Probe()
            self.loss(net, sample, cond, task).backward()
            grad = net.values.grad
            current = task + 1
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(float(grad[:, :, current].abs().sum()), 0)
            torch.testing.assert_close(grad[:, :, :current], torch.zeros_like(grad[:, :, :current]), rtol=0, atol=0)
            if current == 1:
                torch.testing.assert_close(grad[:, :, 2:], torch.zeros_like(grad[:, :, 2:]), rtol=0, atol=0)
        self.assertIsNone(sample["target_latents"].grad)
        self.assertIsNone(sample["initial_latent"].grad)

    def test_future_target_and_condition_values_are_never_used_by_task_zero(self):
        sample, cond = fixture()
        net = Probe()
        baseline = self.loss(net, sample, cond)
        altered = copy.deepcopy(sample)
        altered["target_latents"][:, :, 0] = float("nan")
        altered["target_latents"][:, :, 2] = float("nan")
        altered_cond = cond.clone(); altered_cond[:, 2] = float("nan")
        result = self.loss(net, altered, altered_cond)
        torch.testing.assert_close(result, baseline, rtol=0, atol=0)
        for left, right in zip(net.calls[0], net.calls[1]):
            torch.testing.assert_close(left, right, rtol=0, atol=0)

    def test_default_task_is_local_seeded_and_covers_both_tasks(self):
        sample, cond = fixture()
        lengths = set()
        original_rng = torch.get_rng_state().clone()
        for seed in range(10):
            first, second = Probe(), Probe()
            a, b = self.loss(first, sample, cond, None, seed), self.loss(second, sample, cond, None, seed)
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            lengths.add(first.calls[0][0].shape[2])
        self.assertEqual(lengths, {2, 3})
        torch.testing.assert_close(torch.get_rng_state(), original_rng, rtol=0, atol=0)

    def test_invalid_shapes_parameters_and_active_nonfinite_values_fail(self):
        sample, cond = fixture()
        for task in (-1, 2, True, .5):
            with self.assertRaises(ValueError): self.loss(Probe(), sample, cond, task)
        for shift in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError): self.loss(Probe(), sample, cond, timestep_shift=shift)
        bad = copy.deepcopy(sample); bad["target_latents"] = bad["target_latents"][:, :, :2]
        with self.assertRaises(ValueError): self.loss(Probe(), bad, cond)
        bad = copy.deepcopy(sample); bad["initial_latent"] = bad["initial_latent"][:, :, :, :, :2]
        with self.assertRaises(ValueError): self.loss(Probe(), bad, cond)
        with self.assertRaises(ValueError): self.loss(Probe(), sample, cond[:, :2])
        for field, index in (("target_latents", 1), ("initial_latent", 0)):
            bad = copy.deepcopy(sample); bad[field][:, :, index] = float("nan")
            with self.assertRaises(ValueError): self.loss(Probe(), bad, cond)
        bad_cond = cond.clone(); bad_cond[:, 1] = float("inf")
        with self.assertRaises(ValueError): self.loss(Probe(), sample, bad_cond)


class ActualDiTPrefixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        from miniworld.miniworld import MiniWorldModel
        cls.model_class = MiniWorldModel

    def model(self, checkpointed=False):
        torch.manual_seed(125)
        net = self.model_class(in_channels=4, hidden_size=32, cond_dim=8, depth=2,
            num_heads=4, patch_size=1, input_size=(2, 3), num_frames=3,
            cond_per_token=True, cond_dropout_prob=0., adaln_lora_dim=8,
            use_checkpoint=checkpointed)
        with torch.no_grad():
            for name, parameter in net.named_parameters():
                if "norm" in name and name.endswith("weight"): parameter.fill_(1)
                else: parameter.normal_(std=.08)
        return net

    def test_full_prefix_matches_original_forward_and_parameter_gradients(self):
        sample, cond = fixture()
        x = sample["target_latents"]
        times = torch.tensor([[0., 0., .3], [0., 0., .7]])
        for checkpointed in (False, True):
            net = self.model(checkpointed)
            other = copy.deepcopy(net)
            expected = net(x, times, cond, temporal_causal=True, chunk_size=2,
                           cond_drop=torch.zeros(2, dtype=torch.bool))
            result = training.forward_causal_prefix(other, x, times, cond)
            torch.testing.assert_close(result, expected, rtol=1e-6, atol=1e-7)
            expected.square().mean().backward(); result.square().mean().backward()
            for (name, p), (other_name, q) in zip(net.named_parameters(), other.named_parameters()):
                self.assertEqual(name, other_name)
                if p.grad is None: self.assertIsNone(q.grad)
                else: torch.testing.assert_close(q.grad, p.grad, rtol=1e-5, atol=1e-7)

    def test_short_prefix_matches_causal_full_prefix_and_streaming_forward(self):
        sample, cond = fixture()
        net = self.model().eval()
        x = sample["target_latents"]
        times = torch.tensor([[0., .3, .8], [0., .7, .2]])
        original_size = tuple(net.x_embedder.input_size)
        result = training.forward_causal_prefix(net, x[:, :, :2], times[:, :2], cond[:, :2])
        full = net(x, times, cond, temporal_causal=True, chunk_size=2)
        streaming, _ = net.forward_with_cache(x[:, :, :2], times[:, :2], cond[:, :2], chunk_size=2)
        torch.testing.assert_close(result, full[:, :, :2], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(result, streaming, rtol=1e-5, atol=1e-6)
        self.assertEqual(tuple(net.x_embedder.input_size), original_size)

    def test_actual_loss_trains_adapter_through_checkpointed_short_and_full_prefix(self):
        from miniworld_conditioned import inject_uve_conditioner, pack_spatial_condition
        sample, pose = fixture()
        net = self.model(checkpointed=True)
        adapter = inject_uve_conditioner(net, feature_channels=7, bottleneck=8)
        cond = pack_spatial_condition(pose, torch.randn(2, 3, 7, 2, 3), torch.ones(2, 3, 1, 2, 3))
        for task in (0, 1):
            net.zero_grad(set_to_none=True)
            loss = training.matched_flow_loss(net, sample, cond, seed=17, context_task=task, device="cpu")
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(float(adapter.output_proj.weight.grad.abs().sum()), 0)
            self.assertTrue(all(p.grad is None for name, p in net.named_parameters() if "uve_conditioner" not in name))

    def test_task_zero_future_label_changes_leave_actual_loss_and_gradients_identical(self):
        sample, cond = fixture()
        changed = copy.deepcopy(sample)
        changed["target_latents"][:, :, 0] = float("nan")
        changed["target_latents"][:, :, 2] = float("nan")
        changed_cond = cond.clone(); changed_cond[:, 2] = float("nan")
        original = self.model(checkpointed=True)
        modified = copy.deepcopy(original)
        a = training.matched_flow_loss(original, sample, cond, 17, 0, device="cpu")
        b = training.matched_flow_loss(modified, changed, changed_cond, 17, 0, device="cpu")
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        a.backward(); b.backward()
        for p, q in zip(original.parameters(), modified.parameters()):
            if p.grad is None: self.assertIsNone(q.grad)
            else: torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
