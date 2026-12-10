"""CPU path/oracle, causal-prefix and actual UVE+LoRA gradient checks."""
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
import miniworld_prior_bridge_training as training
from miniworld_causal_warm_start import _ScaledNoiseTimeNet


def fixture():
    generator = torch.Generator().manual_seed(71)
    sample = {"target_latents": torch.randn(2, 4, 3, 2, 3, generator=generator),
              "initial_latent": torch.randn(2, 4, 1, 2, 3, generator=generator)}
    condition = torch.randn(2, 3, 8, 2, 3, generator=generator)
    prior = torch.randn(2, 4, 3, 2, 3, generator=generator)
    return sample, condition, prior


class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        self.values = nn.Parameter(torch.full((1, 4, 3, 2, 3), .2))
        self.calls = []

    def forward(self, x, t, condition):
        self.calls.append((x.detach().clone(), t.detach().clone(), condition.detach().clone()))
        return self.values[:, :, :x.shape[2]].expand_as(x)


class OracleNet(nn.Module):
    def __init__(self, velocity):
        super().__init__()
        self.velocity = velocity
        self.times = []

    def forward_with_cache(self, x, ts, condition, **kwargs):
        self.times.append(ts.clone())
        return self.velocity, None


class PathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        sample, _, prior = fixture()
        self.clean = sample["target_latents"][:, :, 1:2]
        self.noise = sample["target_latents"][:, :, 2:3]
        self.prior = prior[:, :, 1:2]

    def path(self, mode, s, **kwargs):
        return training.flow_path(self.clean, self.noise, s, mode=mode,
                                  static_prior=self.prior if mode == "bridge" else None, **kwargs)

    def test_both_endpoints_and_legacy_time_targets(self):
        for mode in training.MODES:
            clean, velocity, time0 = self.path(mode, torch.zeros(2))
            endpoint, _, time1 = self.path(mode, torch.ones(2))
            torch.testing.assert_close(clean, self.clean, rtol=0, atol=0)
            torch.testing.assert_close(time0, torch.zeros(2), rtol=0, atol=0)
            torch.testing.assert_close(time1, torch.full((2,), .5), rtol=0, atol=0)
            expected_endpoint = .5 * (self.prior if mode == "bridge" else self.clean) + .5 * self.noise
            expected_velocity = ((self.clean - expected_endpoint) / .5 if mode == "bridge"
                                 else self.clean - self.noise)
            torch.testing.assert_close(endpoint, expected_endpoint, rtol=0, atol=0)
            torch.testing.assert_close(velocity, expected_velocity, rtol=0, atol=0)

    def test_existing_proxy_and_descending_euler_oracle_recover_clean(self):
        schedule = torch.linspace(1., 0., 9)
        schedule = 2.667 * schedule / (1 + 1.667 * schedule)
        for mode in training.MODES:
            endpoint, velocity, _ = self.path(mode, torch.ones(2))
            oracle = OracleNet(velocity).eval()
            scaled = _ScaledNoiseTimeNet(oracle, .5)
            result = endpoint.clone()
            wrong_sign, missing_scale = endpoint.clone(), endpoint.clone()
            for old, new in zip(schedule[:-1], schedule[1:]):
                ts = old.expand(2, 1)
                prediction, _ = scaled.forward_with_cache(result, ts, None)
                torch.testing.assert_close(oracle.times[-1], .5 * ts, rtol=0, atol=0)
                torch.testing.assert_close(prediction, .5 * velocity, rtol=0, atol=0)
                result -= (new - old) * prediction
                wrong_sign += (new - old) * prediction
                missing_scale -= (new - old) * velocity
            torch.testing.assert_close(result, self.clean, rtol=1e-5, atol=1e-6)
            self.assertGreater(float((wrong_sign - self.clean).abs().max()), .1)
            self.assertGreater(float((missing_scale - self.clean).abs().max()), .1)

    def test_time_derivative_has_negative_target_velocity(self):
        s = torch.tensor([.3, .7]); ds = 1e-3
        for mode in training.MODES:
            first, velocity, _ = self.path(mode, s)
            second, _, _ = self.path(mode, s + ds)
            derivative = (second - first) / (.5 * ds)
            torch.testing.assert_close(derivative, -velocity, rtol=2e-3, atol=1e-3)

    def test_path_rejects_invalid_times_rho_and_prior(self):
        for s in (torch.tensor([-1., .2]), torch.tensor([.5, 1.001]),
                  torch.tensor([float("nan"), .3]), torch.tensor([float("inf"), .3]),
                  torch.zeros(2, 1), torch.zeros(2, dtype=torch.float64)):
            with self.assertRaises(ValueError): self.path("bridge", s)
        for rho in (0, .25, 1., float("nan"), float("inf"), True, ".5"):
            with self.assertRaises(ValueError): self.path("bridge", torch.ones(2), rho=rho)
        for prior in (None, self.prior[:, :, :, :, :1], self.prior.half(), torch.full_like(self.prior, float("nan"))):
            with self.assertRaises(ValueError):
                training.flow_path(self.clean, self.noise, torch.ones(2), mode="bridge", static_prior=prior)
        with self.assertRaises(ValueError):
            training.flow_path(self.clean, self.noise, torch.ones(2), mode="low_t", static_prior=self.prior)
        with self.assertRaises(ValueError): self.path("other", torch.ones(2))
        with self.assertRaises(ValueError):
            training.flow_path(self.clean, torch.full_like(self.noise, float("inf")), torch.ones(2), mode="low_t")


class LossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def loss(self, net, sample, condition, prior, *, mode="bridge", step=0, seed=17, **kwargs):
        with patch.object(training, "forward_causal_prefix", side_effect=lambda n, x, t, c: n(x, t, c)):
            return training.prior_bridge_flow_loss(net, sample, condition, seed, mode=mode, step=step,
                static_prior=prior, device="cpu", **kwargs)

    def test_exact_shared_noise_time_loss_and_alternating_prefixes(self):
        sample, condition, prior = fixture()
        for step in range(4):
            current = step % 2 + 1
            clean = sample["target_latents"][:, :, current:current + 1]
            generator = torch.Generator().manual_seed(17)
            noise = torch.randn(clean.shape, generator=generator)
            s = torch.sigmoid(torch.randn(2, generator=generator))
            s = 2.667 * s / (1 + 1.667 * s)
            times = []
            for mode in training.MODES:
                net = Probe()
                loss = self.loss(net, sample, condition, prior if mode == "bridge" else None, mode=mode, step=step)
                x, t, used_condition = net.calls[0]
                expected, velocity, expected_time = training.flow_path(clean, noise, s, mode=mode,
                    static_prior=prior[:, :, current:current + 1] if mode == "bridge" else None)
                self.assertEqual(x.shape[2], current + 1)
                torch.testing.assert_close(x[:, :, :1], sample["initial_latent"], rtol=0, atol=0)
                torch.testing.assert_close(x[:, :, current:current + 1], expected, rtol=0, atol=0)
                torch.testing.assert_close(t[:, :current], torch.zeros_like(t[:, :current]), rtol=0, atol=0)
                torch.testing.assert_close(t[:, current], expected_time, rtol=0, atol=0)
                torch.testing.assert_close(used_condition, condition[:, :current + 1], rtol=0, atol=0)
                if current == 2:
                    torch.testing.assert_close(x[:, :, 1:2], sample["target_latents"][:, :, 1:2], rtol=0, atol=0)
                torch.testing.assert_close(loss, (.2 - velocity).square().mean(), rtol=0, atol=0)
                self.assertEqual(loss.dtype, torch.float32)
                times.append(t)
            torch.testing.assert_close(times[0], times[1], rtol=0, atol=0)

    def test_future_fields_and_unused_slots_do_not_change_loss_or_inputs(self):
        sample, condition, prior = fixture()
        for mode in training.MODES:
            for step in (0, 1):
                net = Probe()
                a = self.loss(net, sample, condition, prior if mode == "bridge" else None, mode=mode, step=step)
                changed = copy.deepcopy(sample); changed_prior = prior.clone(); changed_condition = condition.clone()
                changed["target_latents"][:, :, 0] = float("nan")
                changed_prior[:, :, 0] = float("nan")
                changed["future_rgb"] = object(); changed["future_speed"] = object()
                if step == 0:
                    changed["target_latents"][:, :, 2] = float("nan")
                    changed_prior[:, :, 2] = float("nan")
                    changed_condition[:, 2] = float("nan")
                else:
                    changed_prior[:, :, 1] = float("nan")
                b = self.loss(net, changed, changed_condition, changed_prior if mode == "bridge" else None, mode=mode, step=step)
                torch.testing.assert_close(a, b, rtol=0, atol=0)
                for first, second in zip(net.calls[0], net.calls[1]):
                    torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_observed_seed_is_used_even_when_label_and_prior_seed_disagree(self):
        sample, condition, prior = fixture()
        sample["target_latents"][:, :, 0] = 500.
        prior[:, :, 0] = -700.
        for step in (0, 1):
            net = Probe(); self.loss(net, sample, condition, prior, step=step)
            torch.testing.assert_close(net.calls[0][0][:, :, :1], sample["initial_latent"], rtol=0, atol=0)

    def test_only_current_prediction_is_scored_and_all_data_are_detached(self):
        sample, condition, prior = fixture()
        for value in (*sample.values(), condition, prior): value.requires_grad_()
        for mode in training.MODES:
            for step in (0, 1):
                net = Probe()
                self.loss(net, sample, condition, prior if mode == "bridge" else None, mode=mode, step=step).backward()
                current = step % 2 + 1; gradient = net.values.grad
                self.assertTrue(torch.isfinite(gradient).all())
                self.assertGreater(float(gradient[:, :, current].abs().sum()), 0)
                for slot in set(range(3)) - {current}:
                    torch.testing.assert_close(gradient[:, :, slot], torch.zeros_like(gradient[:, :, slot]), rtol=0, atol=0)
                for value in (*sample.values(), condition, prior): self.assertIsNone(value.grad)

    def test_same_seed_is_reproducible_without_mutating_global_rng(self):
        sample, condition, prior = fixture()
        original = torch.get_rng_state().clone()
        a = self.loss(Probe(), sample, condition, prior, seed=9)
        b = self.loss(Probe(), sample, condition, prior, seed=9)
        c = self.loss(Probe(), sample, condition, prior, seed=10)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertNotEqual(float(a.detach()), float(c.detach()))
        torch.testing.assert_close(torch.get_rng_state(), original, rtol=0, atol=0)

    def test_invalid_configuration_active_values_and_network_output_fail(self):
        sample, condition, prior = fixture()
        for step in (-1, .5, True):
            with self.assertRaises(ValueError): self.loss(Probe(), sample, condition, prior, step=step)
        for seed in (-1, .5, True, 2**63):
            with self.assertRaises(ValueError): self.loss(Probe(), sample, condition, prior, seed=seed)
        for shift in (0., -1., float("inf"), float("nan"), True):
            with self.assertRaises(ValueError): self.loss(Probe(), sample, condition, prior, timestep_shift=shift)
        for value in (None, prior[:, :, :2], prior.half(), torch.full_like(prior, float("inf"))):
            with self.assertRaises(ValueError): self.loss(Probe(), sample, condition, value)
        with self.assertRaises(ValueError): self.loss(Probe(), sample, condition, prior, mode="low_t")
        for field, index in (("target_latents", 1), ("initial_latent", 0)):
            changed = copy.deepcopy(sample); changed[field][:, :, index] = float("nan")
            with self.assertRaises(ValueError): self.loss(Probe(), changed, condition, prior)
        changed = condition.clone(); changed[:, 1] = float("nan")
        with self.assertRaises(ValueError): self.loss(Probe(), sample, changed, prior)
        changed = copy.deepcopy(sample); changed["initial_latent"] = changed["initial_latent"][:, :, :, :, :1]
        with self.assertRaises(ValueError): self.loss(Probe(), changed, condition, prior)
        with self.assertRaises(ValueError): self.loss(Probe(), sample, condition[:, :2], prior)
        for output in (None, torch.zeros(1), torch.full((2, 4, 2, 2, 3), float("nan"))):
            with patch.object(training, "forward_causal_prefix", return_value=output):
                with self.assertRaises(ValueError):
                    training.prior_bridge_flow_loss(None, sample, condition, 17, mode="bridge", step=0,
                                                   static_prior=prior, device="cpu")


class ActualDiTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def model(self):
        from miniworld.miniworld import MiniWorldModel
        torch.manual_seed(125)
        net = MiniWorldModel(in_channels=4, hidden_size=32, cond_dim=8, depth=2,
            num_heads=4, patch_size=1, input_size=(2, 3), num_frames=3,
            cond_per_token=True, cond_dropout_prob=0., adaln_lora_dim=8,
            use_checkpoint=True)
        with torch.no_grad():
            for name, parameter in net.named_parameters():
                if "norm" in name and name.endswith("weight"): parameter.fill_(1)
                else: parameter.normal_(std=.08)
        return net

    def test_actual_checkpointed_gradients_update_only_uve_and_lora_for_both_arms(self):
        from miniworld_conditioned import inject_uve_conditioner, pack_spatial_condition
        from miniworld_lora import inject_attention_lora
        sample, pose, prior = fixture()
        condition = pack_spatial_condition(pose, torch.randn(2, 3, 7, 2, 3), torch.ones(2, 3, 1, 2, 3))
        for mode in training.MODES:
            net = self.model()
            uve = inject_uve_conditioner(net, feature_channels=7, bottleneck=8)
            lora = inject_attention_lora(net, rank=8, alpha=8)
            trainable = [*uve.parameters(), *lora.parameters()]
            self.assertEqual({id(p) for p in net.parameters() if p.requires_grad}, {id(p) for p in trainable})
            frozen = {name: p.detach().clone() for name, p in net.named_parameters() if not p.requires_grad}
            optimizer = torch.optim.AdamW(trainable, lr=1e-3)
            for step in (0, 1):
                optimizer.zero_grad(set_to_none=True)
                loss = training.prior_bridge_flow_loss(net, sample, condition, 18 + step,
                    mode=mode, step=step, static_prior=prior if mode == "bridge" else None, device="cpu")
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable))
                self.assertGreater(float(uve.output_proj.weight.grad.abs().sum()), 0)
                self.assertGreater(sum(float(delta.B.grad.abs().sum()) for delta in lora.adapters.values()), 0)
                optimizer.step()
            self.assertGreater(sum(float(delta.A.grad.abs().sum()) for delta in lora.adapters.values()), 0)
            for name, parameter in net.named_parameters():
                if name in frozen:
                    self.assertIsNone(parameter.grad)
                    torch.testing.assert_close(parameter, frozen[name], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
