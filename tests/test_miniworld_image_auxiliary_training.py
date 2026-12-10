"""CPU-only image/bridge boundaries and differentiable frozen Wan checks."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "source/MiniWorld")]
import torch
from torch import nn
import miniworld_image_auxiliary_training as image_training
import miniworld_prior_bridge_training as flow_training


def fixture():
    rng = torch.Generator().manual_seed(71)
    sample = {"target_latents": torch.randn(1, 4, 3, 2, 2, generator=rng),
              "initial_latent": torch.randn(1, 4, 1, 2, 2, generator=rng),
              "rgb": torch.randint(0, 256, (9, 32, 32, 3), dtype=torch.uint8, generator=rng)}
    condition = torch.randn(1, 3, 8, 2, 2, generator=rng)
    prior = torch.randn(1, 4, 3, 2, 2, generator=rng)
    return sample, condition, prior


class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        self.values = nn.Parameter(torch.full((1, 4, 3, 2, 2), .2))
        self.calls = []

    def forward(self, x, t, condition):
        self.calls.append(tuple(v.detach().clone() for v in (x, t, condition)))
        return self.values[:, :, :x.shape[2]].expand_as(x)


class TinyMetric(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(.7), requires_grad=False)
        self.calls = []
        self.eval()

    def forward(self, predicted, labels, normalize):
        assert normalize is False
        self.calls.append((predicted.detach().clone(), labels.detach().clone()))
        return ((predicted - labels).square() * self.weight).mean((1, 2, 3), keepdim=True)


class TinyDecoder(nn.Module):
    """Mock stream with real graph/cache dependence and the exact 1+4T map."""
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(.3), requires_grad=False)
        self.calls = []; self.ends = 0; self.eval()

    def decode_stream_begin(self, scale):
        self.index = 0; self.cache = None

    def decode_stream_step(self, z):
        self.calls.append((z.detach().clone(), torch.is_grad_enabled(), torch.is_inference_mode_enabled()))
        result = []
        for i in range(z.shape[2]):
            value = z[:, :3, i:i+1] * self.weight
            if self.cache is not None:
                value = value + self.cache
            self.cache = value.clone()
            rgb = torch.nn.functional.interpolate(value.squeeze(2), size=(32, 32), mode="nearest")
            result.append(rgb.unsqueeze(2).expand(-1, -1, 1 if self.index == 0 else 4, -1, -1))
            self.index += 1
        return torch.cat(result, dim=2)

    def decode_stream_end(self):
        self.cache = None; self.ends += 1


def vae_fixture():
    return SimpleNamespace(model=TinyDecoder(), scale=[torch.zeros(4), torch.ones(4)])


class AuxiliaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def loss(self, net, sample, condition, prior, *, step=0, seed=17, vae=None, metric=None, **kwargs):
        with patch.object(image_training, "forward_causal_prefix", side_effect=lambda n, x, t, c: n(x, t, c)):
            return image_training.bridge_image_flow_loss(net, sample, condition, seed, step=step,
                static_prior=prior, vae=vae or vae_fixture(), perceptual=metric or TinyMetric(), device="cpu", **kwargs)

    def test_exact_flow_pair_noise_time_and_plus_sign_clean_estimate(self):
        sample, condition, prior = fixture()
        for step in (0, 1, 1024, 1025):
            net = Probe(); decoder = vae_fixture()
            loss, metrics = self.loss(net, sample, condition, prior, step=step, vae=decoder,
                                      rgb_weight=0., perceptual_weight=0.)
            with patch.object(flow_training, "forward_causal_prefix", side_effect=lambda n, x, t, c: n(x, t, c)):
                control = flow_training.prior_bridge_flow_loss(net, sample, condition, 17,
                    step=step, mode="bridge", static_prior=prior, device="cpu")
            torch.testing.assert_close(loss, control, rtol=0, atol=0)
            for a, b in zip(net.calls[0], net.calls[1]): torch.testing.assert_close(a, b, rtol=0, atol=0)
            current = step % 2 + 1
            x, times, _ = net.calls[0]
            expected = x[:, :, current:current+1] + times[:, current, None, None, None, None] * .2
            torch.testing.assert_close(decoder.model.calls[1][0], expected, rtol=0, atol=0)
            self.assertEqual(metrics["raw_frame_indices"], list(range(1 + 4*(current-1), 5 + 4*(current-1))))
            self.assertEqual(metrics["current_slot"], current)
            self.assertEqual(metrics["image_weight"], 1.)
            json.dumps(metrics, allow_nan=False)

    def test_active_rgb_labels_and_decoder_prefix_exactly_match_slots(self):
        sample, condition, prior = fixture()
        sample["rgb"] = torch.arange(9, dtype=torch.uint8)[:, None, None, None].expand(9,32,32,3).clone()
        sample["target_latents"][:, :, 0] = 99
        prior[:, :, 0] = -99
        for step in (0, 1):
            decoder = vae_fixture(); metric = TinyMetric()
            self.loss(Probe(), sample, condition, prior, step=step, vae=decoder, metric=metric)
            warm, active = decoder.model.calls
            current = step + 1
            self.assertFalse(warm[1]); self.assertFalse(warm[2]); self.assertTrue(active[1])
            torch.testing.assert_close(warm[0][:, :, :1], sample["initial_latent"], rtol=0, atol=0)
            if current == 2:
                torch.testing.assert_close(warm[0][:, :, 1:], sample["target_latents"][:, :, 1:2], rtol=0, atol=0)
            expected = sample["rgb"][1+4*step:5+4*step].permute(0,3,1,2).float()/127.5-1
            torch.testing.assert_close(metric.calls[0][1], expected, rtol=0, atol=0)
            self.assertEqual(decoder.model.ends, 1); self.assertIsNone(decoder.model.cache)

    def test_inactive_future_and_observed_rgb_labels_do_not_affect_task_zero(self):
        sample, condition, prior = fixture(); net = Probe()
        a, am = self.loss(net, sample, condition, prior)
        changed = copy.deepcopy(sample); cp = prior.clone(); cc = condition.clone()
        changed["target_latents"][:, :, 0] = float("nan")
        changed["target_latents"][:, :, 2] = float("nan")
        cp[:, :, 0] = float("nan"); cp[:, :, 2] = float("nan"); cc[:, 2] = float("nan")
        changed["rgb"][0] = 0; changed["rgb"][5:] = 255
        changed["future_speed"] = object(); changed["future_rgb"] = object()
        b, bm = self.loss(net, changed, cc, cp)
        torch.testing.assert_close(a,b,rtol=0,atol=0); self.assertEqual(am,bm)
        for first, second in zip(net.calls[0], net.calls[1]): torch.testing.assert_close(first,second,rtol=0,atol=0)

    def test_only_current_prediction_grad_and_all_labels_and_frozen_weights_detached(self):
        sample, condition, prior = fixture()
        for v in (sample["target_latents"],sample["initial_latent"],condition,prior): v.requires_grad_()
        for step in (0,1):
            net=Probe(); decoder=vae_fixture(); metric=TinyMetric()
            total, _ = self.loss(net,sample,condition,prior,step=step,vae=decoder,metric=metric)
            total.backward(); grad=net.values.grad; current=step+1
            self.assertTrue(torch.isfinite(grad).all()); self.assertGreater(float(grad[:,:,current].abs().sum()),0)
            for other in set(range(3))-{current}: self.assertEqual(float(grad[:,:,other].abs().sum()),0)
            for value in (sample["target_latents"],sample["initial_latent"],condition,prior,
                          decoder.model.weight,metric.weight): self.assertIsNone(value.grad)

    def test_lpips_clamp_does_not_block_out_of_range_rgb_gradient(self):
        predicted=torch.full((1,3,4,32,32),2.,requires_grad=True)
        labels=torch.zeros_like(predicted); metric=TinyMetric()
        rgb, perceptual=image_training.image_losses(predicted,labels,metric)
        self.assertEqual(float(metric.calls[0][0].max()),1.)
        (rgb+perceptual).backward()
        self.assertTrue(torch.all(predicted.grad > 0)); self.assertIsNone(metric.weight.grad)

    def test_local_rng_and_stream_state_reset(self):
        sample, condition, prior=fixture(); decoder=vae_fixture(); metric=TinyMetric(); net=Probe()
        state=torch.get_rng_state().clone()
        a, am=self.loss(net,sample,condition,prior,vae=decoder,metric=metric)
        b, bm=self.loss(net,sample,condition,prior,vae=decoder,metric=metric)
        torch.testing.assert_close(a,b,rtol=0,atol=0); self.assertEqual(am,bm)
        torch.testing.assert_close(torch.get_rng_state(),state,rtol=0,atol=0)
        self.assertEqual(decoder.model.ends,2); self.assertIsNone(decoder.model.cache)

    def test_invalid_precision_frozen_state_labels_prior_time_and_gradmode_rejected(self):
        sample, condition, prior=fixture()
        for key,value in (("rgb_weight",-1),("perceptual_weight",float("nan")),("rho",.25),
                          ("timestep_shift",0),("step",-1),("seed",True)):
            with self.assertRaises(ValueError): self.loss(Probe(),sample,condition,prior,**{key:value})
        for change in ("train","grad","half","scale"):
            vae=vae_fixture()
            if change=="train": vae.model.train()
            elif change=="grad": vae.model.weight.requires_grad_()
            elif change=="half": vae.model.half()
            else: vae.scale=[x.half() for x in vae.scale]
            with self.assertRaises(ValueError): self.loss(Probe(),sample,condition,prior,vae=vae)
        changed=copy.deepcopy(sample);changed["rgb"]=changed["rgb"].float()
        with self.assertRaises(ValueError): self.loss(Probe(),changed,condition,prior)
        with self.assertRaises(ValueError): self.loss(Probe(),sample,condition,prior.half())
        with torch.no_grad():
            with self.assertRaises(ValueError): self.loss(Probe(),sample,condition,prior)
        vae=vae_fixture()
        with patch.object(vae.model,"decode_stream_step",side_effect=RuntimeError("decoder failure")):
            with self.assertRaises(RuntimeError): self.loss(Probe(),sample,condition,prior,vae=vae)
        self.assertEqual(vae.model.ends,1);self.assertIsNone(vae.model.cache)


class RealModuleGradientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_real_wan_and_checkpointed_dit_image_gradient_only_updates_uve_lora(self):
        from miniworld.vae.wan22_vae import WanVAE_
        from miniworld.miniworld import MiniWorldModel
        from miniworld_conditioned import inject_uve_conditioner,pack_spatial_condition
        from miniworld_lora import inject_attention_lora
        torch.manual_seed(125)
        net=MiniWorldModel(in_channels=4,hidden_size=32,cond_dim=8,depth=2,num_heads=4,
            patch_size=1,input_size=(2,2),num_frames=3,cond_per_token=True,cond_dropout_prob=0.,
            adaln_lora_dim=8,use_checkpoint=True)
        with torch.no_grad():
            for name,p in net.named_parameters():
                if "norm" in name and name.endswith("weight"): p.fill_(1)
                else:p.normal_(std=.08)
        uve=inject_uve_conditioner(net,feature_channels=7,bottleneck=8)
        lora=inject_attention_lora(net,rank=8,alpha=8)
        decoder=WanVAE_(dim=4,dec_dim=4,z_dim=4,dim_mult=[1,2,4,4],temperal_downsample=[False,True,True])
        decoder.eval().requires_grad_(False)
        vae=SimpleNamespace(model=decoder,scale=[torch.zeros(4),torch.ones(4)])
        metric=TinyMetric();sample,pose,prior=fixture()
        condition=pack_spatial_condition(pose,torch.randn(1,3,7,2,2),torch.ones(1,3,1,2,2))
        parameters=[*uve.parameters(),*lora.parameters()]
        self.assertEqual({id(p) for p in net.parameters() if p.requires_grad},{id(p) for p in parameters})
        for step in (0,1):
            net.zero_grad(set_to_none=True)
            # Set only the image loss gradient by subtracting the identically
            # sampled control flow; this proves the new path itself is live.
            total,metrics=image_training.bridge_image_flow_loss(net,sample,condition,18+step,step=step,
                static_prior=prior,vae=vae,perceptual=metric,device="cpu")
            control=flow_training.prior_bridge_flow_loss(net,sample,condition,18+step,step=step,
                mode="bridge",static_prior=prior,device="cpu")
            (total-control).backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters))
            self.assertGreater(float(uve.output_proj.weight.grad.abs().sum()),0)
            self.assertGreater(sum(float(a.B.grad.abs().sum()) for a in lora.adapters.values()),0)
            self.assertTrue(all(p.grad is None for p in decoder.parameters()))
            self.assertTrue(all(p.grad is None for p in net.parameters() if not p.requires_grad))
            self.assertIsNone(metric.weight.grad)
            self.assertFalse(hasattr(decoder,"_stream_scale"));self.assertTrue(all(v is None for v in decoder._feat_map))
        self.assertFalse(torch.cuda.is_initialized())


if __name__=="__main__": unittest.main(verbosity=2)
