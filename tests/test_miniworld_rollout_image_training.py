"""Tiny CPU contracts for observation-only eight-step, last-two-step gradients."""
from __future__ import annotations
import copy
import inspect
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"scripts"),str(ROOT/"source/MiniWorld")]
import torch
from torch import nn
import miniworld_rollout_image_training as training
import miniworld_prior_bridge_training as fm_training
from test_miniworld_image_auxiliary_training import fixture,vae_fixture,TinyMetric


class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        self.values=nn.Parameter(torch.linspace(.01,.18,18))
        self.calls=[]

    def forward(self,x,t,c):
        index=len(self.calls)
        self.calls.append({"x":x.detach().clone(),"t":t.detach().clone(),"condition":c.detach().clone(),
            "grad":torch.is_grad_enabled(),"input_requires_grad":x.requires_grad})
        # Current velocity depends on its current state and fixed preceding
        # latent. This makes the penultimate-to-final Jacobian test meaningful.
        condition=c.mean(2).unsqueeze(1)
        return self.values[index]+.1*x+.2*x[:,:,:-1].mean()+.03*condition


class RolloutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def generate(self,net,sample,condition,prior,slot,noise=None):
        noise=training.make_rollout_noise(sample["initial_latent"],17,device="cpu") if noise is None else noise
        with patch.object(training,"forward_causal_prefix",side_effect=lambda n,x,t,c:n(x,t,c)):
            return training.rollout_current_endpoint(net,sample["initial_latent"],condition,
                static_prior=prior,gaussian_noise=noise,current_slot=slot,device="cpu")

    def image(self,net,sample,condition,prior,slot,vae=None,metric=None):
        noise=training.make_rollout_noise(sample["initial_latent"],17,device="cpu")
        with patch.object(training,"forward_causal_prefix",side_effect=lambda n,x,t,c:n(x,t,c)):
            return training.rollout_image_losses(net,sample["initial_latent"],condition,
                static_prior=prior,gaussian_noise=noise,current_slot=slot,rgb_labels=sample["rgb"],
                vae=vae or vae_fixture(),perceptual=metric or TinyMetric(),device="cpu")

    def test_observation_api_has_no_label_argument_and_fixed_schedule(self):
        fields=set(inspect.signature(training.rollout_current_endpoint).parameters)
        self.assertEqual(fields,{"net","initial_latent","condition","static_prior","gaussian_noise","current_slot","device"})
        expected=torch.tensor([.5,.4745792872,.4444506166,.4081726354,.3636487592,.3077070995,.2353096877,.1379435192,0.])
        torch.testing.assert_close(training.actual_schedule(),expected,atol=6e-8,rtol=0)
        self.assertEqual((training.STEPS,training.GRADIENT_STEPS,training.RHO,training.TIMESTEP_SHIFT),(8,2,.5,2.667))

    def test_exact_eight_step_state_times_and_clean_prefix_for_each_task(self):
        sample,c,p=fixture();noise=training.make_rollout_noise(sample["initial_latent"],17,device="cpu")
        times=training.actual_schedule()
        for slot in (1,2):
            net=Probe();got=self.generate(net,sample,c,p,slot,noise)
            self.assertEqual(len(net.calls),8*slot)
            earlier=sample["initial_latent"][:,:,:0];count=0
            for current in range(1,slot+1):
                z=.5*p[:,:,current:current+1]+.5*noise[:,:,current:current+1]
                for index in range(8):
                    call=net.calls[count]
                    x=torch.cat((sample["initial_latent"],earlier,z),2)
                    torch.testing.assert_close(call["x"],x,rtol=0,atol=0)
                    torch.testing.assert_close(call["condition"],c[:,:current+1],rtol=0,atol=0)
                    self.assertTrue(torch.equal(call["t"][:,:current],torch.zeros(1,current)))
                    self.assertEqual(float(call["t"][0,current]),float(times[index]))
                    v=net.values.detach()[count]+.1*z+.2*x[:,:,:-1].mean()+.03*c[:,current:current+1].mean(2).unsqueeze(1)
                    z=z+(times[index]-times[index+1])*v;count+=1
                if current<slot:earlier=z
            torch.testing.assert_close(got.endpoint,z,rtol=0,atol=0)
            torch.testing.assert_close(got.generated_prefix,earlier,rtol=0,atol=0)

    def test_only_final_two_model_calls_receive_grad_with_penultimate_chain(self):
        sample,c,p=fixture()
        for slot in (1,2):
            net=Probe();got=self.generate(net,sample,c,p,slot)
            got.endpoint.sum().backward()
            expected=[False]*(8*slot-2)+[True,True]
            self.assertEqual([call["grad"] for call in net.calls],expected)
            self.assertFalse(net.calls[-2]["input_requires_grad"])
            self.assertTrue(net.calls[-1]["input_requires_grad"])
            nonzero=torch.nonzero(net.values.grad).flatten().tolist()
            self.assertEqual(nonzero,[8*slot-2,8*slot-1])
            times=training.actual_schedule();a,b=times[-3]-times[-2],times[-2]-times[-1]
            count=got.endpoint.numel()
            self.assertAlmostEqual(float(net.values.grad[8*slot-2]),float(count*a*(1+.1*b)),places=5)
            self.assertAlmostEqual(float(net.values.grad[8*slot-1]),float(count*b),places=5)
            self.assertFalse(got.generated_prefix.requires_grad)

    def test_task_one_ignores_condition_noise_prior_suffix_and_prior_seed(self):
        sample,c,p=fixture();noise=training.make_rollout_noise(sample["initial_latent"],17,device="cpu")
        first=Probe();a=self.generate(first,sample,c,p,1,noise);a.endpoint.sum().backward()
        cc=c.clone();pp=p.clone();nnn=noise.clone()
        cc[:,2]=float("nan");pp[:,:,0]=float("nan");pp[:,:,2]=float("nan")
        nnn[:,:,0]=float("nan");nnn[:,:,2]=float("nan")
        second=Probe();b=self.generate(second,sample,cc,pp,1,nnn);b.endpoint.sum().backward()
        torch.testing.assert_close(a.endpoint,b.endpoint,rtol=0,atol=0)
        torch.testing.assert_close(first.values.grad,second.values.grad,rtol=0,atol=0)
        self.assertEqual(a.metadata,b.metadata)

    def test_dit_and_frozen_vae_share_detached_generated_prefix_not_gt(self):
        sample,c,p=fixture();sample["target_latents"].fill_(123.)
        net=Probe();vae=vae_fixture();metric=TinyMetric()
        rgb,lpips,meta=self.image(net,sample,c,p,2,vae,metric)
        warm,active=vae.model.calls
        torch.testing.assert_close(warm[0],net.calls[8]["x"][:,:,:2],rtol=0,atol=0)
        self.assertFalse(warm[1]);self.assertFalse(warm[2]);self.assertTrue(active[1])
        self.assertFalse(torch.any(warm[0]==123.))
        self.assertEqual(meta["raw_frame_indices"],[5,6,7,8])
        expected=sample["rgb"][5:9].permute(0,3,1,2).float()/127.5-1
        torch.testing.assert_close(metric.calls[0][1],expected,rtol=0,atol=0)
        (rgb+lpips).backward()
        self.assertIsNone(vae.model.weight.grad);self.assertIsNone(metric.weight.grad)
        self.assertIsNone(vae.model.cache);self.assertEqual(vae.model.ends,1)

    def test_targets_inactive_rgb_and_future_fields_do_not_change_image_rollout(self):
        sample,c,p=fixture();changed=copy.deepcopy(sample)
        changed["target_latents"].fill_(float("nan"));changed["rgb"][0]=0;changed["rgb"][5:]=255
        changed["future_rgb"]=object();changed["future_speed"]=object()
        first,second=Probe(),Probe()
        a,b,am=self.image(first,sample,c,p,1);x,y,bm=self.image(second,changed,c,p,1)
        torch.testing.assert_close(a,x,rtol=0,atol=0);torch.testing.assert_close(b,y,rtol=0,atol=0)
        self.assertEqual(am,bm)
        (a+b).backward();(x+y).backward()
        torch.testing.assert_close(first.values.grad,second.values.grad,rtol=0,atol=0)

    def test_all_observation_prior_noise_condition_inputs_detached_and_rng_unchanged(self):
        sample,c,p=fixture();noise=training.make_rollout_noise(sample["initial_latent"],17,device="cpu")
        values=(sample["initial_latent"],sample["target_latents"],c,p,noise)
        for value in values:value.requires_grad_()
        copies=[v.detach().clone() for v in values];rng=torch.get_rng_state().clone()
        same=training.make_rollout_noise(sample["initial_latent"],17,device="cpu")
        torch.testing.assert_close(noise,same,rtol=0,atol=0)
        got=self.generate(Probe(),sample,c,p,2,noise);got.endpoint.sum().backward()
        for value,before in zip(values,copies):
            self.assertIsNone(value.grad);torch.testing.assert_close(value,before,rtol=0,atol=0)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))

    def test_original_fm_is_separate_teacher_path_and_loss_arithmetic(self):
        sample,c,p=fixture();changed=copy.deepcopy(sample);changed["target_latents"][:,:,1]+=5
        for value in (sample["target_latents"],sample["initial_latent"],c,p):value.requires_grad_()
        def run(s):
            net=Probe();vae=vae_fixture();metric=TinyMetric()
            with patch.object(training,"forward_causal_prefix",side_effect=lambda n,x,t,c:n(x,t,c)),\
                 patch.object(fm_training,"forward_causal_prefix",side_effect=lambda n,x,t,c:n(x,t,c)):
                loss,meta=training.bridge_fm_with_rollout_images(net,s,c,17,step=1,static_prior=p,
                    vae=vae,perceptual=metric,rgb_weight=.4,perceptual_weight=.7,device="cpu")
            return loss,meta,net,vae
        a,am,an,av=run(sample);b,bm,bn,bv=run(changed)
        self.assertNotEqual(am["flow_loss"],bm["flow_loss"])
        self.assertEqual(am["rgb_loss"],bm["rgb_loss"]);self.assertEqual(am["perceptual_loss"],bm["perceptual_loss"])
        torch.testing.assert_close(av.model.calls[0][0],bv.model.calls[0][0],rtol=0,atol=0)
        self.assertAlmostEqual(float(a.detach()),am["flow_loss"]+.4*am["rgb_loss"]+.7*am["perceptual_loss"],places=5)
        self.assertEqual(am["total_model_forward_calls"],17);self.assertEqual(am["total_gradient_model_forward_calls"],3)
        a.backward();self.assertTrue(torch.isfinite(an.values.grad).all())
        for value in (sample["target_latents"],sample["initial_latent"],c,p):self.assertIsNone(value.grad)

    def test_invalid_modes_slots_precision_and_frozen_decoder_rejected(self):
        sample,c,p=fixture()
        for slot in (0,3,True):
            with self.assertRaises(ValueError):self.generate(Probe(),sample,c,p,slot)
        for context in (torch.no_grad(),torch.inference_mode()):
            with context,self.assertRaises(ValueError):self.generate(Probe(),sample,c,p,1)
        for change in ("train","grad","half","scale"):
            vae=vae_fixture()
            if change=="train":vae.model.train()
            elif change=="grad":vae.model.weight.requires_grad_()
            elif change=="half":vae.model.half()
            else:vae.scale=[v.half() for v in vae.scale]
            with self.subTest(change=change),self.assertRaises(ValueError):self.image(Probe(),sample,c,p,1,vae)
        with self.assertRaises(ValueError):training.make_rollout_noise(sample["initial_latent"],True,device="cpu")


class RealTinyGradientTest(unittest.TestCase):
    def test_tiny_checkpointed_dit_and_real_wan_endpoint_gradient_updates_only_adapters(self):
        torch.set_num_threads(1)
        from miniworld.miniworld import MiniWorldModel
        from miniworld.vae.wan22_vae import WanVAE_
        from miniworld_conditioned import inject_uve_conditioner,pack_spatial_condition
        from miniworld_lora import inject_attention_lora
        torch.manual_seed(125)
        net=MiniWorldModel(in_channels=4,hidden_size=32,cond_dim=8,depth=2,num_heads=4,
            patch_size=1,input_size=(2,2),num_frames=3,cond_per_token=True,cond_dropout_prob=0.,
            adaln_lora_dim=8,use_checkpoint=True)
        with torch.no_grad():
            for name,p in net.named_parameters():
                if "norm" in name and name.endswith("weight"):p.fill_(1)
                else:p.normal_(std=.08)
        uve=inject_uve_conditioner(net,feature_channels=7,bottleneck=8)
        lora=inject_attention_lora(net,rank=8,alpha=8)
        decoder=WanVAE_(dim=4,dec_dim=4,z_dim=4,dim_mult=[1,2,4,4],temperal_downsample=[False,True,True])
        decoder.eval().requires_grad_(False)
        vae=SimpleNamespace(model=decoder,scale=[torch.zeros(4),torch.ones(4)])
        sample,pose,prior=fixture();metric=TinyMetric()
        cond=pack_spatial_condition(pose,torch.randn(1,3,7,2,2),torch.ones(1,3,1,2,2))
        noise=training.make_rollout_noise(sample["initial_latent"],17,device="cpu")
        rgb,lpips,meta=training.rollout_image_losses(net,sample["initial_latent"],cond,static_prior=prior,
            gaussian_noise=noise,current_slot=2,rgb_labels=sample["rgb"],vae=vae,perceptual=metric,device="cpu")
        (rgb+lpips).backward()
        parameters=[*uve.parameters(),*lora.parameters()]
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters))
        self.assertGreater(float(uve.output_proj.weight.grad.abs().sum()),0)
        self.assertGreater(sum(float(a.B.grad.abs().sum()) for a in lora.adapters.values()),0)
        self.assertTrue(all(p.grad is None for p in decoder.parameters()))
        self.assertTrue(all(p.grad is None for p in net.parameters() if not p.requires_grad))
        self.assertFalse(hasattr(decoder,"_stream_scale"));self.assertTrue(all(v is None for v in decoder._feat_map))
        self.assertFalse(torch.cuda.is_initialized())


if __name__=="__main__":unittest.main(verbosity=2)
