"""CPU causal boundaries, exact residual arithmetic, and actual-module gradients."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"scripts"),str(ROOT/"source/MiniWorld")]
import torch
from torch import nn
import miniworld_deterministic_residual as residual
from test_miniworld_image_auxiliary_training import fixture,vae_fixture,TinyMetric


class Probe(nn.Module):
    def __init__(self,context=False):
        super().__init__();self.values=nn.Parameter(torch.full((1,4,3,2,2),.2));self.calls=[];self.context=context

    def forward(self,x,t,condition):
        self.calls.append({"x":x.detach().clone(),"time":t.detach().clone(),"condition":condition.detach().clone(),
                           "grad":torch.is_grad_enabled(),"inference":torch.is_inference_mode_enabled()})
        output=self.values[:,:,:x.shape[2]].expand_as(x)
        if self.context:
            output=output+x.mean(dim=2,keepdim=True)*.3+condition.mean(dim=(1,2),keepdim=False)[:,None,None]*.1
        return output


class NoRGB(dict):
    def __getitem__(self,key):
        if key=="rgb":raise AssertionError("Inactive image supervision accessed RGB")
        return super().__getitem__(key)


class ResidualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def call(self,function,*args,**kwargs):
        with patch.object(residual,"forward_causal_prefix",side_effect=lambda net,x,t,c:net(x,t,c)):
            return function(*args,**kwargs)

    def loss(self,net,sample,condition,prior,step=0,**kwargs):
        return self.call(residual.deterministic_residual_loss,net,sample,condition,step=step,static_prior=prior,
            vae=kwargs.pop("vae",vae_fixture()),perceptual=kwargs.pop("perceptual",TinyMetric()),device="cpu",**kwargs)

    def predict(self,net,sample,condition,prior,current=1):
        return self.call(residual.predict_active_residual,net,sample["initial_latent"],condition,prior,
                         current_slot=current,device="cpu")

    def test_fixed_time_plus_sign_velocity_label_and_two_forward_rollout(self):
        sample,condition,prior=fixture();net=Probe().eval()
        rng=torch.get_rng_state().clone()
        result,meta=self.call(residual.deterministic_residual_rollout,net,sample["initial_latent"],condition,prior,device="cpu")
        self.assertEqual(len(net.calls),2);self.assertEqual(meta["model_forward_calls"],2)
        torch.testing.assert_close(result[:,:,:1],sample["initial_latent"],rtol=0,atol=0)
        torch.testing.assert_close(result[:,:,1:],prior[:,:,1:]+.1,rtol=0,atol=0)
        torch.testing.assert_close(net.calls[0]["time"],torch.tensor([[0.,.5]]),rtol=0,atol=0)
        torch.testing.assert_close(net.calls[1]["time"],torch.tensor([[0.,0.,.5]]),rtol=0,atol=0)
        torch.testing.assert_close(net.calls[1]["x"][:,:,1:2],result[:,:,1:2],rtol=0,atol=0)
        self.assertTrue(all(not c["grad"] for c in net.calls));self.assertFalse(result.requires_grad)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        for step in (0,1,1024,1025):
            loss,metrics=self.loss(Probe(),NoRGB(sample),condition,prior,step,rgb_weight=0,perceptual_weight=0)
            current=step%2+1;v=(sample["target_latents"][:,:,current:current+1]-prior[:,:,current:current+1])/.5
            torch.testing.assert_close(loss,(.2-v).square().mean(),rtol=0,atol=0)
            self.assertEqual(metrics["raw_frame_indices"],list(range(1+4*(current-1),5+4*(current-1))))
            self.assertFalse(metrics["teacher_prefix"]);self.assertFalse(metrics["gaussian_noise_used"])
            json.dumps(metrics,allow_nan=False)

    def test_no_target_zero_or_later_label_and_no_later_prior_condition_read(self):
        sample,condition,prior=fixture();net=Probe(context=True)
        loss,metrics=self.loss(net,sample,condition,prior)
        changed=copy.deepcopy(sample);cc=condition.clone();cp=prior.clone()
        changed["target_latents"][:,:,0]=float("nan");changed["target_latents"][:,:,2]=float("nan")
        changed["rgb"][0]=255;changed["rgb"][5:]=0;cp[:,:,0]=float("nan");cp[:,:,2]=float("nan");cc[:,2]=float("nan")
        other,om=self.loss(net,changed,cc,cp)
        torch.testing.assert_close(loss,other,rtol=0,atol=0);self.assertEqual(metrics,om)
        for key in ("x","time","condition"):self.assertTrue(torch.equal(net.calls[0][key],net.calls[1][key]))

    def test_slot_two_never_teacher_forces_and_vae_uses_same_generated_prefix(self):
        sample,condition,prior=fixture();net=Probe(context=True);vae=vae_fixture()
        loss,metrics=self.loss(net,sample,condition,prior,step=1,vae=vae)
        first,second=net.calls;warm,active=vae.model.calls
        self.assertFalse(first["grad"]);self.assertFalse(first["inference"]);self.assertTrue(second["grad"])
        self.assertFalse(warm[1]);self.assertFalse(warm[2]);self.assertTrue(active[1])
        torch.testing.assert_close(warm[0][:,:,1:2],second["x"][:,:,1:2],rtol=0,atol=0)
        self.assertFalse(torch.equal(warm[0][:,:,1:2],sample["target_latents"][:,:,1:2]))
        changed=copy.deepcopy(sample);changed["target_latents"][:,:,:2]=float("nan")
        changed["rgb"][:5]=255
        other,om=self.loss(net,changed,condition,prior,step=1)
        torch.testing.assert_close(loss,other,rtol=0,atol=0);self.assertEqual(metrics,om)
        changed=copy.deepcopy(sample);changed["target_latents"][:,:,2]+=100
        other,_=self.loss(net,changed,condition,prior,step=1)
        self.assertNotEqual(float(loss.detach()),float(other.detach()))
        for call in (net.calls[3],net.calls[5]):
            for key in ("x","time","condition"):self.assertTrue(torch.equal(second[key],call[key]))
        self.assertIsNone(vae.model.cache);self.assertEqual(vae.model.ends,1)

    def test_seed_condition_and_current_prior_affect_output_without_label_input(self):
        sample,condition,prior=fixture();net=Probe(context=True)
        generated,_,_,_=self.predict(net,sample,condition,prior,current=2)
        for field in ("seed","condition","prior"):
            changed=copy.deepcopy(sample);cc=condition.clone();cp=prior.clone()
            if field=="seed":changed["initial_latent"]+=1
            elif field=="condition":cc+=1
            else:cp[:,:,2]+=1
            other,_,_,_=self.predict(net,changed,cc,cp,current=2)
            self.assertFalse(torch.equal(generated,other))

    def test_generated_past_and_data_are_detached_but_current_parameters_receive_grad(self):
        sample,condition,prior=fixture()
        for v in (sample["target_latents"],sample["initial_latent"],condition,prior):v.requires_grad_()
        for step in (0,1):
            net=Probe(context=True);vae=vae_fixture();metric=TinyMetric()
            loss,_=self.loss(net,sample,condition,prior,step=step,vae=vae,perceptual=metric);loss.backward()
            current=step+1;grad=net.values.grad
            self.assertTrue(torch.isfinite(grad).all());self.assertGreater(float(grad[:,:,current].abs().sum()),0)
            for i in set(range(3))-{current}:self.assertEqual(float(grad[:,:,i].abs().sum()),0)
            for v in (sample["target_latents"],sample["initial_latent"],condition,prior,vae.model.weight,metric.weight):self.assertIsNone(v.grad)

    def test_invalid_inputs_and_loss_grad_mode_fail(self):
        sample,condition,prior=fixture()
        for kwargs in ({"time":0.},{"time":float("nan")},{"time":True},{"step":-1},
                       {"rgb_weight":-.1},{"perceptual_weight":float("inf")}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):self.loss(Probe(),sample,condition,prior,**kwargs)
        for change in ("prior_dtype","prior_shape","active_nan","condition_nan"):
            cp=prior.clone();cc=condition.clone()
            if change=="prior_dtype":cp=cp.half()
            elif change=="prior_shape":cp=cp[:,:,:2]
            elif change=="active_nan":cp[:,:,1]=float("nan")
            else:cc[:,1]=float("nan")
            with self.subTest(change=change),self.assertRaises(ValueError):self.loss(Probe(),sample,cc,cp)
        with torch.no_grad():
            with self.assertRaises(ValueError):self.loss(Probe(),sample,condition,prior)
        with self.assertRaises(ValueError):self.call(residual.deterministic_residual_rollout,Probe(),sample["initial_latent"],condition,prior,device="cpu")


class RealModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_real_checkpointed_dit_and_wan_gradients_update_only_uve_lora(self):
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
        uve=inject_uve_conditioner(net,feature_channels=7,bottleneck=8);lora=inject_attention_lora(net,rank=8,alpha=8)
        decoder=WanVAE_(dim=4,dec_dim=4,z_dim=4,dim_mult=[1,2,4,4],temperal_downsample=[False,True,True])
        decoder.eval().requires_grad_(False);vae=SimpleNamespace(model=decoder,scale=[torch.zeros(4),torch.ones(4)])
        metric=TinyMetric();sample,pose,prior=fixture()
        condition=pack_spatial_condition(pose,torch.randn(1,3,7,2,2),torch.ones(1,3,1,2,2))
        parameters=[*uve.parameters(),*lora.parameters()]
        self.assertEqual({id(p) for p in net.parameters() if p.requires_grad},{id(p) for p in parameters})
        optimizer=torch.optim.SGD(parameters,lr=.01)
        for step in (0,1):
            optimizer.zero_grad(set_to_none=True)
            before={"net."+n:p.detach().clone() for n,p in net.named_parameters() if not p.requires_grad}
            before.update({"vae."+n:p.detach().clone() for n,p in decoder.named_parameters()})
            train_before=[p.detach().clone() for p in parameters]
            loss,meta=residual.deterministic_residual_loss(net,sample,condition,step=step,static_prior=prior,
                vae=vae,perceptual=metric,device="cpu")
            loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters))
            self.assertGreater(float(uve.output_proj.weight.grad.abs().sum()),0)
            self.assertGreater(sum(float(a.B.grad.abs().sum()) for a in lora.adapters.values()),0)
            self.assertTrue(all(p.grad is None for p in net.parameters() if not p.requires_grad))
            self.assertTrue(all(p.grad is None for p in decoder.parameters()));self.assertIsNone(metric.weight.grad)
            optimizer.step()
            self.assertTrue(any(not torch.equal(a,p) for a,p in zip(train_before,parameters)))
            for n,p in net.named_parameters():
                if not p.requires_grad:self.assertTrue(torch.equal(before["net."+n],p))
            for n,p in decoder.named_parameters():self.assertTrue(torch.equal(before["vae."+n],p))
            self.assertFalse(hasattr(decoder,"_stream_scale"));self.assertTrue(all(v is None for v in decoder._feat_map))
            self.assertFalse(meta["teacher_prefix"])
        net.eval()
        output,meta=residual.deterministic_residual_rollout(net,sample["initial_latent"],condition,prior,device="cpu")
        self.assertEqual(tuple(output.shape),tuple(prior.shape));self.assertEqual(meta["model_forward_calls"],2)
        self.assertTrue(torch.equal(output[:,:,:1],sample["initial_latent"]))
        self.assertFalse(torch.cuda.is_initialized())


if __name__=="__main__":unittest.main(verbosity=2)
