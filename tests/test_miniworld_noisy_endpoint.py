"""CPU arithmetic, canonical noise, causal boundaries and real-module gradients."""
from __future__ import annotations
import copy
import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'source/MiniWorld')]
import torch
from torch import nn
import miniworld_noisy_endpoint as endpoint
from test_miniworld_deterministic_residual import Probe
from test_miniworld_image_auxiliary_training import fixture, vae_fixture, TinyMetric


def inputs():
    sample,condition,prior=fixture();sample['sample_id']='synthetic-endpoint-contract'
    noise=endpoint.canonical_gaussian(sample['initial_latent'],sample_id=sample['sample_id'],device='cpu')
    return sample,condition,prior,noise


class LabelOrder(dict):
    def __init__(self,value,net,current):super().__init__(value);self.net=net;self.current=current;self.reads=[]
    def __getitem__(self,key):
        self.reads.append(key)
        if key in ('target_latents','rgb'):
            assert len(self.net.calls)==self.current, 'Labels were accessed before observation-only generation finished'
        elif key not in ('initial_latent','sample_id'):
            raise AssertionError('Unexpected sample field: '+key)
        return super().__getitem__(key)


class NoisyEndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def call(self,function,*args,**kwargs):
        with patch.object(endpoint,'forward_causal_prefix',side_effect=lambda n,x,t,c:n(x,t,c)):
            return function(*args,**kwargs)

    def predict(self,net,sample,condition,prior,noise,current=1):
        return self.call(endpoint.predict_active_noisy_endpoint,net,sample['initial_latent'],condition,prior,
            gaussian_noise=noise,sample_id=sample['sample_id'],current_slot=current,device='cpu')

    def loss(self,net,sample,condition,prior,noise,step=0,vae=None,metric=None):
        return self.call(endpoint.noisy_endpoint_loss,net,sample,condition,step=step,static_prior=prior,
            gaussian_noise=noise,vae=vae or vae_fixture(),perceptual=metric or TinyMetric(),device='cpu')

    def test_full_canonical_noise_exact_to_existing_evaluation_and_global_rng_unchanged(self):
        from evaluate_miniworld_expanded import sample_seed
        from evaluate_miniworld_lora_ablations import noise_for
        sample={'sample_id':'synthetic-dev-contract','initial_latent':torch.zeros(1,48,1,2,2),
                'partition':'dev','eval_partition':'dev','split':'val'}
        before=torch.get_rng_state().clone()
        expected,seed=noise_for(sample,device='cpu')
        actual=endpoint.canonical_gaussian(sample['initial_latent'],sample_id=sample['sample_id'],device='cpu')
        self.assertEqual(endpoint.canonical_seed(sample['sample_id']),sample_seed(sample['sample_id'],17))
        self.assertEqual(seed,endpoint.canonical_seed(sample['sample_id']))
        self.assertTrue(torch.equal(actual,expected));self.assertEqual(actual.dtype,torch.float32)
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        # Drawing only a future slot consumes a different canonical sequence.
        shortened=torch.randn((1,48,1,2,2),generator=torch.Generator().manual_seed(seed))
        self.assertFalse(torch.equal(shortened,actual[:,:,1:2]))

    def test_exact_mixed_start_fixed_time_positive_endpoint_and_velocity_target(self):
        sample,cond,prior,noise=inputs();net=Probe().eval();before=torch.get_rng_state().clone()
        output,meta=self.call(endpoint.noisy_endpoint_rollout,net,sample['initial_latent'],cond,prior,
            gaussian_noise=noise,sample_id=sample['sample_id'],device='cpu')
        mixed=.5*prior+.5*noise
        torch.testing.assert_close(output[:,:,1:],mixed[:,:,1:]+.1,rtol=0,atol=0)
        self.assertTrue(torch.equal(output[:,:,:1],sample['initial_latent']))
        self.assertFalse(torch.equal(net.calls[0]['x'][:,:,:1],mixed[:,:,:1]))
        for index,current in enumerate((1,2)):
            expected_t=torch.zeros(1,current+1);expected_t[:,-1]=.5
            self.assertTrue(torch.equal(net.calls[index]['time'],expected_t))
        self.assertTrue(all(not c['grad'] for c in net.calls));self.assertEqual(len(net.calls),2)
        self.assertTrue(meta['paired_noise']);self.assertTrue(meta['canonical_noise_verified'])
        self.assertTrue(meta['gaussian_noise_used']);self.assertTrue(meta['noise_seed_slot_discarded'])
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        for step in (0,1,1024,1025):
            loss,metrics=self.loss(Probe(),sample,cond,prior,noise,step=step)
            current=step%2+1
            expected_v=2*(sample['target_latents'][:,:,current:current+1]-mixed[:,:,current:current+1])
            self.assertEqual(metrics['latent_velocity_loss'],float((.2-expected_v).square().mean()))
            self.assertAlmostEqual(float(loss.detach()),metrics['latent_velocity_loss']+.5*metrics['rgb_loss']+metrics['perceptual_loss'],places=5)
            self.assertEqual(metrics['raw_frame_indices'],list(range(1+4*(current-1),5+4*(current-1))))
            self.assertEqual((metrics['rgb_weight'],metrics['perceptual_weight']),(.5,1.))
            self.assertEqual(metrics['timestep_draws'],0);json.dumps(metrics,allow_nan=False)

    def test_explicit_noise_must_really_come_from_canonical_full_draw(self):
        sample,cond,prior,noise=inputs()
        for kind in ('zero','prior','single_slot','different_sample','half','slot0','suffix','nan'):
            altered=noise.clone()
            if kind=='zero':altered.zero_()
            elif kind=='prior':altered=prior
            elif kind=='single_slot':altered=altered[:,:,1:2]
            elif kind=='different_sample':altered=endpoint.canonical_gaussian(sample['initial_latent'],sample_id='other',device='cpu')
            elif kind=='half':altered=altered.half()
            elif kind=='slot0':altered[:,:,0]+=1
            elif kind=='suffix':altered[:,:,2]+=1
            else:altered[:,:,0]=float('nan')
            with self.subTest(kind=kind),self.assertRaises(ValueError):self.predict(Probe(),sample,cond,prior,altered)

    def test_slot1_reads_no_label_prefix_later_condition_prior_or_future_rgb(self):
        sample,cond,prior,noise=inputs();net=Probe(context=True)
        a,ma=self.loss(net,sample,cond,prior,noise)
        changed=copy.deepcopy(sample);cc=cond.clone();cp=prior.clone()
        changed['target_latents'][:,:,0]=float('nan');changed['target_latents'][:,:,2]=float('nan')
        changed['rgb'][0]=0;changed['rgb'][5:]=255;changed['future_speed']=object()
        cp[:,:,0]=float('nan');cp[:,:,2]=float('nan');cc[:,2]=float('nan')
        b,mb=self.loss(net,changed,cc,cp,noise)
        torch.testing.assert_close(a,b,rtol=0,atol=0);self.assertEqual(ma,mb)
        for key in ('x','time','condition'):self.assertTrue(torch.equal(net.calls[0][key],net.calls[1][key]))

    def test_slot2_uses_generated_detached_prefix_identical_for_dit_and_vae(self):
        sample,cond,prior,noise=inputs();net=Probe(context=True);vae=vae_fixture()
        loss,metrics=self.loss(net,sample,cond,prior,noise,step=1,vae=vae)
        first,active=net.calls;warm,decoded=vae.model.calls
        self.assertFalse(first['grad']);self.assertFalse(first['inference']);self.assertTrue(active['grad'])
        self.assertFalse(warm[1]);self.assertFalse(warm[2]);self.assertTrue(decoded[1])
        self.assertTrue(torch.equal(warm[0][:,:,1:2],active['x'][:,:,1:2]))
        self.assertFalse(torch.equal(warm[0][:,:,1:2],sample['target_latents'][:,:,1:2]))
        changed=copy.deepcopy(sample);changed['target_latents'][:,:,:2]=float('nan');changed['rgb'][:5]=255
        other,om=self.loss(net,changed,cond,prior,noise,step=1)
        torch.testing.assert_close(loss,other,rtol=0,atol=0);self.assertEqual(metrics,om)
        self.assertIsNone(vae.model.cache);self.assertEqual(vae.model.ends,1)

    def test_future_labels_are_only_accessed_after_all_observation_forwards(self):
        sample,cond,prior,noise=inputs()
        for current in (1,2):
            net=Probe(context=True);guard=LabelOrder(sample,net,current)
            self.loss(net,guard,cond,prior,noise,step=current-1)
            self.assertEqual(guard.reads,['initial_latent','sample_id','target_latents','rgb'])
        signature=inspect.signature(endpoint.predict_active_noisy_endpoint)
        self.assertFalse({'sample','target','labels','target_latents','rgb'} & set(signature.parameters))

    def test_seed_prior_condition_and_gaussian_really_affect_generation(self):
        sample,cond,prior,noise=inputs();net=Probe(context=True)
        first,*_=self.predict(net,sample,cond,prior,noise,current=2)
        for field in ('seed','prior','condition','gaussian'):
            changed=copy.deepcopy(sample);cc=cond.clone();cp=prior.clone();nn=noise
            if field=='seed':changed['initial_latent']+=1
            elif field=='prior':cp[:,:,2]+=1
            elif field=='condition':cc+=1
            else:
                changed['sample_id']='other-canonical-sample'
                nn=endpoint.canonical_gaussian(changed['initial_latent'],sample_id=changed['sample_id'],device='cpu')
            other,*_=self.predict(net,changed,cc,cp,nn,current=2)
            self.assertFalse(torch.equal(first,other),field)

    def test_only_current_parameter_grad_all_inputs_and_frozen_metrics_detached(self):
        sample,cond,prior,noise=inputs()
        for value in (sample['initial_latent'],sample['target_latents'],cond,prior,noise):value.requires_grad_()
        for step in (0,1):
            net=Probe(context=True);vae=vae_fixture();metric=TinyMetric()
            loss,_=self.loss(net,sample,cond,prior,noise,step=step,vae=vae,metric=metric);loss.backward()
            grad=net.values.grad;current=step+1
            self.assertTrue(torch.isfinite(grad).all());self.assertGreater(float(grad[:,:,current].abs().sum()),0)
            for i in set(range(3))-{current}:self.assertEqual(float(grad[:,:,i].abs().sum()),0)
            for value in (sample['initial_latent'],sample['target_latents'],cond,prior,noise,vae.model.weight,metric.weight):self.assertIsNone(value.grad)

    def test_invalid_shapes_no_grad_and_unfrozen_vae_or_metric_rejected(self):
        sample,cond,prior,noise=inputs()
        for kind in ('step','slot','prior_nan','seed_nan','condition_nan','vae_grad','metric_grad','vae_half','metric_train'):
            changed=copy.deepcopy(sample);cc=cond.clone();cp=prior.clone();vae=vae_fixture();metric=TinyMetric()
            if kind=='prior_nan':cp[:,:,1]=float('nan')
            elif kind=='seed_nan':changed['initial_latent'][:]=float('nan')
            elif kind=='condition_nan':cc[:,1]=float('nan')
            elif kind=='vae_grad':vae.model.weight.requires_grad_()
            elif kind=='metric_grad':metric.weight.requires_grad_()
            elif kind=='vae_half':vae.model.half()
            elif kind=='metric_train':metric.train()
            with self.subTest(kind=kind),self.assertRaises(ValueError):
                if kind=='slot':self.predict(Probe(),changed,cc,cp,noise,current=0)
                else:self.loss(Probe(),changed,cc,cp,noise,step=-1 if kind=='step' else 0,vae=vae,metric=metric)
        with torch.no_grad():
            with self.assertRaises(ValueError):self.loss(Probe(),sample,cond,prior,noise)
        with self.assertRaises(ValueError):self.call(endpoint.noisy_endpoint_rollout,Probe(),sample['initial_latent'],cond,prior,
            gaussian_noise=noise,sample_id=sample['sample_id'],device='cpu')
        for value in ('',None,17):
            with self.assertRaises(ValueError):endpoint.canonical_seed(value)


class RealModuleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_actual_checkpointed_uve_lora_and_frozen_wan_receive_expected_gradients(self):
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
                if 'norm' in name and name.endswith('weight'):p.fill_(1)
                else:p.normal_(std=.08)
        uve=inject_uve_conditioner(net,feature_channels=7,bottleneck=8);lora=inject_attention_lora(net,rank=8,alpha=8)
        decoder=WanVAE_(dim=4,dec_dim=4,z_dim=4,dim_mult=[1,2,4,4],temperal_downsample=[False,True,True])
        decoder.eval().requires_grad_(False);vae=SimpleNamespace(model=decoder,scale=[torch.zeros(4),torch.ones(4)])
        metric=TinyMetric();sample,pose,prior,noise=inputs()
        condition=pack_spatial_condition(pose,torch.randn(1,3,7,2,2),torch.ones(1,3,1,2,2))
        params=[*uve.parameters(),*lora.parameters()]
        self.assertEqual({id(p) for p in net.parameters() if p.requires_grad},{id(p) for p in params})
        optimizer=torch.optim.SGD(params,lr=.01)
        for step in (0,1):
            optimizer.zero_grad(set_to_none=True)
            frozen={'net.'+n:p.detach().clone() for n,p in net.named_parameters() if not p.requires_grad}
            frozen.update({'vae.'+n:p.detach().clone() for n,p in decoder.named_parameters()})
            train_before=[p.detach().clone() for p in params];rng=torch.get_rng_state().clone()
            loss,metrics=endpoint.noisy_endpoint_loss(net,sample,condition,step=step,static_prior=prior,
                gaussian_noise=noise,vae=vae,perceptual=metric,device='cpu')
            loss.backward()
            self.assertTrue(torch.equal(rng,torch.get_rng_state()))
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in params))
            self.assertGreater(float(uve.output_proj.weight.grad.abs().sum()),0)
            self.assertGreater(sum(float(a.B.grad.abs().sum()) for a in lora.adapters.values()),0)
            self.assertTrue(all(p.grad is None for p in net.parameters() if not p.requires_grad))
            self.assertTrue(all(p.grad is None for p in decoder.parameters()));self.assertIsNone(metric.weight.grad)
            optimizer.step();self.assertTrue(any(not torch.equal(a,p) for a,p in zip(train_before,params)))
            for n,p in net.named_parameters():
                if not p.requires_grad:self.assertTrue(torch.equal(frozen['net.'+n],p))
            for n,p in decoder.named_parameters():self.assertTrue(torch.equal(frozen['vae.'+n],p))
            self.assertFalse(hasattr(decoder,'_stream_scale'));self.assertTrue(all(v is None for v in decoder._feat_map))
        net.eval()
        output,metrics=endpoint.noisy_endpoint_rollout(net,sample['initial_latent'],condition,prior,
            gaussian_noise=noise,sample_id=sample['sample_id'],device='cpu')
        self.assertTrue(torch.equal(output[:,:,:1],sample['initial_latent']));self.assertEqual(tuple(output.shape),tuple(prior.shape))
        self.assertTrue(metrics['paired_noise']);self.assertFalse(torch.cuda.is_initialized())


if __name__=='__main__':unittest.main(verbosity=2)
