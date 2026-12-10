"""CPU mocks for explicit-step sampling plus checked independent BF16 decoding."""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'source/MiniWorld')]
import numpy as np
import torch
import miniworld_fast_warm_decoder as helper
from benchmark_miniworld_decoder_precision import NonfiniteDecodeError
from evaluate_miniworld_lora_ablations import OBSERVED_FIELDS


class ObservationOnly(dict):
    def __getitem__(self,key):
        if key in ('rgb','target_latents','future_rgb','future_xy_m','poses'):
            raise AssertionError('Future source accessed: '+key)
        return super().__getitem__(key)


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__();self.conv=torch.nn.Conv3d(2,3,3)
        self.register_buffer('small_buffer',torch.ones(2))
        self.calls=[];self.failure=None;self.invalid=None
    def decode_stream_begin(self,scale):
        self._stream_scale=scale;self.index=0
        if self.failure=='begin':raise RuntimeError('partial begin')
    def decode_stream_step(self,z):
        assert hasattr(self,'_stream_scale')
        self.calls.append(z.detach().clone())
        if self.failure=='second' and self.index:raise RuntimeError('second decode')
        frames=4*z.shape[2]-(3 if not self.index else 0);self.index+=z.shape[2]
        result=torch.zeros(1,3,frames,256,448,dtype=torch.bfloat16)
        if self.invalid is not None:result[0,0,0,0,0]=self.invalid
        return result
    def decode_stream_end(self):
        if hasattr(self,'_stream_scale'):del self._stream_scale
        self.index=0


class ToyVAE:
    def __init__(self,fast=False):
        self.model=ToyModel().eval().requires_grad_(False)
        self.dtype=torch.float32
        self.scale=[torch.linspace(-.3,.3,48),torch.linspace(.5,1.,48)]
        self.begins=self.ends=0
        if fast:
            self.model.to(dtype=torch.bfloat16)
            torch.nn.utils.convert_conv3d_weight_memory_format(self.model,torch.channels_last_3d)
            self.dtype=torch.bfloat16
    def decode_stream_begin(self):self.begins+=1;self.model.decode_stream_begin(self.scale)
    def decode_stream_end(self):self.ends+=1;self.model.decode_stream_end()
    def encode(self,*args,**kwargs):raise AssertionError('Must never reencode prior')


def fixture():
    source=ObservationOnly({key:None for key in OBSERVED_FIELDS})
    source.update(partition='dev',split='val',sample_id='dev',initial_latent=torch.ones(1,48,1,16,28),
                  rgb=object(),target_latents=object(),future_rgb=object())
    net=torch.nn.Linear(2,2).eval()
    engine=SimpleNamespace(vae=ToyVAE(),model=SimpleNamespace(net=net,timestep_shift=2.667))
    decoder=ToyVAE(True)
    condition=torch.zeros(1,3,1105,16,28)
    noise=torch.full((1,48,3,16,28),.2);prior=torch.full_like(noise,.3)
    return engine,source,condition,noise,prior,decoder


class FastWarmTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def run_helper(self,values,*,steps=8,mutation=None,failure=None,converter=None):
        engine,source,condition,noise,prior,decoder=values
        def sampler(net,seed,cond,**kwargs):
            self.assertIs(net,engine.model.net);self.assertIs(cond,condition)
            self.assertIs(kwargs['gaussian_noise'],noise);self.assertIs(kwargs['static_prior'],prior)
            self.assertEqual(kwargs['steps'],steps);self.assertEqual(kwargs['start_noise_time'],.5)
            self.assertEqual((kwargs['cfg_scale'],kwargs['chunk_size'],kwargs['timestep_shift']),(1.,2,2.667))
            self.assertTrue(torch.equal(seed,source['initial_latent']))
            if failure=='sampler':raise RuntimeError('sampler failed')
            latents=noise.clone();latents[:,:,:1]=seed
            kwargs['on_chunk'](latents[:,:,:2],{'chunk_seconds':0.})
            kwargs['on_chunk'](latents[:,:,2:],{'chunk_seconds':0.})
            if mutation=='condition':condition[0,0,0,0,0]+=1
            if mutation=='noise':noise[0,0,2,0,0]+=1
            if mutation=='prior':prior[0,0,2,0,0]+=1
            if mutation=='seed':latents[:,:,:1]+=1
            if mutation=='scale':decoder.scale[0][0]+=1
            return SimpleNamespace(latents=latents,metadata={'mock':True})
        with patch.object(helper,'sample_causal_warm_start',side_effect=sampler):
            if converter is None:
                return helper.generate_fast_warm(engine,source,condition,noise,prior,.5,
                    steps=steps,decoder_vae=decoder,device='cpu')
            with patch.object(helper,'convert_output',side_effect=converter):
                return helper.generate_fast_warm(engine,source,condition,noise,prior,.5,
                    steps=steps,decoder_vae=decoder,device='cpu')

    def test_all_steps_forward_actual_inputs_keep_weights_and_never_read_future(self):
        for steps in helper.ALLOWED_STEPS:
            values=fixture();engine,source,condition,noise,prior,decoder=values
            before={k:v.clone() for k,v in engine.model.net.state_dict().items()}
            before_decoder={k:v.clone() for k,v in decoder.model.state_dict().items()}
            rgb,latent,meta=self.run_helper(values,steps=steps)
            self.assertEqual(rgb.shape,(9,256,448,3));self.assertEqual(latent.shape,(1,48,3,16,28))
            self.assertEqual(rgb.dtype,np.uint8);self.assertEqual(latent.dtype,np.float32)
            self.assertEqual(meta['sampling_steps'],steps);self.assertEqual(meta['vae_dtype'],'bfloat16')
            self.assertEqual(meta['nonfinite_raw_elements_per_chunk'],[0,0])
            self.assertFalse(meta['generation_quality_and_latency_validated'])
            self.assertFalse(meta['compiled_by_helper']);self.assertFalse(meta['attention_merged_by_helper'])
            self.assertEqual([v.shape[2] for v in decoder.model.calls],[2,1])
            self.assertEqual((decoder.begins,decoder.ends),(1,1));self.assertFalse(hasattr(decoder.model,'_stream_scale'))
            for k,v in before.items():self.assertTrue(torch.equal(v,engine.model.net.state_dict()[k]))
            for k,v in before_decoder.items():self.assertTrue(torch.equal(v,decoder.model.state_dict()[k]))
        self.assertFalse(torch.cuda.is_initialized())

    def test_partial_begin_sampler_and_decode_exceptions_always_clear_cache_and_allow_reuse(self):
        for failure in ('begin','sampler','second'):
            values=fixture();decoder=values[-1];decoder.model.failure=failure
            with self.subTest(failure=failure),self.assertRaises(RuntimeError):self.run_helper(values,failure=failure)
            self.assertEqual(decoder.ends,1);self.assertFalse(hasattr(decoder.model,'_stream_scale'))
            decoder.model.failure=None
            self.run_helper(values)
            self.assertEqual((decoder.begins,decoder.ends),(2,2))

    def test_partial_end_exception_retries_cleanup_and_preserves_failure(self):
        values=fixture();decoder=values[-1];end=decoder.decode_stream_end;calls=[]
        def interrupted_end():
            calls.append(True)
            if len(calls)==1:raise RuntimeError('partial end')
            return end()
        with patch.object(decoder,'decode_stream_end',side_effect=interrupted_end):
            with self.assertRaisesRegex(RuntimeError,'partial end'):self.run_helper(values)
        self.assertEqual(len(calls),2);self.assertFalse(hasattr(decoder.model,'_stream_scale'))
        self.run_helper(values)
        self.assertFalse(hasattr(decoder.model,'_stream_scale'))

    def test_preclamp_inf_and_nan_fail_before_rgb_conversion(self):
        for invalid in (float('inf'),-float('inf'),float('nan')):
            values=fixture();values[-1].model.invalid=invalid
            with patch.object(helper,'convert_output') as convert:
                with self.subTest(invalid=invalid),self.assertRaises(NonfiniteDecodeError) as error:self.run_helper(values)
                convert.assert_not_called()
            self.assertEqual(error.exception.counts,[1,1])
            self.assertTrue(error.exception.timing['finite_check_reduction_included'])
            self.assertFalse(error.exception.timing['finite_check_cpu_read_included'])
            self.assertFalse(hasattr(values[-1].model,'_stream_scale'))

    def test_precision_layout_scale_live_stream_and_alias_rejected(self):
        for mutation in ('fp32_weights','train','grad','buffer','layout','dtype','scale_precision','scale_value','scale_grad','live','alias','reference_weights'):
            values=list(fixture());engine,source,condition,noise,prior,decoder=values
            if mutation=='fp32_weights':decoder.model.to(dtype=torch.float32)
            elif mutation=='train':decoder.model.train()
            elif mutation=='grad':next(decoder.model.parameters()).requires_grad_(True)
            elif mutation=='buffer':decoder.model.small_buffer=decoder.model.small_buffer.float()
            elif mutation=='layout':decoder.model.conv.weight.data=decoder.model.conv.weight.data.contiguous()
            elif mutation=='dtype':decoder.dtype=torch.float32
            elif mutation=='scale_precision':decoder.scale[0]=decoder.scale[0].bfloat16()
            elif mutation=='scale_value':decoder.scale[0][0]+=1
            elif mutation=='scale_grad':decoder.scale[0].requires_grad_(True)
            elif mutation=='live':decoder.model._stream_scale=decoder.scale
            elif mutation=='alias':values[-1]=engine.vae
            elif mutation=='reference_weights':engine.vae.model.to(dtype=torch.bfloat16)
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):self.run_helper(values)
            self.assertEqual(values[-1].begins,0)

    def test_invalid_steps_partition_input_precision_and_live_denoiser_rejected(self):
        for steps in (0,3,16,True,2.):
            with self.subTest(steps=steps),self.assertRaises(ValueError):self.run_helper(fixture(),steps=steps)
        for mutation in ('test','condition','prior','noise','train'):
            values=list(fixture())
            if mutation=='test':values[1]['partition']='test'
            elif mutation=='train':values[0].model.net.train()
            else:
                index={'condition':2,'noise':3,'prior':4}[mutation];values[index]=values[index].bfloat16()
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):self.run_helper(values)

    def test_input_and_scale_mutations_and_replaced_seed_are_detected(self):
        for mutation in ('condition','noise','prior','seed','scale'):
            values=fixture()
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):self.run_helper(values,mutation=mutation)
            self.assertFalse(hasattr(values[-1].model,'_stream_scale'))

    def test_conversion_runs_after_stream_closed_and_synchronized_timer_complete(self):
        values=fixture();events=[]
        real_clock=helper.time.perf_counter
        def clock():events.append('clock');return real_clock()
        real_convert=helper.convert_output
        def convert(pieces,latent):
            self.assertFalse(hasattr(values[-1].model,'_stream_scale'));events.append('convert')
            return real_convert(pieces,latent)
        with patch.object(helper.time,'perf_counter',side_effect=clock):
            _,_,meta=self.run_helper(values,converter=convert)
        self.assertEqual(events[-1],'convert')
        self.assertFalse(meta['rgb_conversion_and_cpu_transfer_included'])
        self.assertFalse(meta['prior_encoder_cost_included'])
        self.assertFalse(meta['decode_begin_reset_included']);self.assertTrue(meta['decode_end_included'])
        self.assertLessEqual(sum(meta['decode_chunk_seconds']),meta['generation_seconds'])


if __name__=='__main__':unittest.main(verbosity=2)
