"""CPU contracts for causal residual generation with an independent decoder."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'tests'),str(ROOT/'source/MiniWorld')]
import numpy as np
import torch
import miniworld_fast_residual_decoder as helper
from benchmark_miniworld_decoder_precision import NonfiniteDecodeError
from test_miniworld_fast_warm_decoder import fixture


class FastResidualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def run_helper(self,values,mutation=None,failed_model=False):
        engine,source,condition,_noise,prior,decoder=values
        def rollout(net,observed,cond,p,*,device):
            self.assertIs(net,engine.model.net);self.assertIs(cond,condition);self.assertIs(p,prior)
            self.assertNotIn('rgb',observed);self.assertNotIn('target_latents',observed)
            self.assertTrue(torch.equal(observed['initial_latent'],source['initial_latent']))
            self.assertFalse(hasattr(decoder.model,'_stream_scale'))
            if failed_model: raise RuntimeError('model failed before decode')
            latents=prior.clone();latents[:,:,:1]=observed['initial_latent']
            if mutation=='seed': latents[:,:,:1]+=1
            if mutation=='condition': condition[0,0,0,0,0]+=1
            if mutation=='prior': prior[0,0,2,0,0]+=1
            return latents,{'model_forward_calls':2,'gaussian_noise_used':False,'teacher_prefix':False,'time':.5}
        with patch.object(helper,'rollout_observed',side_effect=rollout):
            return helper.generate_fast_residual(engine,source,condition,prior,decoder_vae=decoder,device='cpu')

    def test_two_latent_chunks_causal_allowlist_output_and_timing_contract(self):
        values=fixture();rgb,latents,meta=self.run_helper(values)
        self.assertEqual(rgb.shape,(9,256,448,3));self.assertEqual(rgb.dtype,np.uint8)
        self.assertEqual(latents.shape,(1,48,3,16,28));self.assertEqual(latents.dtype,np.float32)
        self.assertEqual([x.shape[2] for x in values[-1].model.calls],[2,1])
        self.assertEqual((values[-1].begins,values[-1].ends),(1,1))
        self.assertEqual(meta['model_forward_calls'],2);self.assertFalse(meta['gaussian_noise_used'])
        self.assertTrue(meta['decode_begin_reset_included']);self.assertTrue(meta['decode_end_included'])
        self.assertFalse(meta['rgb_conversion_and_cpu_transfer_included'])
        self.assertFalse(meta['causal_encoders_included']);self.assertEqual(meta['nonfinite_raw_elements_per_chunk'],[0,0])
        self.assertLessEqual(meta['model_seconds']+meta['decode_seconds'],meta['generation_seconds'])
        self.assertFalse(torch.cuda.is_initialized())

    def test_failure_before_begin_and_partial_decode_are_clean_and_reusable(self):
        values=fixture()
        with self.assertRaises(RuntimeError): self.run_helper(values,failed_model=True)
        self.assertEqual((values[-1].begins,values[-1].ends),(0,0))
        for failure in ('begin','second'):
            values=fixture();values[-1].model.failure=failure
            with self.subTest(failure=failure),self.assertRaises(RuntimeError): self.run_helper(values)
            self.assertFalse(hasattr(values[-1].model,'_stream_scale'))
            values[-1].model.failure=None; self.run_helper(values)

    def test_nonfinite_raw_decoder_cannot_be_hidden_by_clamping(self):
        for invalid in (float('inf'),float('nan')):
            values=fixture();values[-1].model.invalid=invalid
            with patch.object(helper,'convert_output') as convert:
                with self.assertRaises(NonfiniteDecodeError): self.run_helper(values)
                convert.assert_not_called()
            self.assertFalse(hasattr(values[-1].model,'_stream_scale'))

    def test_same_decoder_wrong_precision_noncausal_partition_and_mutations_rejected(self):
        for mutation in ('alias','precision','test','seed','condition','prior'):
            values=list(fixture())
            if mutation=='alias':values[-1]=values[0].vae
            elif mutation=='precision':values[2]=values[2].bfloat16()
            elif mutation=='test':values[1]['partition']='test'
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):self.run_helper(values,mutation=mutation)

    def test_decoder_keeps_all_rollout_latents_and_original_weights_exact(self):
        values=fixture();engine,source,condition,_noise,prior,decoder=values
        expected=prior.clone();expected[:,:,:1]=source['initial_latent']
        condition_before=condition.clone();prior_before=prior.clone()
        original={k:v.clone() for k,v in engine.vae.model.state_dict().items()}
        _,latents,_=self.run_helper(values)
        np.testing.assert_array_equal(latents,expected.numpy())
        self.assertTrue(torch.equal(torch.cat(decoder.model.calls,dim=2),expected))
        self.assertTrue(torch.equal(condition,condition_before));self.assertTrue(torch.equal(prior,prior_before))
        for key,value in engine.vae.model.state_dict().items():self.assertTrue(torch.equal(value,original[key]))

    def test_partial_end_failure_retries_cleanup_and_preserves_error(self):
        values=fixture();decoder=values[-1];original_end=decoder.decode_stream_end;calls=[]
        def fail_first():
            calls.append('end')
            if len(calls)==1:raise RuntimeError('partial end sentinel')
            original_end()
        with patch.object(decoder,'decode_stream_end',side_effect=fail_first):
            with self.assertRaisesRegex(RuntimeError,'partial end sentinel'):self.run_helper(values)
        self.assertEqual(len(calls),2);self.assertFalse(hasattr(decoder.model,'_stream_scale'))
        self.run_helper(values)


if __name__=='__main__':unittest.main(verbosity=2)
