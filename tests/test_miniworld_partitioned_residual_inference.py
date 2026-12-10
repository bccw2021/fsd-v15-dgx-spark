"""Explicit cohort isolation, poisoned labels and unchanged decode contracts."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'tests'),str(ROOT/'source/MiniWorld')]
import numpy as np
import torch
import miniworld_partitioned_residual_inference as helper
import miniworld_fast_residual_decoder as original
from evaluate_miniworld_lora_ablations import build_condition as dev_condition
from benchmark_miniworld_decoder_precision import NonfiniteDecodeError
from test_miniworld_fast_warm_decoder import fixture


def values(partition='dev'):
    result=fixture();sample=result[1]
    sample.update(partition=partition,eval_partition=partition,route='synthetic',recording_day='synthetic',
        cutoff_timestamp_s=1.,history_timestamp_s=torch.tensor([.7,.8,.9,1.],dtype=torch.float64),
        history_speed_timestamp_s=torch.tensor([.7,.8,.9,1.],dtype=torch.float64),
        history_speed_mps=torch.ones(4),intrinsic=torch.tensor([[200.,0.,224.],[0.,200.,128.],[0.,0.,1.]]),
        uve_features=torch.ones(4,384,16,28))
    return result


def rollout(net,seed,condition,prior,**kwargs):
    latents=prior.clone();latents[:,:,:1]=seed
    return latents,{'model_forward_calls':2,'gaussian_noise_used':False,'teacher_prefix':False,'time':.5}


class PartitionedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def invoke(self,v):
        engine,sample,condition,_,prior,decoder=v
        with patch.object(helper,'deterministic_residual_rollout',side_effect=rollout):
            return helper.generate_partitioned_residual(engine,sample,condition,prior,decoder_vae=decoder,
                partition=sample['partition'],allowed_ids={'dev'},device='cpu')

    def test_poisoned_labels_are_excluded_and_test_identity_not_relabelled(self):
        sample=values('test')[1]
        source=helper.observed_input(sample,partition='test',allowed_ids={'dev'})
        self.assertEqual(source['partition'],'test')
        self.assertNotIn('rgb',source);self.assertNotIn('target_latents',source)
        self.assertNotIn('future_xy_m',source)
        self.invoke(values('test'))
        self.assertFalse(torch.cuda.is_initialized())

    def test_wrong_cohort_partition_or_future_can_rejected(self):
        sample=values('test')[1]
        for partition,ids in (('dev',{'dev'}),('train',{'dev'}),('test',set()),('test',{'other'})):
            with self.subTest(partition=partition,ids=ids),self.assertRaises(ValueError):
                helper.observed_input(sample,partition=partition,allowed_ids=ids)
        sample['eval_partition']='dev'
        with self.assertRaises(ValueError):helper.observed_input(sample,partition='test',allowed_ids={'dev'})
        sample['eval_partition']='test';sample['history_speed_timestamp_s'][-1]=1.1
        with self.assertRaises(ValueError):helper.observed_input(sample,partition='test',allowed_ids={'dev'})

    def test_conditions_identical_to_frozen_dev_builder(self):
        sample=values()[1]
        expected,meta=dev_condition(sample,'correct',.01,device='cpu')
        actual,other=helper.build_condition(sample,partition='dev',allowed_ids={'dev'},device='cpu')
        self.assertTrue(torch.equal(expected,actual));self.assertEqual(meta,other)
        sample['partition']=sample['eval_partition']='test'
        actual,_=helper.build_condition(sample,partition='test',allowed_ids={'dev'},device='cpu')
        self.assertTrue(torch.equal(expected,actual))

    def test_current_frame_reads_only_index_zero_and_returns_copy(self):
        sample=dict(values('test')[1]);frame=torch.full((256,448,3),42,dtype=torch.uint8)
        class CurrentOnly:
            def __getitem__(self,index):
                if type(index) is not int or index!=0:raise AssertionError('Future RGB accessed')
                return frame
        sample['rgb']=CurrentOnly()
        selected=helper.current_rgb(sample,partition='test',allowed_ids={'dev'})
        self.assertTrue(torch.equal(selected,frame));selected.zero_();self.assertTrue(torch.all(frame==42))

    def test_original_numeric_schedule_and_hashes_match(self):
        v=values();engine,sample,condition,_,prior,decoder=v
        def old(net,source,c,p,**kw):return rollout(net,source['initial_latent'],c,p,**kw)
        with patch.object(original,'rollout_observed',side_effect=old):
            expected=original.generate_fast_residual(engine,sample,condition,prior,decoder_vae=decoder,device='cpu')
        actual=self.invoke(v)
        np.testing.assert_array_equal(actual[0],expected[0]);np.testing.assert_array_equal(actual[1],expected[1])
        for key in ('condition_sha256','prior_sha256','observed_seed_sha256','nonfinite_raw_elements_per_chunk',
                    'decode_begin_reset_included','decode_end_included','model_forward_calls','gaussian_noise_used'):
            self.assertEqual(actual[2][key],expected[2][key])
        self.assertEqual([x.shape[2] for x in decoder.model.calls],[2,1,2,1])

    def test_nonfinite_and_partial_decode_cleanup(self):
        v=values('test');v[-1].model.invalid=float('nan')
        with self.assertRaises(NonfiniteDecodeError):self.invoke(v)
        self.assertFalse(hasattr(v[-1].model,'_stream_scale'))
        v[-1].model.invalid=None;v[-1].model.failure='second'
        with self.assertRaises(RuntimeError):self.invoke(v)
        self.assertFalse(hasattr(v[-1].model,'_stream_scale'))
        v[-1].model.failure=None;self.invoke(v)


if __name__=='__main__':unittest.main(verbosity=2)
