"""Actual tiny MiniWorld lazy-context exactness, separation and restoration."""
from pathlib import Path
import sys
from types import MethodType
import unittest
from unittest.mock import patch
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'source/MiniWorld')]
from miniworld_causal_training import forward_causal_prefix
from miniworld_rope_cache_v2 import cached_two_frame_rope, _tensor_identity
from test_miniworld_rope_cache import tiny


class LazyRopeCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_real_qk_and_full_prefix_exact_under_actual_autocast(self):
        net = tiny(); before = _tensor_identity(net)
        x = torch.randn(1,4,3,2,3); cond = torch.randn(1,3,6,2,3)
        qk=[]; handle=net.feat_rope.register_forward_hook(lambda _, args, out:qk.append(out.clone()))
        def run(enabled):
            with torch.inference_mode(), torch.autocast('cpu',dtype=torch.bfloat16,enabled=enabled):
                outputs=[]
                for frames in (2,3):
                    t=torch.zeros(1,frames);t[:,-1]=.5
                    outputs.append(forward_causal_prefix(net,x[:,:,:frames],t,cond[:,:frames]))
                return outputs
        try:
            for enabled in (False,True):
                qk.clear();original=run(enabled);original_qk=list(qk);qk.clear()
                rng=torch.get_rng_state().clone()
                with cached_two_frame_rope(net) as info:
                    self.assertEqual(info['cache_requests'],0);self.assertEqual(info['tables'],[])
                    cached=run(enabled)
                self.assertEqual(len(qk),8)
                self.assertTrue(all(torch.equal(a,b) for a,b in zip(qk,original_qk)))
                self.assertTrue(all(torch.equal(a,b) for a,b in zip(original,cached)))
                self.assertTrue(all(torch.count_nonzero(a)>0 for a in cached))
                self.assertEqual((info['cache_requests'],info['cache_hits'],info['cache_misses'],info['delegated_calls']),(4,3,1,4))
                self.assertEqual(info['tables'][0]['key']['autocast_enabled'],enabled)
                self.assertEqual(info['tables'][0]['key']['autocast_dtype'],'torch.bfloat16')
                self.assertTrue(info['tables'][0]['key']['inference_mode'])
                self.assertEqual(info['tables'][0]['returned_inference_tensors'],[True,True])
                self.assertTrue(info['cached_tables_unchanged']);self.assertTrue(info['restored'])
                self.assertEqual(_tensor_identity(net),before);self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        finally:handle.remove()

    def test_first_real_return_is_retained_and_each_context_separates(self):
        net=tiny();rope=net.feat_rope;original=rope._get_freqs;calls=[];returns=[]
        def observed(self,frames,device,start_frame=0):
            calls.append((frames,str(device),start_frame,torch.is_autocast_enabled('cpu'),
                str(torch.get_autocast_dtype('cpu')),torch.is_inference_mode_enabled(),torch.is_grad_enabled()))
            if str(device)=='cuda':return ('delegated-cuda',)
            values=original(frames,device,start_frame=start_frame);returns.append(values);return values
        rope._get_freqs=MethodType(observed,rope);previous=rope.__dict__['_get_freqs']
        with torch.no_grad(),cached_two_frame_rope(net) as info:
            self.assertEqual(calls,[])
            first=rope._get_freqs(2,device='cpu');self.assertIs(first,returns[-1])
            self.assertIs(rope._get_freqs(2,'cpu'),first)
            with torch.autocast('cpu',dtype=torch.bfloat16):
                bf=rope._get_freqs(2,'cpu');self.assertIs(bf,returns[-1]);self.assertIs(rope._get_freqs(2,'cpu'),bf)
            with torch.autocast('cpu',dtype=torch.float16):
                fp16=rope._get_freqs(2,'cpu');self.assertIs(fp16,returns[-1]);self.assertIs(rope._get_freqs(2,'cpu'),fp16)
            with torch.inference_mode():
                inf=rope._get_freqs(2,'cpu');self.assertIs(inf,returns[-1]);self.assertIs(rope._get_freqs(2,'cpu'),inf)
            self.assertIs(rope._get_freqs(2,'cpu'),first)
            self.assertIs(rope._get_freqs(3,'cpu')[0],rope.freqs_cos)
            rope._get_freqs(2,'cpu',1);rope._get_freqs(1,'cpu')
            self.assertEqual(rope._get_freqs(2,'cuda'),('delegated-cuda',))
            with torch.enable_grad():rope._get_freqs(2,'cpu')
        self.assertIs(rope.__dict__['_get_freqs'],previous)
        self.assertEqual((info['original_two_frame_build_calls'],info['cache_misses'],info['cache_hits'],info['delegated_calls']),(4,4,5,5))
        self.assertEqual(len(calls),9)
        self.assertEqual(info['setup_build_calls'],0)

    def test_math_precision_is_part_of_key_without_changing_settings(self):
        net=tiny();old=torch.get_float32_matmul_precision()
        try:
            with torch.no_grad(),cached_two_frame_rope(net) as info:
                torch.set_float32_matmul_precision('highest');a=net.feat_rope._get_freqs(2,'cpu')
                torch.set_float32_matmul_precision('high');b=net.feat_rope._get_freqs(2,'cpu')
                torch.set_float32_matmul_precision('highest');self.assertIs(net.feat_rope._get_freqs(2,'cpu'),a)
                self.assertIsNot(a,b)
            self.assertEqual(info['cache_misses'],2)
            self.assertEqual(torch.get_float32_matmul_precision(),'highest')
        finally:torch.set_float32_matmul_precision(old)

    def test_error_empty_context_nested_and_model_mutation_restore(self):
        net=tiny();before=_tensor_identity(net)
        with self.assertRaisesRegex(RuntimeError,'intentional'):
            with cached_two_frame_rope(net) as info:raise RuntimeError('intentional')
        self.assertEqual(info['tables'],[]);self.assertTrue(info['restored']);self.assertEqual(_tensor_identity(net),before)
        with cached_two_frame_rope(net):
            with self.assertRaises(ValueError):
                with cached_two_frame_rope(net):pass
        with self.assertRaisesRegex(RuntimeError,'mutation'):
            with cached_two_frame_rope(net):
                with torch.no_grad():net.feat_rope.base_freqs_t.add_(1)
        self.assertNotIn('_get_freqs',net.feat_rope.__dict__)

    def test_inference_table_value_mutation_is_detected_without_version(self):
        net=tiny()
        with self.assertRaisesRegex(RuntimeError,'mutation'):
            with torch.inference_mode(),cached_two_frame_rope(net) as info:
                table=net.feat_rope._get_freqs(2,'cpu');self.assertTrue(table[0].is_inference())
                table[0].add_(1)
        self.assertTrue(info['restored']);self.assertFalse(info['cached_tables_unchanged'])
        self.assertNotIn('_get_freqs',net.feat_rope.__dict__)

    def test_wrong_mode_device_and_original_failure_are_safe(self):
        net=tiny().train()
        with self.assertRaises(ValueError):
            with cached_two_frame_rope(net):pass
        net.eval()
        with patch.object(torch.cuda,'init',side_effect=AssertionError('No CUDA')):
            with self.assertRaises(ValueError):
                with cached_two_frame_rope(net,device='cuda'):pass
        original=net.feat_rope._get_freqs
        def failure(self,*args,**kwargs):raise RuntimeError('original failure')
        net.feat_rope._get_freqs=MethodType(failure,net.feat_rope);saved=net.feat_rope.__dict__['_get_freqs']
        with self.assertRaisesRegex(RuntimeError,'original failure'):
            with torch.no_grad(),cached_two_frame_rope(net) as info:net.feat_rope._get_freqs(2,'cpu')
        self.assertIs(net.feat_rope.__dict__['_get_freqs'],saved);self.assertTrue(info['restored'])
        self.assertEqual(info['cache_misses'],0);self.assertFalse(torch.cuda.is_initialized())


if __name__=='__main__':unittest.main(verbosity=2)
