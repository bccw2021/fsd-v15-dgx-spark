"""Small CPU contracts for the three-arm diagnostic runner; no model/data load."""
from contextlib import redirect_stdout
import copy
import inspect
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'source/MiniWorld')]
import torch
import benchmark_miniworld_fast_warm_v2 as runner


class RunnerTests(unittest.TestCase):
    def test_compile_patch_uses_established_limits_and_restores_on_error(self):
        expected={'recompile_limit':64,'accumulated_recompile_limit':256,'suppress_errors':False}
        self.assertEqual(runner.COMPILE_SETTINGS,expected)
        before={k:getattr(torch._dynamo.config,k) for k in expected}
        with self.assertRaisesRegex(RuntimeError,'sentinel'):
            with torch._dynamo.config.patch(**runner.COMPILE_SETTINGS):
                self.assertEqual({k:getattr(torch._dynamo.config,k) for k in expected},expected)
                raise RuntimeError('sentinel')
        self.assertEqual({k:getattr(torch._dynamo.config,k) for k in expected},before)
        self.assertIn('scripts/benchmark_miniworld_fast_warm_v2.py',runner.SOURCES)
        self.assertIn('scripts/benchmark_miniworld_fast_warm.py',runner.SOURCES)
        self.assertFalse(torch.cuda.is_initialized())

    def test_real_reused_function_signatures_accept_runner_calls(self):
        source,condition,noise,prior=object(),object(),object(),object()
        inspect.signature(runner.generate_warm_steps).bind(object(),source,condition,noise,prior,8)
        inspect.signature(runner.generate_fast_warm).bind(object(),source,condition,noise,prior,.5,steps=2,decoder_vae=object())
        inspect.signature(runner.fresh_vae).bind(object(),runner.CASES[2],'cuda')
        self.assertEqual(runner.CASES[2]['weights'],'all_bf16')
        self.assertTrue(runner.CASES[2]['channels_last_3d'])

    def test_repetition_and_compilation_claims_have_negative_controls(self):
        output=(np.zeros(2,dtype=np.uint8),np.zeros(2,dtype=np.float32),{})
        rows=[copy.deepcopy(output) for _ in range(3)];runner.assert_repeat_exact(rows)
        for field in (0,1):
            altered=copy.deepcopy(rows);altered[2][field][0]=1
            with self.assertRaises(ValueError):runner.assert_repeat_exact(altered)
        with self.assertRaises(ValueError):runner.assert_repeat_exact(rows[:2])
        runner.assert_steady_graphs('fused_bf16',0,14,14)
        runner.assert_steady_graphs('merged_fused_bf16',14,14,14)
        runner.assert_steady_graphs('original_fp32',0,0,0)
        for arm,values in (('fused_bf16',(0,0,0)),('fused_bf16',(0,14,15)),('merged_fused_bf16',(14,14,15)),('original_fp32',(0,0,1))):
            with self.subTest(arm=arm,values=values),self.assertRaises(RuntimeError):runner.assert_steady_graphs(arm,*values)

    def test_metadata_is_pending_until_independent_reference_ready_and_never_loads_gpu(self):
        ids=[f's{i}' for i in range(4)]
        inv={'manifest_path':'unused.json','data_rows':{sid:{'route':sid} for sid in ids}}
        for pending in (True,False):
            ref={'status':'pending_reference','ready_for_gpu':False,'missing':['audit.json']} if pending else {'status':'passed','plan':{'preview_ids':ids}}
            stream=io.StringIO()
            with patch.object(sys,'argv',['benchmark','--reference','reference','--data-run','data','--out','out','--steps','2','--metadata-only']), \
                 patch.object(runner,'inventory',return_value=inv),patch.object(Path,'read_text',return_value='{}'), \
                 patch.object(runner,'newdev_ids',return_value=ids),patch.object(runner,'read_reference',return_value=ref) as reader, \
                 patch.object(runner,'load_sample',side_effect=AssertionError('Metadata loaded sample payload')), \
                 patch.object(runner,'MotionEngine',side_effect=AssertionError('Metadata loaded GPU model')), \
                 patch.object(runner,'fresh_vae',side_effect=AssertionError('Metadata loaded VAE')),redirect_stdout(stream):
                runner.main()
            saved=json.loads(stream.getvalue());self.assertEqual(saved['ready_for_gpu'],not pending)
            self.assertEqual(reader.call_args.kwargs,{'allow_pending':True});self.assertFalse(saved['cuda_initialized'])
            self.assertFalse(saved['test_evaluated'])
        self.assertFalse(torch.cuda.is_initialized())


if __name__=='__main__':unittest.main(verbosity=2)
