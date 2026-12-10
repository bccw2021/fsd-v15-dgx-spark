"""Small CPU arithmetic/protocol negatives; no model, data or GPU access."""
import copy
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'source/MiniWorld')]
import numpy as np
from audit_miniworld_lora_common import Checks
from audit_miniworld_compiled_residual_forward import expected_schedule, summary, latent_statistics, validate_runtime, CONFIG


def records():
    ids=['a','b','c','d']; rows=[]
    for item in expected_schedule(ids):
        rows.append({**item,'model_wall_seconds':.2 if item['arm']=='eager' else .1,'graphs_before':2,'graphs_after':2})
    return ids,rows


def runtime():
    calls=[]
    for i in range(28):
        before=min(i,2); after=min(i+1,2)
        calls.append({'index':i,'frames':2+i%2,'first_shape_call':i<2,'status':'complete',
            'unique_graphs_before':before,'unique_graphs_after':after,'new_graphs':after-before,
            'host_dispatch_seconds':.01})
    return {'forward_binding_restored':True,'model_parameters_unchanged':True,
        'graphs_before_warmup':0,'graphs_after_warmup':2,'graphs_after_steady':2,
        'compiler_counters_after_warmup':{'stats':{'unique_graphs':2}},
        'compiler_counters_after_steady':{'stats':{'unique_graphs':2}},
        'warmups':[{'arm':a,'model_wall_seconds':.2} for a in ('eager','eager','compiled','compiled')],
        'compiled':{'schema':'miniworld-compiled-residual-forward-v1','backend':'inductor',
            'compile_configuration':{k:v for k,v in CONFIG.items() if k!='backend'},'setup_seconds':.01,
            'restored':True,'model_tensors_unchanged':True,'gpu_numerical_or_latency_verified':False,
            'future_labels_accepted':False,'calls':calls,'precision_context':{'autocast_enabled':True,
                'autocast_dtype':'torch.bfloat16','inference_mode':True,'grad_enabled':False,
                'float32_matmul_precision':'highest','cuda_matmul_allow_tf32':False,
                'cuda_matmul_allow_fp16_reduced_precision_reduction':True,
                'cuda_matmul_allow_bf16_reduced_precision_reduction':True}}}


class AuditTests(unittest.TestCase):
    def test_independent_summary_and_schedule_negative(self):
        ids,rows=records(); result=summary(rows,ids,Checks())
        self.assertEqual(result['eager']['p50_model_s'],.2)
        self.assertAlmostEqual(result['paired_compiled_minus_eager_s']['median'],-.1)
        changed=copy.deepcopy(rows);changed[0],changed[1]=changed[1],changed[0]
        with self.assertRaises(AssertionError):summary(changed,ids,Checks())
        changed=copy.deepcopy(rows);changed[2]['model_wall_seconds']=float('nan')
        with self.assertRaises(AssertionError):summary(changed,ids,Checks())

    def test_latent_diff_seed_dtype_and_nonfinite(self):
        base=np.zeros((1,48,3,16,28),np.float32);new=base.copy();new[:,:,1]=.25
        result=latent_statistics(new,base,base[:,:,:1],Checks())
        self.assertEqual(result['latent_max_abs_per_frame'],[0.,.25,0.])
        self.assertAlmostEqual(result['latent_mean_abs'],.25/3)
        for kind in ('seed','dtype','nan'):
            changed=new.copy()
            if kind=='seed':changed[:,:,0]=1
            elif kind=='dtype':changed=changed.astype(np.float64)
            else:changed[:,:,2]=float('nan')
            with self.subTest(kind=kind),self.assertRaises(AssertionError):
                latent_statistics(changed,base,base[:,:,:1],Checks())

    def test_two_graphs_and_steady_accounting_negative(self):
        _,rows=records();good=runtime()
        self.assertEqual(validate_runtime(good,rows,Checks())['compiled_forward_calls'],28)
        for kind in ('fallback','recompile','context','restore','count','host_time'):
            changed=copy.deepcopy(good)
            if kind=='fallback':changed['graphs_after_warmup']=0
            elif kind=='recompile':changed['compiled']['calls'][4]['new_graphs']=1
            elif kind=='context':changed['compiled']['precision_context']['inference_mode']=False
            elif kind=='restore':changed['forward_binding_restored']=False
            elif kind=='count':changed['compiled']['calls'].pop()
            else:changed['compiled']['calls'][0]['host_dispatch_seconds']=1
            with self.subTest(kind=kind),self.assertRaises(AssertionError):validate_runtime(changed,rows,Checks())


if __name__=='__main__':unittest.main(verbosity=2)
