"""Bounded CPU metric/CI, compiler accounting and seed/finite audit contracts."""
import copy
from pathlib import Path
import sys
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'source/MiniWorld')]
import audit_miniworld_perceptual4_compiled as a
import evaluate_miniworld_perceptual4_compiled as e
from audit_miniworld_lora_common import Checks
from audit_miniworld_deterministic_residual_evaluation import compare_tree
from test_evaluate_miniworld_perceptual4_compiled import Contracts


def fixture():
    calls=[];g=7
    for i in range(68):
        if i==2:g=20
        delta=(3,2)[i] if i<2 else 0
        calls.append({'index':i,'frames':2+i%2,'first_shape_call':i<2,'status':'complete',
            'unique_graphs_before':g,'unique_graphs_after':g+delta,'new_graphs':delta,
            'host_dispatch_seconds':.01});g+=delta
    def timing(i):
        return {'model_forward_compiled':True,'compiled_call_start':2*i,'compiled_call_end':2*i+2,
            'model_seconds':.2,'rope_cache_v2':False,'clone_elision':False}
    runtime={'fusion':{'count':29,'pairs':[{'norm':f'n{i}','silu':f's{i}'} for i in range(29)],
        'fullgraph':True,'dynamic':False,'options':{'triton.cudagraphs':False}},
        'graphs_before_warmup':7,'graphs_after_warmup':20,'graphs_after_steady':20,
        'compiler_counters_after_warmup':{'stats':{'unique_graphs':20}},
        'compiler_counters_after_steady':{'stats':{'unique_graphs':20}},
        'compiler_phase_times_after_warmup':'compiled two prefix shapes and RMS paths',
        'fresh_decoder_load_seconds':1.,'setup_seconds':.01,'rope':None,
        'warmup_graph_partition':{'model_graphs':5,'decoder_graphs':8},
        'warmups':[{'graphs_before':7 if i==0 else 20,'graphs_after':20,'timing':timing(i)} for i in range(2)],
        'compiled_forward':{'schema':'miniworld-compiled-residual-forward-v1','backend':'inductor',
            'compile_configuration':{'fullgraph':True,'dynamic':False,**a.COMPILE_SETTINGS},
            'setup_seconds':.005,'restored':True,'model_tensors_unchanged':True,
            'gpu_numerical_or_latency_verified':False,'future_labels_accepted':False,'calls':calls,
            'precision_context':{'autocast_enabled':True,'autocast_dtype':'torch.bfloat16',
                'inference_mode':True,'grad_enabled':False,'float32_matmul_precision':'high',
                'cuda_matmul_allow_tf32':True,'cuda_matmul_allow_fp16_reduced_precision_reduction':True,
                'cuda_matmul_allow_bf16_reduced_precision_reduction':True}}}
    restoration={k:True for k in ('original_forward_binding_restored','compiled_context_restored',
        'compiled_context_model_tensors_unchanged','original_DiT_parameters_unchanged',
        'original_DiT_modules_restored','BF16_decoder_parameters_unchanged',
        'BF16_decoder_modules_restored','BF16_decoder_cache_cleared')}
    rows=[{'mode':a.FAST,**timing(i+2)} for i in range(32)]
    return runtime,restoration,rows


class CompiledAuditContracts(unittest.TestCase):
    def test_independent_route_summary_quality_and_speed_match(self):
        Contracts.setUpClass();rows=copy.deepcopy(Contracts.history+Contracts.compiled)
        actual=a.recompute_summary(rows,Contracts.samples,Checks());expected=e.summarize(rows,Contracts.samples)
        for key,value in actual.items():compare_tree(value,expected[key],Checks())
        self.assertTrue(actual['development_quality_gate']['all_three_baselines_passed_on_dev'])
        rows[-1]['generation_seconds']=.81
        self.assertFalse(a.recompute_summary(rows,Contracts.samples,Checks())['development_speed_diagnostic']['all32_below_threshold'])

    def test_missing_frame_cohort_and_nonfinite_timing_rejected(self):
        Contracts.setUpClass();good=copy.deepcopy(Contracts.history+Contracts.compiled)
        cases=[good[:-1]]
        for key,value in (('evaluated_frame_indices',list(range(8))),('partition','test'),
            ('generation_seconds',float('nan')),('model_seconds',0)):
            rows=copy.deepcopy(good);rows[-1][key]=value;cases.append(rows)
        for rows in cases:
            with self.assertRaises(AssertionError):a.recompute_summary(rows,Contracts.samples,Checks())

    def test_nonfixed_graph_counts_but_complete_68_call_accounting(self):
        runtime,restoration,rows=fixture()
        warm,info=a.validate_compiled_runtime(runtime,restoration,rows,Checks())
        self.assertEqual(warm,20);self.assertEqual(info['first_prefix_graphs'],5)
        self.assertEqual(info['first_decoder_graphs'],8);self.assertEqual(info['compiled_forward_calls'],68)
        for kind in ('missing','recompile','wrong_index','no_decoder','second_warm','restore','host_time'):
            r=copy.deepcopy(runtime);s=copy.deepcopy(restoration);x=copy.deepcopy(rows)
            if kind=='missing':r['compiled_forward']['calls'].pop()
            elif kind=='recompile':r['compiled_forward']['calls'][10]['new_graphs']=1
            elif kind=='wrong_index':x[-1]['compiled_call_start']=0
            elif kind=='no_decoder':r['warmup_graph_partition']['decoder_graphs']=0
            elif kind=='second_warm':r['warmups'][1]['graphs_after']=21
            elif kind=='restore':s['compiled_context_restored']=False
            else:r['compiled_forward']['calls'][0]['host_dispatch_seconds']=1
            with self.subTest(kind=kind),self.assertRaises(AssertionError):a.validate_compiled_runtime(r,s,x,Checks())

    def test_allow_compiled_latent_difference_but_not_seed_or_parity_error(self):
        seed=np.zeros((1,48,1,16,28),np.float32)
        original={'prediction':np.zeros((9,256,448,3),np.uint8),'latents':np.zeros((1,48,3,16,28),np.float32)}
        changed={k:v.copy() for k,v in original.items()};changed['latents'][:,:,1:]=.07
        changed['prediction'][1:]=1
        out=a.compare_saved_output(changed,original,seed,False,Checks())
        self.assertFalse(out['latent_exact']);self.assertTrue(out['observed_seed_exact'])
        with self.assertRaises(AssertionError):a.compare_saved_output(changed,original,seed,True,Checks())
        changed['latents'][:,:,0]=.01
        with self.assertRaises(AssertionError):a.compare_saved_output(changed,original,seed,False,Checks())
        changed['latents'][:,:,0]=0;changed['latents'][:,:,2]=np.nan
        with self.assertRaises(AssertionError):a.compare_saved_output(changed,original,seed,False,Checks())


if __name__=='__main__':unittest.main(verbosity=2)
