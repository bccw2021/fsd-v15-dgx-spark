"""CPU checks of benchmark audit precision/timing/compile and numerical helpers."""
from pathlib import Path
import copy
import sys
import unittest
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'source/MiniWorld'),str(ROOT/'tests')]
import audit_miniworld_fast_warm as audit
from audit_miniworld_lora_common import Checks
from test_audit_miniworld_image_strong_steps import timing
from evaluate_miniworld_lora_speed import numerical_comparison


def row(arm):
    t=timing(1);t.update(sampling_steps=1,cfg=1.,start_noise_time=.5,
        vae_dtype='float32' if arm=='original_fp32' else 'bfloat16',condition_shape=[1,3,1105,16,28],condition_dtype='torch.float32',noise_sha256='noise')
    if arm!='original_fp32':
        t.update(decoder_precision={'weights':'all_bf16','autocast_dtype':'torch.bfloat16','channels_last_3d':True,'conv3d_modules':1,'scale':['originalfp32']},
            nonfinite_raw_elements_per_chunk=[0,0],device='cuda:0')
        for k in ('finite_check_reduction_included','finite_check_gpu_reduction_included','decode_end_included'):t[k]=True
        for k in ('finite_check_cpu_read_included','rgb_conversion_and_cpu_transfer_included','decode_begin_reset_included',
            'prior_encoder_cost_included','seed_uve_encoder_cost_included','input_hash_and_precision_validation_included',
            'compiled_by_helper','attention_merged_by_helper','generation_quality_and_latency_validated'):t[k]=False
    return t


def runtime():
    fusion={'count':29,'pairs':[{'norm':f'n{i}','silu':f'a{i}'} for i in range(29)],'fullgraph':True,'dynamic':False,'options':{'triton.cudagraphs':False}}
    values={}
    for arm in audit.ARMS:
        values[arm]={'graphs_before':0 if arm!='merged_fused_bf16' else 14,'graphs_after_warmup':0 if arm=='original_fp32' else 14,
            'graphs_after_steady':0 if arm=='original_fp32' else 14,'setup_seconds':.2,'warmup_order':['first_call_after_configuration','second_warmup_call'],
            'warmup_timings':[{'generation_seconds':1.},{'generation_seconds':.8}], 'first_configuration_call_including_setup_seconds':1.2,
            'fusion':{'count':0} if arm=='original_fp32' else copy.deepcopy(fusion),'merge':{'count':0}}
    values['merged_fused_bf16']['merge']={'targets':['a','b'],'count':2,'construction_precision':'IEEE FP32',
        'additional_weight_bytes':100,'original_parameters_mutated':False,'rounding_equivalent_under_bf16_autocast':False}
    return values


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_all_precision_scopes_and_input_time_changes_are_rejected(self):
        for arm in audit.ARMS:audit.validate_run_timing(row(arm),arm,1,{'noise_sha256':'noise'},['originalfp32'],Checks())
        for change in ('noise','dtype','scale','finite','cpu','cost','steps'):
            t=row('fused_bf16')
            if change=='noise':t['noise_sha256']='wrong'
            elif change=='dtype':t['vae_dtype']='float32'
            elif change=='scale':t['decoder_precision']['scale']=['bf16-rounded']
            elif change=='finite':t['nonfinite_raw_elements_per_chunk']=[0,1]
            elif change=='cpu':t['finite_check_cpu_read_included']=True
            elif change=='cost':t['decode_seconds']+=.1
            else:t['sampling_steps']=2
            with self.subTest(change=change),self.assertRaises(AssertionError):
                audit.validate_run_timing(t,'fused_bf16',1,{'noise_sha256':'noise'},['originalfp32'],Checks())

    def test_compile_merge_cold_and_steady_runtime_contracts(self):
        audit.validate_runtime(runtime(),['a','b'],Checks())
        for change in ('fallback','steady','cold','pairs','merge','rounding','order'):
            r=runtime();f=r['fused_bf16'];m=r['merged_fused_bf16']
            if change=='fallback':f['graphs_after_warmup']=f['graphs_after_steady']=0
            elif change=='steady':f['graphs_after_steady']+=1
            elif change=='cold':f['first_configuration_call_including_setup_seconds']-=.2
            elif change=='pairs':f['fusion']['pairs'][1]=f['fusion']['pairs'][0]
            elif change=='merge':f['merge']={'count':2}
            elif change=='rounding':m['merge']['rounding_equivalent_under_bf16_autocast']=True
            else:m['graphs_before']=15
            with self.subTest(change=change),self.assertRaises(AssertionError):audit.validate_runtime(r,['a','b'],Checks())

    def test_saved_numerical_comparison_and_no_cuda(self):
        before={'prediction':np.zeros((9,2,2,3),np.uint8),'latents':np.zeros((1,2,3,2,2),np.float32)}
        after=copy.deepcopy(before);after['prediction'][2,0,0,0]=7;after['latents'][0,0,2,0,0]=.25
        computed=audit.comparison(after,before);expected=numerical_comparison(after['prediction'],after['latents'],before['prediction'],before['latents'])
        self.assertEqual(computed,expected);self.assertEqual(computed['rgb_max_abs_0_255'],7)
        self.assertEqual(computed['latent_max_abs'],.25);self.assertFalse(computed['latent_exact'])
        self.assertFalse(torch.cuda.is_initialized())


if __name__=='__main__':unittest.main(verbosity=2)
