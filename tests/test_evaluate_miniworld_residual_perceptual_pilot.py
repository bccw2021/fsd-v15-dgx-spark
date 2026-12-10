"""CPU reader, pairing, ordering and summary contracts; no CUDA/GPU simulation."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import evaluate_miniworld_residual_perceptual_pilot as e


def fixture():
    samples=[{'sample_id':f'r{r}-{i}','route':f'route{r}','recording_day':f'day{r}',
        'partition':'dev','split':'val'} for r in range(4) for i in range(8)]
    rows=[]
    for index,s in enumerate(samples):
        for m in (*e.HISTORY,*e.MODES.values()):
            candidate=m in e.MODES.values();isstrong=m==e.MODES['perceptual4']
            row={**s,'mode':m,'lpips':.3-(.1 if candidate else 0)-(.05 if isstrong else 0),
                'ssim':.5+(.1 if candidate else 0)+(.05 if isstrong else 0),'psnr_db':20.+candidate+isstrong,
                'evaluated_frame_indices':list(range(1,9)),
                'condition_sha256':'c','pose_sha256':'p','uve_sha256':'u','validity_sha256':'v',
                'prior_sha256':'prior','observed_seed_sha256':'seed','input_file_sha256':'input','prior_file_sha256':'pfile',
                'generation_timing_is_current_run':candidate}
            if candidate:row.update(time=.5,model_forward_calls=2,gaussian_noise_used=False,teacher_prefix=False,
                vae_dtype='float32',sampling_steps=None,cfg=1.,generation_seconds=1.,model_seconds=.2,decode_seconds=.8,
                arm_generation_index=index+1,first_candidate_call_after_parent_parity=index==0)
            rows.append(row)
    return samples,rows


class EvaluatorTests(unittest.TestCase):
    def test_reference_reader_adds_bound_results_missing_from_frozen_api(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);rows=[{'sample_id':'sid','mode':m,'raw_file':m+'.npz','raw_sha256':m} for m in e.HISTORY]
            data={'plan':{'fixture':True},'rows':rows};(root/'results.json').write_text(json.dumps(data))
            reference={'ready_for_gpu':True,'directory':root,'plan':data['plan'],
                'identity':{'results_json_sha256':e.sha256(root/'results.json')},
                'audit':{'raw_artifact_sha256':{r['raw_file']:r['raw_sha256'] for r in rows}}}
            self.assertNotIn('results',reference)
            with patch.object(e,'read_reference',return_value=reference):
                result=e.read_pilot_reference(root,{},['sid'])
                self.assertEqual(result['results'],data)
                (root/'results.json').write_text(json.dumps({**data,'rows':rows[:-1]}))
                with self.assertRaises(ValueError):e.read_pilot_reference(root,{},['sid'])
                reference['identity']['results_json_sha256']=e.sha256(root/'results.json')
                with self.assertRaises(ValueError):e.read_pilot_reference(root,{},['sid'])
            with patch.object(e,'read_reference',return_value={'ready_for_gpu':False,'status':'pending_reference'}):
                self.assertEqual(e.read_pilot_reference(root,{},[],allow_pending=True)['status'],'pending_reference')

    def test_pair_rejects_unplanned_loss_optimizer_parent_or_rng_differences(self):
        lora={'rank':8,'alpha':8.};reference={'candidate':{'sha256':'parent','lora_configuration':lora}}
        def candidate(arm):return {'ready_for_gpu':True,'candidate':{'step':2304,'lora_configuration':lora},
            'config':{'arm':arm,'warm_start':{'sha256':'parent'},'loss':arm,'pilot_preflight':{'different':arm},
                'residual':{'perceptual_weight':1. if arm=='control' else 4.,'rgb_weight':.5},'lr':1e-4},
            'initial_component_sha256':{'optimizer':'adam','rng':'same'}}
        cs={a:candidate(a) for a in e.ARMS};e.validate_pair(cs,reference)
        for change in ('parent','rng','weight','lr','wrong_arm','step'):
            bad=copy.deepcopy(cs);c=bad['perceptual4']
            if change=='parent':c['config']['warm_start']['sha256']='wrong'
            elif change=='rng':c['initial_component_sha256']['rng']='different'
            elif change=='weight':c['config']['residual']['perceptual_weight']=3.
            elif change=='lr':c['config']['lr']=.01
            elif change=='wrong_arm':c['config']['arm']='control'
            else:c['candidate']['step']=2048
            with self.subTest(change=change),self.assertRaises(ValueError):e.validate_pair(bad,reference)

    def test_all_four_parities_must_finish_before_candidate_continuation(self):
        ids=['a','b','c','d'];events=[]
        def verify(sid):events.append('parent_'+sid);return {'sample_id':sid,'rgb_exact':True,'latent_exact':True}
        e.run_parent_parities(ids,verify);events.append('candidate')
        self.assertEqual(events,['parent_a','parent_b','parent_c','parent_d','candidate'])
        for index in range(4):
            events=[]
            def fail(sid):
                events.append('parent_'+sid)
                return {'sample_id':sid,'rgb_exact':sid!=ids[index],'latent_exact':True}
            with self.assertRaises(ValueError):
                e.run_parent_parities(ids,fail);events.append('candidate')
            self.assertNotIn('candidate',events)
        with self.assertRaises(ValueError):e.run_parent_parities(['a']*4,verify)

    def test_switch_reloads_both_states_even_if_previous_motion_is_active(self):
        class Lora(torch.nn.Linear):
            def configuration(self):return {'rank':8,'alpha':8.}
        class Engine:
            def __init__(self):self.model=torch.nn.Linear(1,1);self.adapter=torch.nn.Linear(1,1);self.states={};self.active='motion'
            def activate(self,name):
                if self.active!=name:self.adapter.load_state_dict(self.states[name]);self.active=name
        lora=Lora(1,1);engine=Engine()
        for value in (1.,4.,1.,4.):
            state={'lora_configuration':lora.configuration(),
                'lora':{k:torch.full_like(v,value) for k,v in lora.state_dict().items()},
                'adapter':{k:torch.full_like(v,10+value) for k,v in engine.adapter.state_dict().items()}}
            e.activate_candidate(engine,lora,state)
            self.assertEqual(float(lora.weight),value);self.assertEqual(float(engine.adapter.weight),10+value)
            self.assertFalse(engine.model.training)

    def test_complete192_route_ci_metrics_and_no_final_test_authorization(self):
        samples,rows=fixture();result=e.summarize(rows,samples)
        pair=result['perceptual4_minus_control']
        np.testing.assert_allclose(pair['lpips']['route_bootstrap_95pct'],[-.05,-.05],atol=1e-14)
        np.testing.assert_allclose(pair['ssim']['route_bootstrap_95pct'],[.05,.05],atol=1e-14)
        self.assertFalse(result['overall_passed']);self.assertFalse(result['test_evaluated'])
        self.assertFalse(result['selection_is_final_test_authorization'])
        self.assertTrue(all(x['all_three_baselines_passed_on_dev'] for x in result['development_quality_gate'].values()))
        self.assertEqual(result['timing_seconds'][e.MODES['control']]['generation_seconds']['p50'],1.)

    def test_summary_rejects_test_labels_inputs_timing_and_missing_or_duplicate_rows(self):
        samples,rows=fixture()
        for change in ('test','frame0','input','noise','historical_time','nan_time','cfg','first_call','missing','duplicate'):
            bad=copy.deepcopy(rows);row=next(r for r in bad if r['mode']==e.MODES['control'])
            if change=='test':row['partition']='test'
            elif change=='frame0':row['evaluated_frame_indices']=list(range(8))
            elif change=='input':row['input_file_sha256']='wrong'
            elif change=='noise':row['noise_seed']=17
            elif change=='historical_time':bad[0]['generation_timing_is_current_run']=True
            elif change=='nan_time':row['generation_seconds']=float('nan')
            elif change=='cfg':row['cfg']=2.
            elif change=='first_call':row['first_candidate_call_after_parent_parity']=False
            elif change=='missing':bad.pop()
            else:bad[-1]=copy.deepcopy(bad[-2])
            with self.subTest(change=change),self.assertRaises(ValueError):e.summarize(bad,samples)


if __name__=='__main__':unittest.main(verbosity=2)
