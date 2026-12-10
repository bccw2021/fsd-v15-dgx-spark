"""Bounded CPU contracts for the paired2048->2304 LPIPS pilot.

Synthetic fixtures exercise guards only; no fixture is a real GPU preflight.
"""
import copy
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'source/MiniWorld'), str(ROOT/'tests')]
import train_miniworld_residual_perceptual_pilot as runner
import preflight_miniworld_residual_perceptual_pilot as preflight
import miniworld_deterministic_residual as residual
from test_miniworld_image_auxiliary_training import fixture, vae_fixture, TinyMetric
from test_miniworld_deterministic_residual import Probe
from test_miniworld_image_auxiliary_runner import ToyLoRA, same


def synthetic_parent():
    c = dict(schema='miniworld-deterministic-residual-training-v1', loss_kind=runner.LOSS_KIND,
        seed=17, windows=1024, lora_rank=8, lora_alpha=8., units_per_meter=.01,
        task_policy='alternating', updates=2048, checkpoints=[2048],
        residual=dict(time=.5, velocity_weight=1., rgb_weight=.5, perceptual_weight=1., perceptual={}),
        static_prior_cache={'directory':'/priors', 'index_sha256':'i', 'identity_sha256':'p'})
    return {'step':2048, 'config':c, 'lora_configuration':{},
        **{k:{} for k in runner.STATE_KEYS},
        'optimizer':{'state':{i:{'step':torch.tensor(2048.)} for i in range(118)}}}


class PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_parent_exact_family_complete_adam_and_rng(self):
        parent=synthetic_parent(); runner.validate_parent(parent)
        for change in ('step','family','weight','missing_rng','missing_moment','adam_step'):
            p=copy.deepcopy(parent)
            if change=='step':p['step']=1024
            elif change=='family':p['config']['loss_kind']='bridge'
            elif change=='weight':p['config']['residual']['perceptual_weight']=4.
            elif change=='missing_rng':p.pop('cuda_rng_state')
            elif change=='missing_moment':p['optimizer']['state'].pop(0)
            else:p['optimizer']['state'][0]['step']=torch.tensor(2047.)
            with self.subTest(change=change),self.assertRaises(ValueError):runner.validate_parent(p)

    def test_epoch2_sample_order_and_task_are_paired_256(self):
        ids=[f'train-{i:04d}' for i in range(1024)]
        expected=np.random.default_rng(np.random.SeedSequence([17,2])).permutation(1024)[:256]
        actual=[runner.sample_order(ids,s,17) for s in range(2048,2304)]
        self.assertEqual(actual,[ids[int(i)] for i in expected]);self.assertEqual(len(set(actual)),256)
        inv={'data_rows':{sid:{'eval_partition':'train'} for sid in ids}}
        tasks=runner.chosen_tasks(ids,inv)
        self.assertEqual([t['sample_id'] for t in tasks],actual[:2])
        self.assertEqual([t['current_slot'] for t in tasks],[1,2])
        inv['data_rows'][actual[0]]['eval_partition']='dev'
        with self.assertRaises(ValueError):runner.chosen_tasks(ids,inv)

    def test_resume_requires_own_initial_arm_complete_adam_and_fixed_budget(self):
        c={'updates':2304,'checkpoints':[2304],'arm':'control'};lc={'rank':8,'alpha':8.}
        self.assertEqual(runner.continuation_schedule(c,2304,2048),2304)
        state={'config':c,'plan_sha256':'plan','lora_configuration':lc,'lora':{'_extra_state':lc},
            'parent_step':2048,'resume_start_step':2048,'step':2048,'arm':'control',
            'optimizer':synthetic_parent()['optimizer']}
        runner.validate_pilot_resume(state,c,'plan',lc)
        for change in ('arm','complete','start','optimizer','plan'):
            s=copy.deepcopy(state)
            if change=='arm':s['arm']='perceptual4'
            elif change=='complete':s['step']=2304
            elif change=='start':s['resume_start_step']=0
            elif change=='optimizer':s['optimizer']['state'].pop(0)
            else:s['plan_sha256']='different'
            with self.subTest(change=change),self.assertRaises(ValueError):runner.validate_pilot_resume(s,c,'plan',lc)
        for start in (0,1024,2049,2304):
            with self.assertRaises(ValueError):runner.continuation_schedule(c,2304,start)
        with self.assertRaises(ValueError):runner.continuation_schedule(c,4096,2048)

    def test_both_arms_inherit_identical_adam_and_four_rng_after_construction(self):
        torch.manual_seed(17);np.random.seed(17);random.seed(17)
        u,l=torch.nn.Linear(2,2),ToyLoRA(2,2);o=runner.optimizer_for(u,l)
        def update(u,l,o):
            o.zero_grad(set_to_none=True);(u(torch.ones(1,2))+l(torch.ones(1,2))).square().mean().backward();o.step()
        update(u,l,o)
        for value in o.state.values():value['step']=torch.tensor(2048.)
        with patch('torch.cuda.get_rng_state',return_value=torch.tensor([17],dtype=torch.uint8)):
            parent=copy.deepcopy({'adapter':u.state_dict(),'lora':l.state_dict(),'lora_configuration':l.configuration(),
                'optimizer':o.state_dict(),**runner.capture_rng()})
        starts=[];afters=[]
        for arm in runner.ARMS:
            a,b=torch.nn.Linear(2,2),ToyLoRA(2,2);opt=runner.optimizer_for(a,b)
            torch.rand(9);random.random();np.random.random()
            with patch('torch.cuda.set_rng_state') as restore:
                # Separate real arms deserialize the checkpoint independently.
                # CPU Adam load may alias its source moments, so mirror that isolation.
                runner.inherit_parent(a,b,opt,copy.deepcopy(parent))
                restore.assert_called_once()
                self.assertTrue(torch.equal(restore.call_args.args[0],parent['cuda_rng_state']))
            with patch('torch.cuda.get_rng_state',return_value=parent['cuda_rng_state']):
                actual={'adapter':a.state_dict(),'lora':b.state_dict(),'optimizer':opt.state_dict(),**runner.capture_rng()}
            self.assertTrue(all(same(actual[k],parent[k]) for k in runner.STATE_KEYS))
            starts.append(copy.deepcopy(actual));update(a,b,opt);afters.append(copy.deepcopy(opt.state_dict()))
        self.assertTrue(same(starts[0],starts[1]));self.assertTrue(same(afters[0],afters[1]))
        self.assertTrue(all(int(v['step'])==2049 for v in afters[0]['state'].values()))

    def compute(self,arm,step,sample,condition,prior):
        net=Probe(True);vae=vae_fixture();metric=TinyMetric()
        with patch.object(residual,'forward_causal_prefix',side_effect=lambda n,x,t,c:n(x,t,c)):
            with preflight.capture_residual_trace() as trace:
                loss,metrics=residual.deterministic_residual_loss(net,sample,condition,step=step,
                    static_prior=prior,vae=vae,perceptual=metric,device='cpu',rgb_weight=.5,
                    perceptual_weight=runner.perceptual_weight(arm))
        proof=preflight.check_trace(trace,sample,condition,prior,step,metrics,loss.detach(),arm=arm)
        loss.backward()
        self.assertTrue(torch.isfinite(net.values.grad).all());self.assertGreater(net.values.grad.abs().sum(),0)
        self.assertTrue(all(p.grad is None for m in (vae.model,metric) for p in m.parameters()))
        return loss.detach(),metrics,trace,proof,net.values.grad

    def test_weighted_objective_actual_generated_prefix_and_trace_both_tasks(self):
        sample,condition,prior=fixture();before=torch.get_rng_state().clone()
        oldweight=__import__('preflight_miniworld_deterministic_residual').PERCEPTUAL_WEIGHT
        for step in (2048,2049):
            control=self.compute('control',step,sample,condition,prior)
            strong=self.compute('perceptual4',step,sample,condition,prior)
            self.assertTrue(torch.equal(control[2]['generated'],strong[2]['generated']))
            self.assertTrue(torch.equal(control[2]['prefix'],strong[2]['prefix']))
            self.assertAlmostEqual(float(strong[0]-control[0]),3*control[1]['perceptual_loss'],places=5)
            self.assertFalse(torch.equal(control[4],strong[4]))
            self.assertEqual(strong[3]['actual_forward_grad_modes'],[True] if step==2048 else [False,True])
            self.assertTrue(strong[3]['actual_generated_prefix_detached'])
            with self.assertRaises(RuntimeError):preflight.check_trace(strong[2],sample,condition,prior,step,strong[1],strong[0],arm='control')
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        self.assertEqual(oldweight,__import__('preflight_miniworld_deterministic_residual').PERCEPTUAL_WEIGHT)

    def test_nonactive_labels_never_generate_prefix_and_suffix_not_read(self):
        sample,condition,prior=fixture()
        for step in (2048,2049):
            base=self.compute('perceptual4',step,sample,condition,prior)
            altered=copy.deepcopy(sample);c=condition.clone();p=prior.clone()
            active=step%2+1
            altered['target_latents'][:,:,:active]=float('nan')
            if active==1:
                altered['target_latents'][:,:,2:]=float('nan');altered['rgb'][5:]=0
                c[:,2:]=float('nan');p[:,:,2:]=float('nan')
            else:altered['rgb'][1:5]=0
            result=self.compute('perceptual4',step,altered,c,p)
            self.assertTrue(torch.equal(base[0],result[0]));self.assertTrue(torch.equal(base[4],result[4]))
            self.assertTrue(torch.equal(base[2]['generated'],result[2]['generated']))

    def test_trace_rejects_teacher_prefix_time_and_detach_failures(self):
        sample,c,p=fixture();loss,metrics,trace,_,_=self.compute('perceptual4',2049,sample,c,p)
        for change in ('teacher','time','detach','no_gaussian'):
            t=copy.deepcopy(trace);m=dict(metrics)
            if change=='teacher':t['decoder']['prefix']=sample['target_latents'][:,:,1:2]
            elif change=='time':t['forwards'][1]['time']=torch.ones(1,3)
            elif change=='detach':t['prefix_requires_grad']=True
            else:m['gaussian_noise_used']=True
            with self.subTest(change=change),self.assertRaises(RuntimeError):preflight.check_trace(t,sample,c,p,2049,m,loss,arm='perceptual4')

    def test_config_only_pilot_weight_and_documented_provenance_differ(self):
        parent=synthetic_parent();ids=[f'train-{i}' for i in range(1024)]
        inv={'data_rows':{sid:{'eval_partition':'train'} for sid in ids}}
        args=SimpleNamespace(data_run=Path('/data'),parent=Path('/data/deterministic-residual/training/checkpoint-2048.pt'),
            prior_cache=Path('/priors'),arm='control',metadata_only=True)
        inherited={'state':parent,'config':parent['config'],'training_audit':{'sha256':'audit'},
            'candidate':{'sha256':'parent','training_provenance':{}}}
        configs=[]
        with patch.object(runner,'read_candidate',return_value=inherited) as validate,patch.object(runner,'static_prior_inventory',return_value={'index_sha256':'i','identity_sha256':'p'}):
            for arm in runner.ARMS:
                args.arm=arm;c,got,_,_=runner.config_for(args,inv,{},require_preflight=False)
                self.assertEqual(got,sorted(ids));self.assertEqual(c['residual']['perceptual_weight'],runner.ARMS[arm])
                self.assertEqual(c['parent_training_audit'],{'sha256':'audit'});configs.append(c)
            self.assertEqual(validate.call_args.args[0],Path('/data/deterministic-residual'))
            args.parent=Path('/wrong.pt')
            with self.assertRaises(ValueError):runner.config_for(args,inv,{},require_preflight=False)
        a,b=copy.deepcopy(configs)
        for c in (a,b):
            c.pop('arm');c.pop('loss');c['residual'].pop('perceptual_weight')
        self.assertEqual(a,b)
        self.assertEqual(parent['config']['residual']['perceptual_weight'],1.)
        with tempfile.TemporaryDirectory() as temp:
            self.assertEqual(runner.preflight_binding(temp,configs[0],parent,ids,inv,allow_pending=True)['status'],'pending_gpu_preflight')
            with self.assertRaises(FileNotFoundError):runner.preflight_binding(temp,configs[0],parent,ids,inv)
        c=copy.deepcopy(configs[0]);c['experiment_selection']['decision']={'sha256':'later'}
        self.assertEqual(runner.preflight_contract(c),runner.preflight_contract(configs[0]))


if __name__=='__main__':unittest.main(verbosity=2)
