"""Bounded CPU positives/negatives; synthetic logs do not establish actual training."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'source/MiniWorld')]
import audit_miniworld_residual_perceptual_pilot_training as a


def log_fixture(arm='control'):
    ids=[f'train{i:04}' for i in range(1024)];data={s:{'eval_partition':'train'} for s in ids}
    perm=np.random.default_rng(np.random.SeedSequence([17,2])).permutation(1024)
    rows=[]
    for i in range(256):
        task=i%2;slot=task+1;weight=a.ARMS[arm]
        rows.append(dict(step=2049+i,sample_id=ids[int(perm[i])],context_tasks=[task],arm=arm,
            loss_kind=a.KIND,prediction_kind=a.KIND,time=.5,current_slot=slot,rgb_weight=.5,perceptual_weight=weight,
            raw_frame_indices=list(range(1+4*task,5+4*task)),teacher_prefix=False,gaussian_noise_used=False,
            generated_prefix_detached=True,image_supervision_enabled=True,model_forward_calls=slot,generated_prefix_latents=task,
            seed_source='independent observed latent; static-prior slot0 ignored',loss=.4+.5*.2+weight*.3,
            latent_velocity_loss=.4,rgb_loss=.2,perceptual_loss=.3,image_loss_weighted=.1+weight*.3,
            gradient_norm=2.,elapsed_seconds=i+1.,generated_min=-1.,generated_max=1.,decoded_min=-1.,decoded_max=1.,decoded_saturated_fraction=0.))
    return ids,data,rows


def trace_fixture(slot):
    rng=np.random.default_rng(7);seed=rng.normal(size=(1,48,1,16,28)).astype(np.float32)
    prior=rng.normal(size=(1,48,3,16,28)).astype(np.float32)
    uve=rng.normal(size=(4,384,16,28)).astype(np.float32)
    condition=np.zeros((1,3,1105,16,28),np.float32);condition[:,:,720:1104]=uve[-1];condition[:,:,1104:]=1
    prefix=np.zeros((1,48,slot-1,16,28),np.float32);v=np.ones_like(seed)
    g=prior[:,:,slot:slot+1]+.5*v;target=np.zeros_like(prior)
    sample={'initial_latent':torch.from_numpy(seed),'uve_features':torch.from_numpy(uve),
        'rgb':torch.zeros(9,256,448,3,dtype=torch.uint8),'history_timestamp_s':torch.tensor([.7,.8,.9,1.],dtype=torch.float64),
        'history_speed_timestamp_s':torch.tensor([.7,.8,.9,1.],dtype=torch.float64),'history_speed_mps':torch.ones(4),
        'cutoff_timestamp_s':torch.tensor(1.,dtype=torch.float64),'target_latents':torch.from_numpy(target)}
    inputs=dict(observed_seed=seed,static_prior=prior,condition=condition,observed_rgb=sample['rgb'][0].numpy())
    outputs=dict(generated=g,prefix=prefix,velocity=v)
    for i in range(1,slot+1):
        t=np.zeros((1,i+1),np.float32);t[:,-1]=.5
        outputs.update({f'actual_dit_{i}_x':np.concatenate((seed,prefix if i==2 else seed[:,:,:0],prior[:,:,i:i+1]),axis=2),
            f'actual_dit_{i}_time':t,f'actual_dit_{i}_condition':condition[:,:i+1].copy()})
    row={'current_slot':slot,'latent_velocity_loss':float(np.mean((v-2*(target[:,:,slot:slot+1]-prior[:,:,slot:slot+1]))**2)),
         'clean_latent_mse':float(np.mean(g**2))}
    return inputs,outputs,row,sample,torch.from_numpy(prior)


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def test_epoch2_both_arms_and_tampered_budget_or_order(self):
        for arm in a.ARMS:
            ids,data,rows=log_fixture(arm);a.verify_rows(rows,ids,data,arm,a.Checks())
            for kind in ('epoch','task','weight','nonfinite','budget','partition'):
                r=copy.deepcopy(rows);d=copy.deepcopy(data)
                if kind=='epoch':r[0]['sample_id']=ids[0]
                elif kind=='task':r[0]['context_tasks']=[1]
                elif kind=='weight':r[0]['perceptual_weight']=9.
                elif kind=='nonfinite':r[1]['gradient_norm']=float('nan')
                elif kind=='budget':r.pop()
                else:d[r[0]['sample_id']]['eval_partition']='dev'
                with self.subTest(arm=arm,kind=kind),self.assertRaises(AssertionError):a.verify_rows(r,ids,d,arm,a.Checks())
    def test_actual_trace_inputs_prefix_time_and_label_boundaries(self):
        for slot in (1,2):
            inp,out,row,sample,prior=trace_fixture(slot)
            a.verify_trace_arrays(inp,out,row,sample,prior,a.Checks())
            for kind in ('prefix','time','condition','future','seed','generation','loss'):
                x=copy.deepcopy(inp);y=copy.deepcopy(out);r=copy.deepcopy(row)
                if kind=='prefix':y[f'actual_dit_{slot}_x'][0,0,0,0,0]+=1
                elif kind=='time':y[f'actual_dit_{slot}_time'][0,0]=.5
                elif kind=='condition':x['condition'][0,0,720,0,0]+=1
                elif kind=='future':x['labels']=np.zeros(1)
                elif kind=='seed':x['observed_seed'][0,0,0,0,0]+=1
                elif kind=='generation':y['generated'][0,0,0,0,0]+=1
                else:r['latent_velocity_loss']+=1
                with self.subTest(slot=slot,kind=kind),self.assertRaises(AssertionError):a.verify_trace_arrays(x,y,r,sample,prior,a.Checks())
    def test_readiness_never_passes_without_final_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            value=a.readiness(tmp);self.assertFalse(value['audit_passed']);self.assertEqual(value['status'],'pending_training_artifacts')
            value=a.read_audited_candidate(tmp,tmp,{},allow_pending=True)
            self.assertFalse(value['ready_for_gpu']);self.assertEqual(value['status'],'pending_training_and_audit')
    def test_config_only_perceptual_weight_can_differ(self):
        root=ROOT/'runs/miniworld-optimize-20261207'
        parent=json.loads((root/'deterministic-residual/experiment-plan.json').read_text())['config']
        cfg=json.loads((root/'residual-perceptual-pilot-control/experiment-plan.json').read_text())['config']
        a.verify_config(cfg,parent,a.Checks())
        for key,value in [('seed',18),('gradient_clip',2.),('new_updates',512)]:
            c=copy.deepcopy(cfg);c[key]=value
            with self.subTest(key=key),self.assertRaises(AssertionError):a.verify_config(c,parent,a.Checks())
        c=copy.deepcopy(cfg);c['residual']['rgb_weight']=1.
        with self.assertRaises(AssertionError):a.verify_config(c,parent,a.Checks())

if __name__=='__main__':unittest.main()
