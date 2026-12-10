"""CPU positive/negative controls for the independent saved-output audit."""
from pathlib import Path
import copy
import sys
import unittest
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'source/MiniWorld'),str(ROOT/'tests')]
import audit_miniworld_image_strong_steps as audit
from audit_miniworld_lora_common import Checks
from evaluate_miniworld_image_strong_steps import summarize
import test_evaluate_miniworld_image_strong_steps as fixtures
samples=fixtures.samples
from evaluate_miniworld_lora_speed import numerical_comparison
from miniworld_causal_warm_start import sample_causal_warm_start
from test_miniworld_sequential_fast import model,tensors


def timing(steps):
    seed,noise,condition=tensors(3)
    result=sample_causal_warm_start(model(),seed,condition,gaussian_noise=noise,
        static_prior=noise,start_noise_time=.5,steps=steps,cfg_scale=1.,chunk_size=2,timestep_shift=2.667)
    m=result.metadata
    # Keep the real sampler's structural metadata, set a deterministic clock.
    m['chunks'][0].update(chunk_seconds=.1,complete_seconds=.1)
    m['chunks'][1].update(chunk_seconds=.2,complete_seconds=.7)
    m['total_seconds']=1.
    return dict(generation_seconds=1.2,decode_seconds=.4,decode_chunk_seconds=[.2,.2],
        sampler_and_overhead_seconds=.8,denoise_and_commit_chunk_seconds=[.1,.2],
        first_four_future_ready_seconds=.3,second_four_future_interval_seconds=.6,
        all_eight_future_ready_seconds=.9,stream_group_ready_seconds=[.3,.9],
        condition_seconds=.05,prior_encode_seconds=.25,standalone_inference_seconds_including_prior_encode=1.5,
        sampler=m,peak_cuda_allocated_bytes=1234)


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_real_sampler_metadata_and_all_timing_controls(self):
        for steps in (1,2,4,8):audit.validate_timing(timing(steps),steps,Checks())
        for change in ('cost','decode','ready','forward','denoise','cache','precisiontime','missing','nonfinite','peak'):
            row=timing(2)
            if change=='cost':row['standalone_inference_seconds_including_prior_encode']-=.25
            elif change=='decode':row['decode_seconds']+=.1
            elif change=='ready':row['stream_group_ready_seconds'][1]=2.
            elif change=='forward':row['sampler']['model_forward_calls']-=1
            elif change=='denoise':row['sampler']['chunks'][1]['denoise_steps']=1
            elif change=='cache':row['sampler']['use_cache']=False
            elif change=='precisiontime':row['sampler']['timestep_shift']=1.
            elif change=='missing':row['decode_chunk_seconds'].pop()
            elif change=='nonfinite':row['prior_encode_seconds']=float('nan')
            else:row['peak_cuda_allocated_bytes']=0
            with self.subTest(change=change),self.assertRaises(AssertionError):audit.validate_timing(row,2,Checks())

    def test_paired_observations_and_latest_uve_only(self):
        sample={'initial_latent':torch.zeros(1,48,1,16,28),'rgb':torch.zeros(9,256,448,3,dtype=torch.uint8),
            'uve_features':torch.arange(4*384*16*28,dtype=torch.float32).reshape(4,384,16,28)}
        c=np.zeros((1,3,1105,16,28),np.float32);c[:,:,720:1104]=sample['uve_features'][-1:].numpy()[None];c[:,:,1104:]=1
        actual={'condition':c,'gaussian_noise':np.zeros((1,48,3,16,28),np.float32),
            'initial_latent':sample['initial_latent'].numpy(),'observed_rgb':sample['rgb'][0].numpy()}
        audit.validate_actual_inputs(actual,copy.deepcopy(actual),sample,Checks())
        for key in actual:
            old=copy.deepcopy(actual);old[key].flat[0]+=1
            with self.subTest(changed=key),self.assertRaises(AssertionError):audit.validate_actual_inputs(actual,old,sample,Checks())
        for key in ('condition','initial_latent'):
            bad=copy.deepcopy(actual);bad[key]=bad[key].astype(np.float64)
            with self.assertRaises(AssertionError):audit.validate_actual_inputs(bad,bad,sample,Checks())
        bad=copy.deepcopy(actual);bad['condition'][:,:,720:1104]=sample['uve_features'][0].numpy()
        with self.assertRaises(AssertionError):audit.validate_actual_inputs(bad,bad,sample,Checks())
        bad=copy.deepcopy(actual);bad['target_latents']=np.zeros(1)
        with self.assertRaises(AssertionError):audit.validate_actual_inputs(bad,bad,sample,Checks())

    def test_exact_parity_rejects_rgb_latent_and_false_zero_metadata(self):
        original={'prediction':np.zeros((9,256,448,3),np.uint8),'latents':np.zeros((1,48,3,16,28),np.float32)}
        row=numerical_comparison(original['prediction'],original['latents'],original['prediction'],original['latents'])
        audit.validate_parity(row,copy.deepcopy(original),original,Checks())
        for key in original:
            bad=copy.deepcopy(original);bad[key].flat[-1]=1
            with self.assertRaises(AssertionError):audit.validate_parity(row,bad,original,Checks())
        for key in ('rgb_exact','latent_exact','rgb_max_abs_per_frame','latent_mean_abs'):
            bad=copy.deepcopy(row);bad[key]=False if key.endswith('exact') else [0]*8 if key.endswith('frame') else 1.
            with self.assertRaises(AssertionError):audit.validate_parity(bad,original,original,Checks())

    def test_supplemental_weak_and_bridge_never_enter_copied288(self):
        cohort=samples();ids=sorted(r['sample_id'] for r in cohort)
        main=[dict(s,mode=m) for s in cohort for m in (*audit.WARM_MODES,'bridge2048_rho0.5',audit.CORRECT)]
        weak=[dict(s,mode='image_auxiliary2048_rho0.5') for s in cohort]
        plan=dict(candidate_mode=audit.CORRECT,reused_rows=288,reference_supplemental_weak_rows=32,historical_weak_rows_copied=0)
        ref=dict(rows=main,historical_weak_rows=weak,plan={'historical_weak_reference':{'audit':'bound'}})
        evidence={'historical_weak_rows':32,'historical_weak_comparison_verified':{'reference_binding':{'audit':'bound'},'outside_frozen_baseline_matrix':True}}
        origins=audit.reference_origins(plan,ref,evidence,ids,Checks());self.assertEqual(len(origins),288)
        self.assertTrue(all(mode in (*audit.WARM_MODES,audit.CORRECT) for _,mode in origins))
        for changed in (main+weak,main[:-1]+[weak[0]],main[:-1]+[main[0]]):
            with self.assertRaises(AssertionError):audit.reference_origins(plan,dict(ref,rows=changed),evidence,ids,Checks())
        with self.assertRaises(AssertionError):audit.reference_origins(dict(plan,historical_weak_rows_copied=32),ref,evidence,ids,Checks())

    def test_independent_route_bootstrap_three_gates_and_phase_summaries(self):
        cohort,rows=fixtures.StepTests().matrix();data={s['sample_id']:s for s in cohort};ids=sorted(data)
        expected=summarize(rows,cohort)
        computed=audit.recompute_summary(rows,rows,ids,data,Checks())
        for value,key in zip(computed,('per_route','summary','low_steps_minus_eight_steps','development_quality_gate','timing_seconds')):
            audit.compare_tree(value,expected[key],Checks())
        gate=computed[3];self.assertFalse(gate[audit.CORRECT+'__steps1']['all_three_baselines_passed_on_dev'])
        self.assertTrue(gate[audit.CORRECT+'__steps2']['all_three_baselines_passed_on_dev'])
        ci=computed[2][audit.CORRECT+'__steps2']['lpips']
        self.assertEqual((ci['bootstrap_replicates'],ci['bootstrap_seed'],ci['routes']),(10000,17,4))
        self.assertAlmostEqual(ci['route_equal_mean'],-.03)
        # Nonconstant route differences ensure the CI uses full routes, not 32 independent windows.
        for r in rows:
            if r['mode']==audit.CORRECT+'__steps2':r['lpips']+=int(r['route'][-1])*.02
        means,_,paired,_,_=audit.recompute_summary(rows,rows,ids,data,Checks())
        delta=np.array([means[audit.CORRECT+'__steps2'][f'route{i}']['lpips']-means[audit.CORRECT][f'route{i}']['lpips'] for i in range(4)])
        rng=np.random.default_rng(17);draws=rng.integers(4,size=(10000,4));oracle=np.quantile(delta[draws].mean(1),[.025,.975])
        np.testing.assert_array_equal(paired[audit.CORRECT+'__steps2']['lpips']['route_bootstrap_95pct'],oracle)
        with self.assertRaises(AssertionError):audit.compare_tree({'x':1.},{'x':float('nan')},Checks())
        self.assertFalse(torch.cuda.is_initialized())


if __name__=='__main__':unittest.main(verbosity=2)
