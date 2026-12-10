"""Synthetic gate boundaries only; never reads a sealed sample."""
from pathlib import Path
import sys
import copy
import unittest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from miniworld_sealed_test_contract import MODES,CANDIDATE,validate_cohort,summarize


def fixture():
    samples=[{'sample_id':f'{r}-{i}','route':f'route{r}','recording_day':f'day{r}',
              'partition':'test','split':'val'} for r in range(8) for i in range(8)]
    rows=[]
    for s in samples:
        for mode in MODES:
            candidate=mode==CANDIDATE
            row={**s,'mode':mode,'evaluated_frame_indices':list(range(1,9)),
                'lpips':.08 if candidate else .1,'ssim':.85 if candidate else .8,'psnr_db':27.,
                'generation_seconds':.7,'model_seconds':.14,'decode_seconds':.55,
                'first_four_future_ready_seconds':.45,'second_four_future_interval_seconds':.24,
                'full_eight_future_ready_seconds':.69}
            if candidate:row.update(time=.5,model_forward_calls=2,gaussian_noise_used=False,
                teacher_prefix=False,vae_dtype='bfloat16',generation_timing_is_current_run=True,
                nonfinite_raw_elements_per_chunk=[0,0])
            elif mode!='repeat_current':row.update(noise_seed=17,noise_sha256='a'*64)
            rows.append(row)
    return rows,samples


class GateTests(unittest.TestCase):
    def test_complete_pass_is_provisional_without_independent_audit(self):
        rows,samples=fixture();r=summarize(rows,samples)
        self.assertTrue(r['provisional_all_gates_passed']);self.assertFalse(r['overall_passed'])
        self.assertFalse(r['independent_audit_passed']);self.assertFalse(r['whole_pipeline_speed_verified'])
        self.assertEqual(r['speed_gate']['windows_below_threshold'],64)
        for mode in MODES:
            for route in range(8):self.assertEqual(r['per_route'][mode][f'route{route}'],r['per_recording_day'][mode][f'day{route}'])

    def test_one_slow_window_or_tie_cannot_pass(self):
        rows,samples=fixture();next(r for r in rows if r['mode']==CANDIDATE)['generation_seconds']=.8
        self.assertFalse(summarize(rows,samples)['provisional_all_gates_passed'])
        rows,samples=fixture()
        for r in rows:
            if r['mode']==CANDIDATE:r['lpips']=.1
        result=summarize(rows,samples)
        self.assertFalse(any(result['quality_gate']['baseline_passed'].values()))
        self.assertFalse(result['provisional_all_gates_passed'])

    def test_wrong_group_matrix_noise_and_label_frame_rejected(self):
        for failure in ('partition','route','day','duplicate','noise','candidate_noise','frame'):
            rows,samples=fixture()
            if failure=='partition':samples[0]['partition']='dev'
            elif failure=='route':samples[0]['route']='new'
            elif failure=='day':samples[0]['recording_day']='day1'
            elif failure=='duplicate':rows[-1]=copy.deepcopy(rows[0])
            elif failure=='noise':rows[1]['noise_sha256']='b'*64
            elif failure=='candidate_noise':rows[3]['noise_seed']=17
            elif failure=='frame':rows[0]['evaluated_frame_indices']=list(range(8))
            with self.subTest(failure=failure),self.assertRaises(ValueError):summarize(rows,samples)


if __name__=='__main__':unittest.main(verbosity=2)
