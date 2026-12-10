import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import evaluate_miniworld_perceptual4_fast as m

ROOT=Path(__file__).resolve().parents[1]
class Contracts(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  r=json.loads((ROOT/'runs/miniworld-optimize-20261207/residual-perceptual-pilot-evaluation-2304/results.json').read_text())
  cls.samples=r['plan']['samples'];cls.history=[copy.deepcopy(x) for x in r['rows'] if x['mode'] in m.HISTORY]
  for row in cls.history:row['generation_timing_is_current_run']=False
  cls.fast=[]
  for old in [x for x in cls.history if x['mode']==m.FP32_MODE]:
   row=copy.deepcopy(old);row.update(mode=m.FAST_MODE,vae_dtype='bfloat16',generation_timing_is_current_run=True,
    vs_original_fp32={'latent_exact':True},nonfinite_raw_elements_per_chunk=[0,0]);cls.fast.append(row)
 def test_complete_matrix_quality_matches_original_when_scores_same(self):
  r=m.summarize(copy.deepcopy(self.history+self.fast),self.samples)
  self.assertEqual(r['summary'][m.FAST_MODE],r['summary'][m.FP32_MODE]);self.assertTrue(r['development_quality_gate']['all_three_baselines_passed_on_dev'])
  self.assertEqual(r['development_speed_diagnostic']['fresh_windows'],32);self.assertFalse(r['overall_passed'])
 def test_missing_output_rejected(self):
  with self.assertRaises(ValueError):m.summarize(self.history+self.fast[:-1],self.samples)
 def test_changed_latent_or_nonfinite_decode_rejected(self):
  for field,value in (('vs_original_fp32',{'latent_exact':False}),('nonfinite_raw_elements_per_chunk',[0,1])):
   rows=copy.deepcopy(self.history+self.fast);rows[-1][field]=value
   with self.assertRaises(ValueError):m.summarize(rows,self.samples)
 def test_observed_frame_and_historical_timing_rejected(self):
  rows=copy.deepcopy(self.history+self.fast);rows[-1]['evaluated_frame_indices']=list(range(8))
  with self.assertRaises(ValueError):m.summarize(rows,self.samples)
  rows=copy.deepcopy(self.history+self.fast);rows[0]['generation_timing_is_current_run']=True
  with self.assertRaises(ValueError):m.summarize(rows,self.samples)
 def test_compilation_and_optional_rope_guards(self):
  m.graph_guard(0,3,3)
  for values in ((0,0,0),(0,3,4),(2,1,1)):
   with self.assertRaises(ValueError):m.graph_guard(*values)
  self.assertIsNone(m.read_rope_evidence(None,False))
  with self.assertRaises(ValueError):m.read_rope_evidence(None,True)
  with self.assertRaises(ValueError):m.read_rope_evidence(Path('/tmp'),False)
 def test_four_exact_original_parities_gate(self):
  seen=[]
  def check(sid):
   seen.append(sid);return {'sample_id':sid,'rgb_exact':sid!='b','latent_exact':True}
  with self.assertRaises(ValueError):m.run_parities(['a','b','c','d'],check)
  self.assertEqual(seen,['a','b'])

if __name__=='__main__':unittest.main()
