import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import evaluate_miniworld_perceptual4_compiled as m

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/miniworld-optimize-20261207'

class Contracts(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  r=json.loads((RUN/'residual-perceptual-pilot-evaluation-2304/results.json').read_text())
  cls.samples=r['plan']['samples'];cls.history=[copy.deepcopy(x) for x in r['rows'] if x['mode'] in m.HISTORY]
  for row in cls.history:row['generation_timing_is_current_run']=False
  cls.compiled=[]
  for i,old in enumerate(x for x in cls.history if x['mode']==m.FP32_MODE):
   row=copy.deepcopy(old);row.update(mode=m.FAST_MODE,vae_dtype='bfloat16',generation_timing_is_current_run=True,
    vs_original_fp32={'latent_exact':False,'latent_max_abs':.07,'latent_mean_abs':.001},
    observed_seed_exact=True,nonfinite_raw_elements_per_chunk=[0,0],model_forward_compiled=True,
    graphs_before=16,graphs_after=16,compiled_call_start=4+2*i,compiled_call_end=6+2*i,
    rope_cache_v2=False,clone_elision=False);cls.compiled.append(row)
 def test_complete_matrix_accepts_finite_compiled_differences_and_preserves_quality_gate(self):
  r=m.summarize(copy.deepcopy(self.history+self.compiled),self.samples)
  self.assertEqual(r['summary'][m.FAST_MODE],r['summary'][m.FP32_MODE])
  self.assertTrue(r['development_quality_gate']['all_three_baselines_passed_on_dev'])
  self.assertEqual(r['development_speed_diagnostic']['fresh_windows'],32)
  self.assertFalse(r['overall_passed']);self.assertFalse(r['test_evaluated'])
 def test_seed_boundary_and_finite_arrays(self):
  a=np.zeros((1,48,3,16,28),np.float32);b=a.copy();b[:,:,1:]=.07
  self.assertTrue(m.seed_exact(b,a));b[:,:,0]=.01;self.assertFalse(m.seed_exact(b,a))
  b[:,:,2]=np.nan
  with self.assertRaises(ValueError):m.seed_exact(b,a)
  with self.assertRaises(ValueError):m.seed_exact(a.astype(np.float16),a)
 def test_invalid_outputs_scope_and_recompile_rejected(self):
  for field,value in (('observed_seed_exact',False),('nonfinite_raw_elements_per_chunk',[0,1]),
    ('model_forward_compiled',False),('generation_seconds',float('nan')),('graphs_after',17),('rope_cache_v2',True),
    ('clone_elision',True),('compiled_call_end',999),('evaluated_frame_indices',list(range(8))),
    ('vs_original_fp32',{'latent_max_abs':np.nan,'latent_mean_abs':0})):
   rows=copy.deepcopy(self.history+self.compiled);rows[-1][field]=value
   with self.subTest(field=field),self.assertRaises(ValueError):m.summarize(rows,self.samples)
  with self.assertRaises(ValueError):m.summarize(self.history+self.compiled[:-1],self.samples)
  rows=copy.deepcopy(self.history+self.compiled);rows[0]['generation_timing_is_current_run']=True
  with self.assertRaises(ValueError):m.summarize(rows,self.samples)
 def test_two_shape_compile_and_steady_guards_without_total_graph_assumption(self):
  calls=[];g=7
  for i,n in enumerate((3,2,0,0)):
   calls.append({'index':i,'frames':2+i%2,'first_shape_call':i<2,'status':'complete',
    'unique_graphs_before':g,'unique_graphs_after':g+n,'new_graphs':n,'host_dispatch_seconds':.01});g+=n
  m.warm_forward_guard(calls);m.check_forward_calls(calls[2:],steady=True)
  self.assertEqual(m.warm_combined_guard(7,20,calls),{'model_graphs':5,'decoder_graphs':8})
  with self.assertRaises(ValueError):m.warm_combined_guard(7,12,calls)
  for i,field,value in ((0,'new_graphs',0),(2,'new_graphs',1),(2,'first_shape_call',True),(1,'frames',2)):
   changed=copy.deepcopy(calls);changed[i][field]=value
   with self.assertRaises(ValueError):m.warm_forward_guard(changed)
  for counts in ((0,0,0),(0,16,17)):
   with self.assertRaises(ValueError):m.graph_guard(*counts)
  m.graph_guard(0,18,18)
 def test_four_exact_original_parities_gate(self):
  seen=[]
  def check(sid):seen.append(sid);return {'rgb_exact':sid!='b','latent_exact':True}
  with self.assertRaises(ValueError):m.run_parities(['a','b','c','d'],check)
  self.assertEqual(seen,['a','b'])
 def test_missing_evidence_is_pending_only_in_metadata_mode(self):
  with tempfile.TemporaryDirectory() as d:
   out=m.read_compile_evidence(Path(d),{'ready_for_gpu':True},{},allow_pending=True)
   self.assertFalse(out['ready_for_gpu']);self.assertEqual(out['status'],'pending_compile_evidence')
   with self.assertRaises(FileNotFoundError):m.read_compile_evidence(Path(d),{'ready_for_gpu':True},{})
 def test_real_benchmark_audit_metadata_and_rejections(self):
  p=RUN/'compiled-residual-forward-benchmark';plan=json.loads((p/'plan.json').read_text())
  result=json.loads((p/'results.json').read_text());audit=json.loads((p/'audit.json').read_text())
  ref={'candidate':plan['candidate'],'training_audit':plan['training_audit'],'identity':plan['reference'],
   'plan':{'preview_ids':plan['preview_ids']}}
  inv={k:plan[k] for k in ('manifest_sha256','cache_index_sha256')}
  m.verify_compile_records(plan,result,audit,ref,inv)
  for key,val in (('status','pending'),('saved_latent_outputs_verified',31),('whole_pipeline_speed_verified',True)):
   bad=copy.deepcopy(audit);bad[key]=val
   with self.assertRaises(ValueError):m.verify_compile_records(plan,result,bad,ref,inv)
  bad=copy.deepcopy(ref);bad['candidate']['sha256']='changed'
  with self.assertRaises(ValueError):m.verify_compile_records(plan,result,audit,bad,inv)

if __name__=='__main__':unittest.main()
