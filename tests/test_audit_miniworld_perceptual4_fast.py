from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import audit_miniworld_perceptual4_fast as a
import evaluate_miniworld_perceptual4_fast as e
from audit_miniworld_lora_common import Checks
from audit_miniworld_deterministic_residual_evaluation import compare_tree
from test_evaluate_miniworld_perceptual4_fast import Contracts

class AuditContracts(unittest.TestCase):
 def test_independent_route_bootstrap_matches_runner(self):
  Contracts.setUpClass();rows=Contracts.history+Contracts.fast
  result=a.recompute_summary(rows,Contracts.samples,Checks());expected=e.summarize(rows,Contracts.samples)
  for k,v in result.items():compare_tree(v,expected[k],Checks())
 def test_missing_or_duplicate_output_rejected(self):
  Contracts.setUpClass()
  for rows in (Contracts.history+Contracts.fast[:-1],Contracts.history+Contracts.fast[:-1]+[Contracts.fast[0]]):
   with self.assertRaises(AssertionError):a.recompute_summary(rows,Contracts.samples,Checks())
 def test_runtime_requires_real_compile_and_restore(self):
  runtime={'fusion':{'count':29,'pairs':[{'norm':f'n{i}','silu':f's{i}'} for i in range(29)],'fullgraph':True,'dynamic':False,'options':{'triton.cudagraphs':False}},'graphs_before_warmup':0,'graphs_after_warmup':3,'graphs_after_steady':3,'compiler_counters_after_warmup':{'stats':{'unique_graphs':3}},'compiler_counters_after_steady':{'stats':{'unique_graphs':3}},'compiler_phase_times_after_warmup':'compiler evidence','fresh_decoder_load_seconds':1.,'setup_seconds':.01,'rope':None}
  restore={k:True for k in ('original_DiT_parameters_unchanged','original_DiT_modules_restored','BF16_decoder_parameters_unchanged','BF16_decoder_modules_restored','BF16_decoder_cache_cleared')}
  self.assertEqual(a.validate_runtime(runtime,restore,False,Checks()),3)
  runtime['graphs_after_steady']=4
  with self.assertRaises(AssertionError):a.validate_runtime(runtime,restore,False,Checks())
  runtime['graphs_after_steady']=3;restore['BF16_decoder_cache_cleared']=False
  with self.assertRaises(AssertionError):a.validate_runtime(runtime,restore,False,Checks())
 def test_rope_disabled_and_first_miss_contract(self):
  a.validate_rope_call({'rope_cache_v2':False,'rope_call_counters':{}},False,True,Checks())
  record={'rope_cache_v2':True,'rope_call_counters':{'cache_requests':56,'cache_hits':55,'cache_misses':1,'delegated_calls':56}}
  a.validate_rope_call(record,True,True,Checks())
  with self.assertRaises(AssertionError):a.validate_rope_call(record,True,False,Checks())

if __name__=='__main__':unittest.main()
