"""Synthetic evidence only; no real test metrics, raw arrays or GPU are read."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import report_miniworld_optimize as report


class MemoryReport(report.Report):
    def __init__(self,run):
        super().__init__(run);self.files={};self.access=[]
    def put(self,name,value):
        self.files[name]=json.dumps(value,sort_keys=True).encode() if not isinstance(value,bytes) else value
    def artifact_digest(self,name):
        self.access.append(('hash',name));raw=self.files.get(name)
        if raw is None:return None
        value=hashlib.sha256(raw).hexdigest();self.inputs[name]={'sha256':value,'bytes':len(raw)};return value
    def read(self,name):
        self.access.append(('read',name));raw=self.files.get(name)
        if raw is None:return None
        self.artifact_digest(name);return json.loads(raw)


def fixture(root):
    run=root/'runs/miniworld-optimize-20261207';r=MemoryReport(run);d=report.FINAL_DIRECTORY
    def project(name):return 'runs/miniworld-optimize-20261207/'+name
    for name in ('sealed-test-metadata-readiness.json','test-metadata-access-disclosure.json','optimization-contract.json',
            'cache/index.json','sealed-test-final/cache/index.json','data-reservation.json','pose-precision-cpu-diagnostic.json'):
        r.put(name,{'fixture':name})
    source_names=('evaluate_miniworld_sealed_test.py','evaluate_miniworld_perceptual4_compiled.py',
        'run_miniworld_deterministic_compile.py','audit_miniworld_sealed_test.py','audit_miniworld_fast_residual.py',
        'audit_miniworld_deterministic_residual_evaluation.py','audit_miniworld_lora_common.py',
        'measure_miniworld_perceptual.py','evaluate_miniworld_expanded.py',
        'prepare_miniworld_sealed_test_cache.py','prepare_miniworld_optimize_cache.py','inspect_miniworld_sealed_test_metadata.py')
    for name in source_names:r.put('../../scripts/'+name,('# fixture '+name).encode())
    checkpoint='pilot/training/checkpoint-2304.pt';r.put(checkpoint,b'checkpoint fixture')
    candidate={'path':'/work/'+project(checkpoint),'sha256':r.artifact_digest(checkpoint),'step':2304}
    pilot={'plan':{'candidate':{'perceptual4':candidate}}}
    samples=[{'sample_id':f'r{route}-w{window}','route':f'route{route}','recording_day':f'day{route}',
        'partition':'test','split':'val'} for route in range(8) for window in range(8)]
    ids=[s['sample_id'] for s in samples];previews=[ids[i] for i in range(0,64,8)]
    r.put('data/manifest.json',{'samples':[{**s,'eval_partition':'test'} for s in samples]})
    dev='deterministic-dev32'
    r.put(dev+'/results.json',{'fixture':'audited developer results'})
    r.put(dev+'/audit.json',{'status':'passed','fixture':'audited developer evidence'})
    wrapper='scripts/run_miniworld_deterministic_compile.py'
    configuration={'wrapper':wrapper,'wrapper_sha256':r.artifact_digest('../../'+wrapper),
        'inductor_deterministic':True,'environment':{'PYTHONHASHSEED':'17','TORCHINDUCTOR_DETERMINISTIC':'1',
            'TORCHINDUCTOR_CACHE_DIR':'/work/runs/miniworld-optimize-20261207/deterministic-compiler-cache/inductor',
            'TRITON_CACHE_DIR':'/work/runs/miniworld-optimize-20261207/deterministic-compiler-cache/triton'}}
    launches={}
    for label,directory,entry in [('final',d,'evaluate_miniworld_sealed_test.py'),
            ('development',dev,'evaluate_miniworld_perceptual4_compiled.py')]:
        path=directory+'.launch.json';r.put(path,{'schema':'miniworld-deterministic-compiler-launch-v1',
            'status':'complete','entry':'scripts/'+entry,'entry_sha256':r.artifact_digest('../../scripts/'+entry),
            'wrapper_sha256':configuration['wrapper_sha256'],'environment':configuration['environment'],
            'inductor_deterministic':True,'inductor_deterministic_after_entry':True,
            'cuda_initialized_before_entry':False,'output':project(directory)})
        launches[label]={'file':project(path),'sha256':r.artifact_digest(path)}
    source={'scripts/evaluate_miniworld_sealed_test.py':r.artifact_digest('../../scripts/evaluate_miniworld_sealed_test.py')}
    recipe={'schema':'miniworld-sealed-final-recipe-v1','status':'frozen','candidate':{**candidate,'path':project(checkpoint)},
        'source_sha256':source,'compiler_runtime':configuration,'development_evidence':{'directory':project(dev),
            'results_sha256':r.artifact_digest(dev+'/results.json'),'audit_sha256':r.artifact_digest(dev+'/audit.json')}}
    r.put('recipe.json',recipe)
    release_sources={key:r.artifact_digest(name) for key,name in [
        ('readiness','sealed-test-metadata-readiness.json'),('metadata_disclosure','test-metadata-access-disclosure.json'),
        ('optimization_contract','optimization-contract.json'),('manifest','data/manifest.json'),
        ('original_cache_index','cache/index.json'),('reservation','data-reservation.json'),
        ('cache_wrapper','../../scripts/prepare_miniworld_sealed_test_cache.py'),
        ('cache_prepare','../../scripts/prepare_miniworld_optimize_cache.py'),
        ('metadata_inspector','../../scripts/inspect_miniworld_sealed_test_metadata.py')]}
    release={'schema':'miniworld-sealed-test-cache-release-v1','status':'authorized','sample_ids':ids,
        'source_sha256':release_sources,'frozen_recipe':{'file':project('recipe.json'),'sha256':r.artifact_digest('recipe.json')}}
    r.put('release.json',release)
    release_binding={'file':project('release.json'),'sha256':r.artifact_digest('release.json'),
        'recipe_file':project('recipe.json'),'recipe_sha256':r.artifact_digest('recipe.json'),'sample_ids':ids}
    plan={'schema':'miniworld-sealed-test-evaluation-v1','test_used_for_selection':False,
        'candidate':candidate,'release':release_binding,'recipe':recipe,'code_sha256':source,
        'samples':samples,'preview_ids':previews}
    raw_map={};input_map={}
    def raw(category,name):
        path=category+'/'+name+'.npz';r.put(d+'/'+path,('raw fixture '+path).encode())
        raw_map[path]=r.artifact_digest(d+'/'+path)
        return {'raw_file':path,'raw_sha256':raw_map[path]}
    rows=[{'sample_id':sid,'mode':mode,**raw('raw',sid+'__'+mode)} for sid in ids
        for mode in (*report.FINAL_BASELINES,report.FINAL_CANDIDATE)]
    for sid in ids:raw('raw',sid+'__truth')
    parity=[raw('parity','p'+str(i)) for i in range(16)]
    warm=[raw('warmup','w'+str(i)) for i in range(2)]
    inputs=[]
    for sid in ids:
        path='inputs/'+sid+'.npz';r.put(d+'/'+path,('input fixture '+sid).encode())
        input_map[path]=r.artifact_digest(d+'/'+path);inputs.append({'file':path,'sha256':input_map[path]})
    values={'candidate_minus_baselines':{baseline:{'lpips':{'route_bootstrap_95pct':[-.02,-.01]},
        'ssim':{'route_bootstrap_95pct':[.01,.02]}} for baseline in report.FINAL_BASELINES},
        'quality_gate':{'baseline_passed':{b:True for b in report.FINAL_BASELINES},'all_three_baselines_passed':True},
        'speed_gate':{'threshold_s':.8,'fresh_windows':64,'windows_below_threshold':64,'all64_below_threshold':True},
        'timing_seconds':{'generation_seconds':{'p50':.7,'p95':.72,'max':.75}},'provisional_all_gates_passed':True}
    result={'status':'complete','plan':plan,'test_evaluated':True,'rows':rows,'parities':parity,
        'runtime':{'warmups':warm},'input_files':inputs,**copy.deepcopy(values)}
    for name,value in [('results.json',result),('plan.json',plan),('rows.jsonl',b'fixture rows'),
            ('progress.json',{'fixture':True}),('parity.json',parity),('runtime.json',result['runtime']),('input-files.json',inputs)]:
        r.put(d+'/'+name,value)
    sources={name:r.artifact_digest(d+'/'+name) for name in ('plan.json','results.json','rows.jsonl',
        'progress.json','parity.json','runtime.json','input-files.json')}
    sources.update({k:r.artifact_digest(v) for k,v in [('audit_code','../../scripts/audit_miniworld_sealed_test.py'),
        ('original_cache_index','cache/index.json'),('test_cache_index','sealed-test-final/cache/index.json'),
        ('manifest','data/manifest.json'),('prior_dev_pose_precision_diagnostic','pose-precision-cpu-diagnostic.json')]})
    for name in ('audit_miniworld_fast_residual.py','audit_miniworld_deterministic_residual_evaluation.py',
        'audit_miniworld_lora_common.py','measure_miniworld_perceptual.py','evaluate_miniworld_expanded.py'):
        sources[name]=r.artifact_digest('../../scripts/'+name)
    sources.update({label+'_compiler_launch':binding['sha256'] for label,binding in launches.items()})
    audit={'schema':'miniworld-sealed-test-audit-v1','status':'passed','windows':64,'routes':8,'recording_days':8,
        'metric_rows_recomputed':256,'future_frames_recomputed':2048,'dev_parities_bitexact':16,'warmup_outputs_verified':2,
        'independent_audit_passed':True,'test_evaluated':True,'test_used_for_selection':False,'whole_pipeline_speed_verified':False,
        'candidate_binding':candidate,'release_binding':release_binding,'deterministic_compiler_launch_binding':{
            'required':True,'configuration':configuration,'launches':launches},'source_sha256':sources,
        'raw_artifact_sha256':raw_map,'input_artifact_sha256':input_map,'recomputed':values,
        'quality_gate_passed':True,'sampler_decode_speed_passed':True,'overall_passed':True}
    r.put(d+'/audit.json',audit)
    contacts={}
    for sid in previews:
        name=sid+'-contact.png';r.put(d+'/'+name,('contact fixture '+sid).encode());contacts[name]=r.artifact_digest(d+'/'+name)
    final={'schema':report.FINAL_SCHEMA,'status':'complete','partition':'test','independent_test':True,
        'evaluation_directory':d,'evaluation_results_sha256':r.artifact_digest(d+'/results.json'),
        'evaluation_audit_sha256':r.artifact_digest(d+'/audit.json'),'candidate':candidate,
        'release':{'file':project('release.json'),'sha256':r.artifact_digest('release.json')},
        'recipe':{'file':project('recipe.json'),'sha256':r.artifact_digest('recipe.json')},
        'quality_gate':{'passed':True},'speed_gate':{'passed':True},'overall_passed':True,
        'whole_pipeline_speed_verified':False,'test_used_for_selection':False,'contact_sheet_sha256':contacts}
    r.access.clear();return r,final,pilot


class FinalEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.patch=patch.object(report,'ROOT',self.root);self.patch.start();self.addCleanup(self.patch.stop)
        self.r,self.final,self.pilot=fixture(self.root)

    def test_absent_or_incomplete_final_never_reads_test_metrics_or_payloads(self):
        for value in (None,{}, {'status':'running'}, {**self.final,'status':'pending'}):
            self.r.access.clear();answer=self.r.final_result(value,True,self.pilot)
            self.assertFalse(answer['verified']);self.assertEqual(self.r.access,[])

    def test_old_boolean_only_claim_cannot_enable_final_success(self):
        old={k:self.final[k] for k in ('status','partition','independent_test','quality_gate','speed_gate','overall_passed')}
        self.assertTrue(report.strict_final_pass(old))
        self.assertFalse(self.r.final_result(old,True,self.pilot)['verified'])
        self.assertEqual(self.r.access,[])

    def test_full_synthetic_chain_verifies_338_raw_64_inputs_and_eight_contacts(self):
        answer=self.r.final_result(self.final,True,self.pilot)
        self.assertTrue(answer['verified'],answer['reason']);self.assertTrue(answer['quality_passed']);self.assertTrue(answer['speed_passed'])
        self.assertEqual(len(answer['previews']),8)
        touched={p for kind,p in self.r.access if kind=='hash'}
        self.assertEqual(sum(p.startswith(report.FINAL_DIRECTORY+'/raw/') for p in touched),320)
        self.assertEqual(sum(p.startswith(report.FINAL_DIRECTORY+'/inputs/') for p in touched),64)

    def test_missing_source_raw_input_parity_or_contact_rejected(self):
        names=['../../scripts/evaluate_miniworld_sealed_test.py',
            report.FINAL_DIRECTORY+'/raw/r0-w0__'+report.FINAL_CANDIDATE+'.npz',
            report.FINAL_DIRECTORY+'/inputs/r0-w0.npz',report.FINAL_DIRECTORY+'/parity/p0.npz',
            report.FINAL_DIRECTORY+'/r0-w0-contact.png']
        for name in names:
            with self.subTest(name=name):
                original=self.r.files.pop(name)
                answer=self.r.final_result(self.final,True,self.pilot)
                self.assertFalse(answer['verified']);self.r.files[name]=original

    def test_bad_top_hash_blocks_result_metric_read(self):
        self.final['evaluation_audit_sha256']='0'*64
        self.assertFalse(self.r.final_result(self.final,True,self.pilot)['verified'])
        self.assertFalse(any(k=='read' and p.startswith(report.FINAL_DIRECTORY) for k,p in self.r.access))

    def test_unbound_candidate_or_parent_chain_rejected(self):
        self.assertFalse(self.r.final_result(self.final,False,self.pilot)['verified'])
        self.final['candidate']={**self.final['candidate'],'sha256':'0'*64}
        self.assertFalse(self.r.final_result(self.final,True,self.pilot)['verified'])

    def test_gate_is_computed_from_confidence_interval_not_passed_flag(self):
        checked=self.r.read(report.FINAL_DIRECTORY+'/audit.json')
        checked['recomputed']['candidate_minus_baselines']['repeat_current']['lpips']['route_bootstrap_95pct']=[-.02,.001]
        with self.assertRaisesRegex(ValueError,'contradict'):report.final_gate_values(checked)
        checked=self.r.read(report.FINAL_DIRECTORY+'/audit.json')
        checked['recomputed']['timing_seconds']['generation_seconds']['max']=.801
        with self.assertRaisesRegex(ValueError,'contradict'):report.final_gate_values(checked)

    def test_record_cannot_claim_success_when_its_gate_fields_disagree(self):
        self.final['quality_gate']={'passed':False}
        self.assertFalse(self.r.final_result(self.final,True,self.pilot)['verified'])


if __name__=='__main__':unittest.main(verbosity=2)
