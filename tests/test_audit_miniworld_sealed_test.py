"""Independent test64 bootstrap and complete compiler-accounting negatives."""
from pathlib import Path
import sys
import copy
import json
import tempfile
import shlex
import unittest
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'tests')]
import audit_miniworld_sealed_test as a
from miniworld_sealed_test_contract import summarize,CANDIDATE
from audit_miniworld_lora_common import Checks
from audit_miniworld_deterministic_residual_evaluation import compare_tree
from test_miniworld_sealed_test_contract import fixture


def runtime_fixture():
    calls=[]
    for i in range(140):
        before=i if i<2 else 16;delta=1 if i<2 else 0
        calls.append({'index':i,'frames':2+i%2,'first_shape_call':i<2,'status':'complete',
            'unique_graphs_before':before,'unique_graphs_after':before+delta,'new_graphs':delta,'host_dispatch_seconds':.01})
    def timing(i):return {'compiled_call_start':2*i,'compiled_call_end':2*i+2,'model_seconds':.14,
        'model_forward_compiled':True,'rope_cache_v2':False,'clone_elision':False}
    runtime={'compiled':{'restored':True,'model_tensors_unchanged':True,'backend':'inductor',
        'compile_configuration':{'fullgraph':True,'dynamic':False,'suppress_errors':False,'recompile_limit':64,'accumulated_recompile_limit':256},
        'precision_context':{'inference_mode':True,'grad_enabled':False,'autocast_enabled':True,'autocast_dtype':'torch.bfloat16'},'calls':calls},
        'fusion':{'count':29,'pairs':[{'norm':f'n{i}','silu':f's{i}'} for i in range(29)],
            'fullgraph':True,'dynamic':False,'options':{'triton.cudagraphs':False}},'original_DiT_parameters_unchanged':True,
        'decoder_parameters_unchanged':True,'decoder_cache_cleared':True,
        'graphs_before_warmup':0,'graphs_after_warmup':16,'graphs_after_steady':16,
        'warmup_graph_partition':{'model_graphs':2,'decoder_graphs':14},
        'warmups':[{'graphs_before':0 if i==0 else 16,'graphs_after':16,'timing':timing(i)} for i in range(2)]}
    parities=[{'mode':CANDIDATE,'timing':timing(i+2)} for i in range(4)]
    rows=[{'mode':CANDIDATE,**timing(i+6)} for i in range(64)]
    return runtime,parities,rows


class AuditTests(unittest.TestCase):
    def test_independent_summary_and_gate_boundary(self):
        rows,samples=fixture();expected=summarize(rows,samples);actual=a.recompute_summary(rows,samples,Checks())
        for key,value in actual.items():compare_tree(value,expected[key],Checks())
        rows[-1]['generation_seconds']=.8
        self.assertFalse(a.recompute_summary(rows,samples,Checks())['provisional_all_gates_passed'])
        rows[-1]['generation_seconds']=float('nan')
        with self.assertRaises(AssertionError):a.recompute_summary(rows,samples,Checks())
        rows,samples=fixture();rows[-1]['generation_timing_is_current_run']=False
        with self.assertRaisesRegex(AssertionError,'freshly'):a.recompute_summary(rows,samples,Checks())

    def test_missing_matrix_or_wrong_time_groups_fail(self):
        rows,samples=fixture()
        with self.assertRaises(AssertionError):a.recompute_summary(rows[:-1],samples,Checks())
        samples[0]['recording_day']='day1'
        with self.assertRaises(AssertionError):a.recompute_summary(rows,samples,Checks())

    def test_140_calls_warmup_parity_and_steady_accounting(self):
        runtime,parities,rows=runtime_fixture()
        self.assertEqual(a.check_runtime(runtime,parities,rows,Checks())['steady_new_graphs'],0)
        for error in ('missing','warm','recompile','index','host','restore','duplicate_fusion','fusion_options'):
            r,p,x=copy.deepcopy((runtime,parities,rows))
            if error=='missing':r['compiled']['calls'].pop()
            elif error=='warm':r['warmups'][1]['graphs_after']=17
            elif error=='recompile':r['compiled']['calls'][8]['new_graphs']=1
            elif error=='index':p[0]['timing']['compiled_call_start']=0
            elif error=='host':r['compiled']['calls'][12]['host_dispatch_seconds']=1
            elif error=='duplicate_fusion':r['fusion']['pairs'][1]=r['fusion']['pairs'][0]
            elif error=='fusion_options':r['fusion']['options']['triton.cudagraphs']=True
            else:r['compiled']['restored']=False
            with self.subTest(error=error),self.assertRaises(AssertionError):a.check_runtime(r,p,x,Checks())

    def test_failed_attempt_rejected_before_release_or_payload_reads(self):
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)
            (out/'failure.json').write_text(json.dumps({'stage':'candidate_devparity'}))
            with (patch.object(a,'validate_release',side_effect=AssertionError('must not read release')),
                    patch.object(a,'load_sample',side_effect=AssertionError('must not read payload'))):
                with self.assertRaisesRegex(AssertionError,'Failed evaluation'):
                    a.audit(out)

    def test_completed_metadata_requires_exact_complete_state(self):
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)
            for name in a.REQUIRED:(out/name).write_text('{}')
            (out/'rows.jsonl').write_text('')
            (out/'results.json').write_text(json.dumps({'status':'complete','plan':{},'rows':[]}))
            (out/'progress.json').write_text(json.dumps({'stage':'complete_pending_audit','rows':256,'total':256}))
            self.assertEqual(a.completed_records(out,Checks()),({},{'status':'complete','plan':{},'rows':[]},[]))
            (out/'failure.json').write_text('{}')
            with self.assertRaisesRegex(AssertionError,'Failed evaluation'):a.completed_records(out,Checks())

    def test_condition_fundamental_tolerance_is_not_high_frequency_exactness(self):
        expected=np.zeros((1,3,1105,16,28),dtype=np.float32);actual=expected.copy()
        actual[:,:,1]=.9  # High frequency remains explicitly a source/runtime check.
        error,fundamental=a.compare_cpu_condition(actual,expected,Checks())
        self.assertAlmostEqual(error,.9,places=6);self.assertEqual(fundamental,0.)
        actual[:,:,15]=.0041
        with self.assertRaisesRegex(AssertionError,'fundamental'):a.compare_cpu_condition(actual,expected,Checks())
        actual=expected.copy();actual[:,:,720]=.001
        with self.assertRaisesRegex(AssertionError,'UVE'):a.compare_cpu_condition(actual,expected,Checks())
        with self.assertRaisesRegex(AssertionError,'dtype'):a.compare_cpu_condition(expected.astype(np.float64),expected,Checks())


class CompilerLaunchTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name).resolve()
        root_patch=patch.object(a,'ROOT',self.root);root_patch.start();self.addCleanup(root_patch.stop)
        self.base=self.root/'runs/miniworld-optimize-20261207'
        self.final=self.base/'sealed-test-final/evaluation';self.dev=self.base/'compiled-dev'
        self.sources={}
        for name in (a.COMPILER_WRAPPER,'scripts/evaluate_miniworld_sealed_test.py',
                'scripts/evaluate_miniworld_perceptual4_compiled.py'):
            path=self.root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('synthetic '+name)
            self.sources[name]=a.digest(path)
        compiler={}
        for name in ('config.py','triton_heuristics.py'):
            path=self.root/'installed'/name;path.parent.mkdir(exist_ok=True);path.write_text('synthetic compiler '+name)
            compiler[str(path)]=a.digest(path)
        self.compiler=compiler
        cp=patch.object(a,'installed_compiler_sources',return_value=compiler);cp.start();self.addCleanup(cp.stop)
        self.environment={'PYTHONHASHSEED':'17','TORCHINDUCTOR_DETERMINISTIC':'1',
            'TORCHINDUCTOR_CACHE_DIR':'/work/runs/miniworld-optimize-20261207/deterministic-compiler-cache/inductor',
            'TRITON_CACHE_DIR':'/work/runs/miniworld-optimize-20261207/deterministic-compiler-cache/triton'}
        self.recipe={'compiler_runtime':{'wrapper':a.COMPILER_WRAPPER,'wrapper_sha256':self.sources[a.COMPILER_WRAPPER],
            'environment':self.environment,'inductor_deterministic':True}}
        self.candidate={'path':'/work/runs/miniworld-optimize-20261207/candidate.pt','sha256':'1'*64,'step':2304}
        self.plans={};self.launches={}
        for key,out,entry in (('final',self.final,'evaluate_miniworld_sealed_test.py'),
                ('development',self.dev,'evaluate_miniworld_perceptual4_compiled.py')):
            relative=str(out.relative_to(self.root));args=['--data-run','/work/runs/miniworld-optimize-20261207','--out','/work/'+relative]
            self.plans[key]={'command':shlex.join(['/python','/work/scripts/'+entry,*args]),
                'code_sha256':self.sources,'candidate':copy.deepcopy(self.candidate)}
            self.launches[key]={'schema':'miniworld-deterministic-compiler-launch-v1','status':'complete',
                'entry':'scripts/'+entry,'entry_sha256':self.sources['scripts/'+entry],
                'wrapper_sha256':self.sources[a.COMPILER_WRAPPER],'output':relative,
                'environment':copy.deepcopy(self.environment),'inductor_deterministic':True,
                'inductor_deterministic_after_entry':True,'cuda_initialized_before_entry':False,
                'torch_version':str(a.torch.__version__),'compiler_source_sha256':compiler,
                'command':shlex.join(['/python','/work/'+a.COMPILER_WRAPPER,entry,*args])}
        self.save()

    def save(self):
        for key,out in (('final',self.final),('development',self.dev)):
            path=out.with_name(out.name+'.launch.json');path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps(self.launches[key]))

    def validate(self):
        return a.validate_compiler_launches(self.recipe,self.final,self.plans['final'],
            self.dev,self.plans['development'],Checks())

    def test_two_complete_launches_bound_and_host_container_paths_equivalent(self):
        result=self.validate()
        self.assertTrue(result['required']);self.assertEqual(set(result['launches']),{'final','development'})
        self.assertEqual(result['compiler_source_sha256'],self.compiler)
        self.recipe['compiler_runtime']['environment']={k:v.replace('/work/',
            '/home/canpan_spark_1/fsd-v15-dgx-spark/') for k,v in self.environment.items()}
        self.assertTrue(self.validate()['required'])

    def test_optional_legacy_without_runtime_and_required_missing_launch(self):
        self.assertFalse(a.validate_compiler_launches({},self.final,{},self.dev,{},Checks())['required'])
        self.final.with_name(self.final.name+'.launch.json').unlink()
        with self.assertRaises(FileNotFoundError):self.validate()

    def test_bad_final_or_dev_runtime_entry_environment_source_command_rejected(self):
        original=copy.deepcopy(self.launches)
        for label in ('final','development'):
            for fault in ('failed','entry','output','wrapper','after','cuda','environment','compiler','command','weights'):
                self.launches=copy.deepcopy(original);self.plans['development']['candidate']=copy.deepcopy(self.candidate)
                row=self.launches[label]
                if fault=='failed':row['status']='failed'
                elif fault=='entry':row['entry']='scripts/diagnose_miniworld_partition_parity.py'
                elif fault=='output':row['output']='runs/miniworld-optimize-20261207/other'
                elif fault=='wrapper':row['wrapper_sha256']='0'*64
                elif fault=='after':row['inductor_deterministic_after_entry']=False
                elif fault=='cuda':row['cuda_initialized_before_entry']=True
                elif fault=='environment':row['environment']['PYTHONHASHSEED']='18'
                elif fault=='compiler':row['compiler_source_sha256'][next(iter(row['compiler_source_sha256']))]='0'*64
                elif fault=='command':row['command']+=' --unrecorded-option'
                else:self.plans['development']['candidate']['sha256']='0'*64
                self.save()
                with self.subTest(label=label,fault=fault),self.assertRaises((AssertionError,ValueError)):
                    self.validate()


if __name__=='__main__':unittest.main(verbosity=2)
