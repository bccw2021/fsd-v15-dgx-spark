"""CPU saved-pixel test64 audit, with independent route bootstrap arithmetic.

No inference or tuning. All256 rows are rescored from lossless raw predictions;
source/release/cohort/cache/input/noise/parity/timing evidence is checked. GPU
latency remains synchronized runtime evidence, not a CPU replay measurement.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import shlex
import sys
import time
import numpy as np
import torch
from audit_miniworld_lora_common import ROOT,Checks,digest,resolve,code_hashes
from audit_miniworld_prior_bridge_evaluation import read_npz
from audit_miniworld_deterministic_residual_evaluation import compare_tree,input_hashes
from audit_miniworld_fast_residual import observed_hashes,validate_raw,validate_run_timing
from evaluate_miniworld_sealed_test import SOURCES,cohort_from_readiness
from miniworld_sealed_test_contract import BASELINES,CANDIDATE,MODES,METRICS
from miniworld_partitioned_residual_inference import build_condition,observed_input
from miniworld_motion_condition import condition_for_motion
from prepare_miniworld_sealed_test_cache import validate_release
from prepare_miniworld_optimize_cache import inventory,load_sample
from evaluate_miniworld_perceptual4_fast import read_fast_reference
from evaluate_miniworld_perceptual4_compiled import FAST_MODE as DEV_MODE
from evaluate_miniworld_lora_ablations import newdev_ids
from evaluate_miniworld_expanded import score_prediction,sample_seed,tensor_digest
from evaluate_miniworld_lora_speed import numerical_comparison
from measure_miniworld_perceptual import load_metric,save_json

sys.path.insert(0,str(ROOT/'source/MiniWorld'))

REQUIRED=('plan.json','results.json','rows.jsonl','progress.json','parity.json','runtime.json','input-files.json')
COMPILER_WRAPPER='scripts/run_miniworld_deterministic_compile.py'


def compiler_project_path(value):
    """Resolve only known host/container aliases for launch project references."""
    path=Path(value)
    if path.is_absolute():
        for prefix in (ROOT,Path('/work'),Path('/home/canpan_spark_1/fsd-v15-dgx-spark')):
            if path.is_relative_to(prefix):path=ROOT/path.relative_to(prefix);break
        else:raise ValueError('Compiler launch project reference escapes repository')
    else:path=ROOT/path
    path=path.resolve()
    if not path.is_relative_to(ROOT.resolve()):raise ValueError('Compiler launch reference resolves outside repository')
    return path


def installed_compiler_sources():
    """Read current installed compiler Python files only; never initialize CUDA."""
    import torch._inductor.config as config
    import torch._inductor.runtime.triton_heuristics as heuristics
    return {str(Path(m.__file__).resolve()):digest(Path(m.__file__)) for m in (config,heuristics)}


def compiler_environment(value,check):
    expected={'PYTHONHASHSEED','TORCHINDUCTOR_DETERMINISTIC','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR'}
    check(set(value)==expected and value['PYTHONHASHSEED']=='17'
        and value['TORCHINDUCTOR_DETERMINISTIC']=='1','Deterministic compiler environment differs')
    cache=ROOT/'runs/miniworld-optimize-20261207/deterministic-compiler-cache'
    normalized=dict(value)
    for key,child in (('TORCHINDUCTOR_CACHE_DIR','inductor'),('TRITON_CACHE_DIR','triton')):
        actual=compiler_project_path(value[key])
        check(actual==(cache/child).resolve(),'Compiler cache path differs from isolated frozen runtime')
        normalized[key]=str(actual)
    return normalized


def validate_compiler_launches(recipe,final_out,final_plan,dev_directory,dev_plan,check):
    """Bind optional frozen compiler runtime to both completed launch envelopes.

This verifies saved wrapper/runtime evidence and current installed sources, not
a replay of compiler execution or a claim that all CUDA operators deterministic.
"""
    configuration=recipe.get('compiler_runtime')
    if configuration is None:return {'required':False,'launches':{},'compiler_source_sha256':{}}
    check(set(configuration)=={'wrapper','wrapper_sha256','environment','inductor_deterministic'},
        'Unexpected frozen compiler-runtime fields')
    check(configuration['wrapper']==COMPILER_WRAPPER and configuration['inductor_deterministic'] is True,
        'Frozen deterministic wrapper/config differs')
    wrapper=ROOT/COMPILER_WRAPPER
    check(digest(wrapper)==configuration['wrapper_sha256'],'Frozen compiler wrapper source changed')
    environment=compiler_environment(configuration['environment'],check)
    compiler_sources=installed_compiler_sources();launches={}
    for label,directory,plan,entry_name in (
            ('final',final_out,final_plan,'evaluate_miniworld_sealed_test.py'),
            ('development',dev_directory,dev_plan,'evaluate_miniworld_perceptual4_compiled.py')):
        directory=compiler_project_path(directory);path=directory.with_name(directory.name+'.launch.json')
        record=json.loads(path.read_text());entry='scripts/'+entry_name
        check(record['schema']=='miniworld-deterministic-compiler-launch-v1'
            and record['status']=='complete' and not any(k in record for k in ('error_type','error')),
            'Only completed successful compiler launches may support final audit')
        check(record['entry']==entry and record['entry_sha256']==digest(ROOT/entry)==plan['code_sha256'][entry]
            and record['wrapper_sha256']==configuration['wrapper_sha256'],
            'Launch entry/source/wrapper differs from frozen executable plan')
        check(compiler_project_path(record['output'])==directory,'Launch output is not this evaluated directory')
        check(record['inductor_deterministic'] is True and record['inductor_deterministic_after_entry'] is True
            and record['cuda_initialized_before_entry'] is False,'Actual compiler config or process initialization differs')
        check(compiler_environment(record['environment'],check)==environment,'Launch environment differs from frozen recipe')
        check(record['torch_version']==str(torch.__version__),'Launch Torch version differs from audited runtime')
        sources={str(resolve(k).resolve()):v for k,v in record['compiler_source_sha256'].items()}
        check(len(sources)==len(record['compiler_source_sha256'])==2 and sources==compiler_sources,
            'Actual installed compiler config/heuristics sources differ')
        launch_cmd=shlex.split(record['command']);entry_cmd=shlex.split(plan['command'])
        check(len(launch_cmd)>=4 and len(entry_cmd)>=3 and launch_cmd[0]==entry_cmd[0]
            and compiler_project_path(launch_cmd[1])==wrapper.resolve() and launch_cmd[2]==entry_name
            and compiler_project_path(entry_cmd[1])==(ROOT/entry).resolve()
            and launch_cmd[3:]==entry_cmd[2:],'Launch command does not match actual evaluator arguments')
        arguments=entry_cmd[2:]
        check(arguments.count('--out')==1 and arguments.index('--out')+1<len(arguments),
            'Launch command requires one explicit output')
        check(compiler_project_path(arguments[arguments.index('--out')+1])==directory,
            'Command output differs from envelope/evaluation')
        launches[label]={'file':str(path),'sha256':digest(path),'entry':entry,
            'entry_sha256':record['entry_sha256'],'wrapper_sha256':record['wrapper_sha256'],
            'output':str(directory),'environment':record['environment'],
            'inductor_deterministic_before_and_after':True,'cuda_initialized_before_entry':False}
    for key in ('path','sha256','step'):
        left,right=final_plan['candidate'][key],dev_plan['candidate'][key]
        check((compiler_project_path(left)==compiler_project_path(right)) if key=='path' else left==right,
            'Wrapped final and full-development candidate weights differ')
    return {'required':True,'configuration':configuration,'launches':launches,
        'compiler_source_sha256':compiler_sources,
        'scope':'Bound successful wrapper runtime records and installed compiler source hashes; no GPU replay or all-CUDA determinism claim'}


def completed_records(out,check):
    """Reject failed/partial attempts before any cohort payload or metric read."""
    check(not (out/'failure.json').exists(),'Failed evaluation attempt cannot receive a passed audit')
    for name in REQUIRED:
        if not (out/name).is_file():raise FileNotFoundError(name)
    plan=json.loads((out/'plan.json').read_text());result=json.loads((out/'results.json').read_text())
    rows=[json.loads(s) for s in (out/'rows.jsonl').read_text().splitlines() if s.strip()]
    check(result['status']=='complete' and result['plan']==plan and result['rows']==rows,'Incomplete final output')
    check(json.loads((out/'progress.json').read_text())=={'stage':'complete_pending_audit','rows':256,'total':256},'Wrong completion status')
    return plan,result,rows


def compare_cpu_condition(actual,expected,check):
    """Check geometry fundamentals only; high-frequency CUDA values are not replayed."""
    check(actual.dtype==expected.dtype==np.float32 and actual.shape==expected.shape
        and actual.shape in ((1,3,720,16,28),(1,3,1105,16,28))
        and np.isfinite(actual).all() and np.isfinite(expected).all(),'Condition shape/dtype/finite differs')
    # Layout: four poses, each origin sin/cos then direction sin/cos,
    # three coordinates and fifteen contiguous frequencies per coordinate.
    aa=actual[:,:,:720].reshape(1,3,4,180,16,28)[:,:,:,::15]
    ee=expected[:,:,:720].reshape(1,3,4,180,16,28)[:,:,:,::15]
    fundamental=float(np.max(np.abs(aa-ee)))
    check(fundamental<=.004 and np.max(np.abs(actual[:,:,:720]))<=1.000001,
        'Pose fundamental differs from causal CPU geometry beyond stated TF32 tolerance')
    check(np.array_equal(actual[:,:,720:],expected[:,:,720:]),'Observed UVE/validity changed')
    return float(np.max(np.abs(actual-expected))),fundamental


def recompute_summary(rows,samples,check):
    ids={s['sample_id']:s for s in samples};routes=sorted({s['route'] for s in samples})
    lookup={(r['sample_id'],r['mode']):r for r in rows}
    check(len(ids)==64 and len(routes)==8 and len({s['recording_day'] for s in samples})==8,'Wrong test grouping')
    check(all(sum(s['route']==r for s in samples)==8 for r in routes),'Unequal test route counts')
    route_days={r:sorted({s['recording_day'] for s in samples if s['route']==r}) for r in routes}
    check(all(len(v)==1 for v in route_days.values()) and len({v[0] for v in route_days.values()})==8,'Route/day correspondence differs')
    check(len(rows)==len(lookup)==256 and set(lookup)=={(s,m) for s in ids for m in MODES},'Incomplete four-mode matrix')
    for row in rows:
        s=ids[row['sample_id']]
        check(row['partition']==s['partition']=='test' and row['split']==s['split']=='val'
            and all(row[k]==s[k] for k in ('route','recording_day')),'Wrong row identity')
        check(row['evaluated_frame_indices']==list(range(1,9)) and all(np.isfinite(row[k]) for k in METRICS),'Wrong score frames/values')
    grouped={m:{r:{k:float(np.mean([lookup[s,m][k] for s in ids if ids[s]['route']==r])) for k in METRICS}
        for r in routes} for m in MODES}
    draws=np.random.default_rng(17).integers(0,8,(10000,8))
    diffs={}
    for baseline in BASELINES:
        diffs[baseline]={}
        for metric in METRICS:
            d=np.asarray([grouped[CANDIDATE][r][metric]-grouped[baseline][r][metric] for r in routes])
            diffs[baseline][metric]={'route_equal_mean':float(d.mean()),
                'route_bootstrap_95pct':np.quantile(d[draws].mean(1),[.025,.975]).tolist(),
                'routes':8,'bootstrap_replicates':10000,'bootstrap_seed':17,
                'resampling_unit':'complete route mean','estimator':'equal weight per route',
                'positive_routes':int((d>0).sum()),'negative_routes':int((d<0).sum()),'zero_routes':int((d==0).sum()),
                'per_route':dict(zip(routes,d.tolist()))}
    gates={b:diffs[b]['lpips']['route_bootstrap_95pct'][1]<0 and diffs[b]['ssim']['route_bootstrap_95pct'][0]>0 for b in BASELINES}
    fresh=[lookup[s,CANDIDATE] for s in ids]
    check(all(r['generation_timing_is_current_run'] is True for r in fresh),
        'Final candidate latency must be freshly measured, not historical')
    timing_keys=('generation_seconds','model_seconds','decode_seconds','first_four_future_ready_seconds',
        'second_four_future_interval_seconds','full_eight_future_ready_seconds')
    check(all(np.isfinite(r[k]) and r[k]>0 for r in fresh for k in timing_keys),'Invalid candidate latency')
    times={k:{'p50':float(np.median(v:=[r[k] for r in fresh])),'p95':float(np.percentile(v,95)),'max':float(max(v))} for k in timing_keys}
    speed={'threshold_s':.8,'fresh_windows':64,'windows_below_threshold':sum(r['generation_seconds']<.8 for r in fresh),
        'all64_below_threshold':all(r['generation_seconds']<.8 for r in fresh),
        'scope':'Synchronized sampler plus checked streaming decode; observed encoders, prior and conditions excluded'}
    return {'summary':{m:{k:float(np.mean([grouped[m][r][k] for r in routes])) for k in METRICS} for m in MODES},
        'per_route':grouped,'per_recording_day':{m:{route_days[r][0]:grouped[m][r] for r in routes} for m in MODES},
        'route_day_groups_identical_not_independent_replications':True,'candidate_minus_baselines':diffs,
        'quality_gate':{'baseline_passed':gates,'all_three_baselines_passed':all(gates.values())},
        'timing_seconds':times,'speed_gate':speed,'provisional_all_gates_passed':all(gates.values()) and speed['all64_below_threshold']}


def check_runtime(runtime,parities,rows,check):
    compiled=runtime['compiled'];calls=compiled['calls'];warmups=runtime['warmups']
    check(compiled['restored'] is True and compiled['model_tensors_unchanged'] is True,'Compiled context not restored')
    check(compiled['backend']=='inductor' and compiled['compile_configuration']=={
        'fullgraph':True,'dynamic':False,'suppress_errors':False,'recompile_limit':64,'accumulated_recompile_limit':256},'Compiler recipe differs')
    check(all(runtime[k] is True for k in ('original_DiT_parameters_unchanged','decoder_parameters_unchanged','decoder_cache_cleared')),'Weights or cache changed')
    fusion=runtime['fusion']
    check(fusion['count']==len(fusion['pairs'])==29
        and len({p[k] for p in fusion['pairs'] for k in ('norm','silu')})==58
        and fusion['fullgraph'] is True and fusion['dynamic'] is False
        and fusion['options']=={'triton.cudagraphs':False},'Decoder fusion differs')
    context=compiled['precision_context']
    check(context['inference_mode'] is True and context['grad_enabled'] is False
        and context['autocast_enabled'] is True and context['autocast_dtype']=='torch.bfloat16','Compiler precision context differs')
    start,warm,end=(runtime[k] for k in ('graphs_before_warmup','graphs_after_warmup','graphs_after_steady'))
    check(start<warm==end and len(warmups)==2 and len(calls)==140,'Warm/steady count differs')
    check(warmups[0]['graphs_before']==start and warmups[0]['graphs_after']==warm
        and warmups[1]['graphs_before']==warmups[1]['graphs_after']==warm,'Second warmup recompiled')
    previous=start
    for i,c in enumerate(calls):
        check((c['index'],c['frames'],c['first_shape_call'],c['status'])==(i,2+i%2,i<2,'complete'),'Compiled prefix order differs')
        check(c['unique_graphs_before']==(previous if i<2 else warm)
            and c['unique_graphs_after']-c['unique_graphs_before']==c['new_graphs']
            and (c['new_graphs']>0 if i<2 else c['new_graphs']==0),'Unexpected graph construction')
        check(np.isfinite(c['host_dispatch_seconds']) and c['host_dispatch_seconds']>=0,'Invalid host dispatch timing')
        previous=c['unique_graphs_after']
    dg=sum(c['new_graphs'] for c in calls[:2]);vg=warm-start-dg
    check(dg>=2 and vg>0 and runtime['warmup_graph_partition']=={'model_graphs':dg,'decoder_graphs':vg},'First model/decoder graphs absent')
    records=[*warmups,*[r for r in parities if r['mode']==CANDIDATE],*[r for r in rows if r['mode']==CANDIDATE]]
    check(len(records)==70,'Missing candidate warmup/parity/test outputs')
    for i,r in enumerate(records):
        t=r.get('timing',r)
        check((t['compiled_call_start'],t['compiled_call_end'])==(2*i,2*i+2)
            and t['model_forward_compiled'] is True and t['rope_cache_v2'] is False and t['clone_elision'] is False,'Per-window compiler accounting differs')
        check(sum(c['host_dispatch_seconds'] for c in calls[2*i:2*i+2])<=t['model_seconds']+1e-6,'Host dispatch exceeds GPU-inclusive interval')
    return {'candidate_rollouts':70,'compiled_forward_calls':140,'first_model_graphs':dg,'first_decoder_graphs':vg,'steady_new_graphs':0}


def audit(out):
    began=time.monotonic();out=resolve(out);check=Checks()
    check(not torch.cuda.is_initialized(),'CPU audit must not initialize CUDA')
    if (out/'audit.json').exists():raise FileExistsError('Preserve prior audit')
    plan,result,rows=completed_records(out,check)
    data_run=out.parent.parent;test_run=out.parent
    released=validate_release(data_run,test_run,resolve(plan['release']['file']))
    check(plan['release']==released['release_info'] and plan['recipe']==released['recipe'],'Frozen release/recipe changed')
    samples=cohort_from_readiness(released['readiness']);ids=[s['sample_id'] for s in samples]
    check(plan['samples']==samples and plan['schema']=='miniworld-sealed-test-evaluation-v1','Test identity/schema changed')
    check(plan['test_used_for_selection'] is False and plan['overall_passed'] is False
        and result['test_evaluated'] is True and result['overall_passed'] is False
        and result['independent_audit_passed'] is False and result['whole_pipeline_speed_verified'] is False,'Premature success/scope claim')
    check(plan['modes']==list(MODES) and plan['metric_frames']==list(range(1,9))
        and plan['bootstrap_draws']==10000 and plan['bootstrap_seed']==17,'Contract changed')
    check(set(plan['code_sha256'])==set(SOURCES),'Missing executable source inventory');code_hashes(plan['code_sha256'],check)
    train_inv=inventory(data_run,partitions={'dev'});test_inv=inventory(test_run,partitions={'test'})
    check(train_inv['manifest_sha256']==test_inv['manifest_sha256']==plan['original_manifest_sha256']
        and train_inv['cache_index_sha256']==plan['original_cache_index_sha256']
        and test_inv['cache_index_sha256']==plan['test_cache_index_sha256'],'Original/test cache identity changed')
    check(test_inv['cache_index']['identity']==train_inv['cache_index']['identity'] and set(test_inv['cache_rows'])==set(ids),'Wrong test cache coverage/encoder')
    dev_ids=newdev_ids(train_inv,json.loads(Path(train_inv['manifest_path']).read_text()))
    ref=read_fast_reference(data_run/'residual-perceptual-pilot-evaluation-2304',train_inv,dev_ids)
    check(plan['candidate']==ref['candidate'] and plan['training_audit']==ref['training_audit'],'Training candidate ancestry changed')
    dev_dir=resolve(plan['recipe']['development_evidence']['directory']);dev=json.loads((dev_dir/'results.json').read_text())
    compiler_launches=validate_compiler_launches(plan['recipe'],out,plan,dev_dir,dev['plan'],check)
    dev_lookup={r['sample_id']:r for r in dev['rows'] if r['mode']==DEV_MODE}
    check(plan['dev_parity_ids']==ref['plan']['preview_ids'],'Dev reference windows changed')
    check([(r['sample_id'],r['mode']) for r in rows]==[(s,m) for s in ids for m in BASELINES]+[(s,CANDIDATE) for s in ids],'Baseline-before-LoRA order differs')
    lookup={(r['sample_id'],r['mode']):r for r in rows};inputs=json.loads((out/'input-files.json').read_text())
    check(inputs==result['input_files'] and [r['sample_id'] for r in inputs]==ids,'Input index differs')
    input_records={r['sample_id']:r for r in inputs};raw_hashes={};input_hashes_actual={};errors={k:0. for k in METRICS}
    runtime=json.loads((out/'runtime.json').read_text());parities=json.loads((out/'parity.json').read_text())
    check(runtime==result['runtime'] and parities==result['parities'],'Runtime/parity index differs')
    accounting=check_runtime(runtime,parities,rows,check)
    check([(r['sample_id'],r['mode']) for r in parities]==[(s,m) for s in plan['dev_parity_ids'] for m in BASELINES]
        +[(s,CANDIDATE) for s in plan['dev_parity_ids']],'Four-mode dev parity incomplete')
    def read_output(record):
        path=out/record['raw_file'];check(path.resolve().is_relative_to(out),'Raw output escapes run')
        check(digest(path)==record['raw_sha256'],'Raw output digest differs')
        raw_hashes[record['raw_file']]=record['raw_sha256'];return read_npz(path)
    scale=result['fresh_decoder']['scale']
    check(result['fresh_decoder']==dev['fresh_decoder'],'Separate decoder weights/normalization differ')
    for p in parities:
        sid=p['sample_id'];raw=read_output(p)
        refrow=dev_lookup[sid] if p['mode']==CANDIDATE else ref['all_rows'][sid,p['mode']]
        directory=dev_dir if p['mode']==CANDIDATE else ref['directory'];path=directory/refrow['raw_file']
        check(digest(path)==refrow['raw_sha256'],'Dev parity reference changed');expected=read_npz(path)
        check(raw.keys()==expected.keys() and all(np.array_equal(raw[k],expected[k]) for k in raw),'Dev parity is not bitexact')
        if p['mode']==CANDIDATE:
            comparison=numerical_comparison(raw['prediction'],raw['latents'],expected['prediction'],expected['latents'])
            compare_tree(comparison,{k:p[k] for k in comparison},check)
        else:check(p['prediction_exact'] is True and p['latent_exact'] is True,'Parity exactness claim differs')
    for w in runtime['warmups']:
        raw=read_output(w);sid=w['sample_id'];refrow=dev_lookup[sid]
        expected=read_npz(dev_dir/refrow['raw_file'])
        validate_raw(raw,expected['latents'][:,:,:1],check)
        # The same fixed input must reproduce the later exact dev parity.
        check(all(np.array_equal(raw[k],expected[k]) for k in raw),'Warmup output differs from fixed compiled reference')
    torch.set_num_threads(2);metric,identity=load_metric(ROOT/'.deps/miniworld')
    check(identity==result['metric']==plan['metric']==ref['metric'],'Metric implementation/weights changed')
    rescored=[];max_condition_error=0.;max_fundamental_error=0.
    for i,sid in enumerate(ids):
        sample=load_sample(test_run,test_inv,sid);inp=input_records[sid]
        check(sample['partition']=='test' and sample['split']=='val','Wrong loaded partition')
        check(inp['source_sha256']==test_inv['data_rows'][sid]['sha256'] and inp['cache_sha256']==test_inv['cache_rows'][sid]['sha256'],'Raw/cache binding differs')
        check(digest(out/inp['file'])==inp['sha256'],'Input NPZ changed');input_hashes_actual[inp['file']]=inp['sha256']
        a=read_npz(out/inp['file'])
        check(set(a)=={'observed_rgb','initial_latent','condition','static_condition','prior','canonical_noise'},'Unexpected inference fields')
        obs={k:a[k] for k in ('observed_rgb','initial_latent','condition')}
        hashes=observed_hashes(obs,a['prior'],sample,check)
        check(inp['condition_sha256']==hashes['condition_sha256'],'Saved actual condition hash metadata differs')
        error=float(np.max(np.abs(a['prior'][:,:,:1]-a['initial_latent'])))
        check(error<=.02 and abs(error-inp['prior_contract']['prior_seed_max_abs_error'])<1e-7,'Current-only prior seed causality differs')
        condition,meta=build_condition(sample,partition='test',allowed_ids=set(ids),device='cpu')
        source=observed_input(sample,partition='test',allowed_ids=set(ids))
        static,smeta=condition_for_motion(source,rollout_frames=3,units_per_meter=0.,feature_mode='none',device='cpu')
        for actual,expected in ((a['condition'],condition.numpy()),(a['static_condition'],static.numpy())):
            # Prior dev-only diagnosis demonstrated up to1.995 error in the
            # highest-frequency encoded ray channels under CUDA TF32, despite
            # <0.0005 error in the fundamental. Do not assert false CPU/CUDA
            # bitexactness. Check the fundamental with a stated0.004 numerical
            # tolerance; source binding proves the full CUDA construction.
            err,fundamental=compare_cpu_condition(actual,expected,check)
            max_condition_error=max(max_condition_error,err);max_fundamental_error=max(max_fundamental_error,fundamental)
        check(meta==inp['condition_metadata'] and smeta==inp['static_condition_metadata'],'Causal conditioning metadata differs')
        noise=a['canonical_noise'];nh=tensor_digest(torch.from_numpy(noise))
        check(noise.dtype==np.float32 and noise.shape==(1,48,3,16,28) and np.isfinite(noise).all()
            and inp['noise_seed']==sample_seed(sid,17) and inp['noise_sha256']==nh,'Canonical saved Gaussian differs')
        truth_path=out/f'raw/{sid}__truth.npz';truth=read_npz(truth_path)['truth'];raw_hashes[str(truth_path.relative_to(out))]=digest(truth_path)
        check(np.array_equal(truth,sample['rgb'].numpy()),'Saved truth differs from reserved raw/cache')
        for mode in MODES:
            row=lookup[sid,mode];raw=read_output(row)
            if mode=='repeat_current':
                check(set(raw)=={'prediction'} and np.array_equal(raw['prediction'],np.repeat(a['observed_rgb'][None],9,axis=0)),'Repeat-current baseline changed')
            else:validate_raw(raw,a['initial_latent'],check)
            if mode in ('frozen_base','incumbent'):
                check(row['noise_seed']==inp['noise_seed'] and row['noise_sha256']==nh,'Stochastic baselines unpaired')
                if mode=='frozen_base':check(row['condition_sha256']==inp['static_condition_sha256']==tensor_digest(torch.from_numpy(a['static_condition'])),'Frozen actual condition differs')
                else:check(row['expected_condition_sha256']==hashes['condition_sha256'],'Incumbent expected condition differs')
            elif mode==CANDIDATE:
                validate_run_timing(row,'fused_bf16',hashes,scale,check)
                check(row['input_file_sha256']==inp['sha256'] and row['graphs_before']==row['graphs_after']==runtime['graphs_after_warmup'],'Candidate input/graph changed')
            if mode in ('repeat_current',CANDIDATE):check(not any(k in row for k in ('noise_seed','noise_sha256')),'Deterministic Gaussian pairing claim')
            scores=score_prediction(metric,raw['prediction'],truth)
            for k in METRICS:
                err=max(abs(scores[k]-row[k]),float(np.max(np.abs(np.asarray(scores[k+'_per_frame'])-row[k+'_per_frame']))));errors[k]=max(errors[k],err)
                check(err<=(2e-6 if k=='lpips' else 1e-10),'Saved-pixel metric mismatch')
            rescored.append({**row,**scores})
        if (i+1)%8==0:print(json.dumps({'test_windows_recomputed':i+1,'metric_rows':len(rescored),'max_error':errors}),flush=True)
    recomputed=recompute_summary(rescored,samples,check)
    for key,value in recomputed.items():compare_tree(value,result[key],check)
    check(len(raw_hashes)==338 and len(input_hashes_actual)==64,'Missing output/parity/warmup/truth/input file')
    check(not torch.cuda.is_initialized(),'CPU audit initialized CUDA')
    success=recomputed['provisional_all_gates_passed']
    report={'schema':'miniworld-sealed-test-audit-v1','status':'passed','completed_utc':datetime.now(timezone.utc).isoformat(),
        'checks':check.count,'elapsed_seconds':time.monotonic()-began,'windows':64,'routes':8,'recording_days':8,
        'metric_rows_recomputed':256,'future_frames_recomputed':2048,'dev_parities_bitexact':16,'warmup_outputs_verified':2,
        'metric_max_absolute_error':errors,'condition_cpu_gpu_max_absolute_error':max_condition_error,
        'condition_fundamental_max_absolute_error':max_fundamental_error,'condition_fundamental_cpu_tolerance':.004,
        'condition_high_frequency_cpu_bitexact_claim':False,'recomputed':recomputed,
        'compile_accounting':accounting,'release_binding':released['release_info'],'candidate_binding':ref['candidate'],
        'deterministic_compiler_launch_binding':compiler_launches,
        'training_audit_binding':ref['training_audit'],'source_sha256':{**{n:digest(out/n) for n in REQUIRED},
            'audit_code':digest(Path(__file__)),'original_cache_index':train_inv['cache_index_sha256'],
            'test_cache_index':test_inv['cache_index_sha256'],'manifest':test_inv['manifest_sha256'],
            'prior_dev_pose_precision_diagnostic':digest(data_run/'pose-precision-cpu-diagnostic.json'),
            **{label+'_compiler_launch':entry['sha256'] for label,entry in compiler_launches['launches'].items()},
            **{n:digest(ROOT/'scripts'/n) for n in ('audit_miniworld_fast_residual.py','audit_miniworld_deterministic_residual_evaluation.py',
                'audit_miniworld_lora_common.py','measure_miniworld_perceptual.py','evaluate_miniworld_expanded.py')}},
        'raw_artifact_sha256':raw_hashes,'input_artifact_sha256':input_hashes_actual,
        'gpu_used':False,'cuda_initialized':False,'test_evaluated':True,'independent_audit_passed':True,
        'quality_gate_passed':recomputed['quality_gate']['all_three_baselines_passed'],
        'sampler_decode_speed_passed':recomputed['speed_gate']['all64_below_threshold'],'overall_passed':success,
        'whole_pipeline_speed_verified':False,'test_used_for_selection':False,
        'limitations':'Independent saved-pixel scoring/bootstrap and input identity checks; no GPU replay. Pose fundamentals alone use the unchanged0.004 CPU/CUDA tolerance justified conservatively by the earlier dev-only diagnostic (observed frequency0 max0.00048146); this is not an exact check of720 pose channels or a bound on unseen geometry. High-frequency CUDA construction remains source/runtime evidence. Finite raw decode counters, parameter restoration, compiler graphs and synchronized latency are runtime/source evidence. Gaussian bytes match both stochastic baselines but CUDA RNG is not replayed on CPU. Prior causal construction is source-bound; independent FP32 encoding is not rerun. Sampler+decode latency excludes UVE/seed/prior/condition; no full shared-driving-branch or Tesla production claim.'}
    save_json(out/'audit.json',report)
    print(json.dumps({k:report[k] for k in ('status','checks','elapsed_seconds','quality_gate_passed','sampler_decode_speed_passed','overall_passed')}),flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    audit(p.parse_args().out)
