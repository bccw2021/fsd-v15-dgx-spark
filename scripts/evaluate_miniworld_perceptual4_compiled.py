"""Full32 development evaluation: compiled causal DiT plus fused BF16 decoder.

The original FP32 four-window gate is unchanged. Compiled latents may differ;
all32 future RGB outputs are scored anew, with independent observed seed exact.
The model-only compile benchmark must already be complete and independently
audited before GPU execution. No RoPE cache, clone elision, merge or test access.
"""
from __future__ import annotations
import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import sys
import time
import numpy as np
import torch
from miniworld_runtime import ROOT,VAE,setup,sha256,environment
from miniworld_lora import inject_attention_lora
from miniworld_fast_residual_decoder import generate_fast_residual
import miniworld_deterministic_residual as residual
from miniworld_compiled_residual_forward import compiled_residual_forward
from evaluate_miniworld_perceptual4_fast import read_fast_reference, SOURCES as REFERENCE_SOURCES
from benchmark_miniworld_compiled_residual_forward import SOURCES as BENCHMARK_SOURCES
from benchmark_miniworld_fast_residual import (load_reference_inputs,
    module_identity,run_parities,COMPILE_SETTINGS)
from benchmark_miniworld_lora_merge import parameter_versions
from benchmark_miniworld_decoder_precision import CASES,fresh_vae
from benchmark_miniworld_decoder_rms_compile import fused_rms_silu,unique_graphs,compiler_counters
from evaluate_miniworld_residual_perceptual_pilot import activate_candidate,BASELINES,MODES
from audit_miniworld_lora_common import Checks
from audit_miniworld_deterministic_residual_evaluation import compare_tree
from evaluate_miniworld_deterministic_residual import generate_residual,verify_observations
from evaluate_miniworld_lora_ablations import newdev_ids,require_dev
from evaluate_miniworld_lora_speed import numerical_comparison
from evaluate_miniworld_lora_extension import copy_verified
from evaluate_miniworld_lora import atomic_npz
from evaluate_miniworld_prior_bridge import inside
from evaluate_miniworld_motion import MotionEngine,contact
from evaluate_miniworld_expanded import score_prediction
from prepare_miniworld_optimize_cache import inventory,load_sample,atomic_json
from summarize_miniworld_expanded import route_bootstrap

FP32_MODE=MODES['perceptual4'];FAST_MODE='residual2304_perceptual4_compiled_fused_bf16'
HISTORY=(*BASELINES,FP32_MODE);METRICS=('lpips','ssim','psnr_db')
SOURCES=tuple(dict.fromkeys((*REFERENCE_SOURCES,*BENCHMARK_SOURCES,
 'scripts/evaluate_miniworld_perceptual4_compiled.py',
 'scripts/audit_miniworld_compiled_residual_forward.py')))

def seed_exact(actual,expected):
    if (actual.shape!=expected.shape or actual.shape!=(1,48,3,16,28)
            or actual.dtype!=np.float32 or expected.dtype!=np.float32
            or not np.isfinite(actual).all() or not np.isfinite(expected).all()):
        raise ValueError('Require finite original-shape FP32 latent arrays')
    return bool(np.array_equal(actual[:,:,:1],expected[:,:,:1]))


def check_forward_calls(calls,*,steady):
    if len(calls)!=2 or [r['frames'] for r in calls]!=[2,3]:
        raise ValueError('Each generated window requires exactly two original-prefix calls')
    for row in calls:
        if (row['status']!='complete' or row['new_graphs']<0
                or row['unique_graphs_after']-row['unique_graphs_before']!=row['new_graphs']
                or not np.isfinite(row['host_dispatch_seconds']) or row['host_dispatch_seconds']<=0):
            raise ValueError('Incomplete/invalid compiled-forward evidence')
        if steady and (row['new_graphs']!=0 or row['first_shape_call']):
            raise ValueError('Steady call compiled an additional graph or shape')


def warm_forward_guard(calls):
    if len(calls)!=4:raise ValueError('Two saved warmups require four DiT calls')
    check_forward_calls(calls[:2],steady=False);check_forward_calls(calls[2:],steady=True)
    if any(not r['first_shape_call'] or r['new_graphs']<=0 for r in calls[:2]):
        raise ValueError('Both prefix shapes must produce real compiled graphs')


def verify_compile_records(plan,result,audit,reference,inv):
    expected={'windows':4,'measured_rows':24,'saved_latent_outputs_verified':32,
        'eager_reference_parities_bitexact':4,'saved_warmups_verified':4,
        'within_arm_three_repeat_groups_exact':8,'actual_input_files_verified':4,'actual_prior_files_verified':4}
    if (audit.get('schema')!='miniworld-compiled-residual-forward-benchmark-audit-v1'
            or audit.get('status')!='passed' or any(audit.get(k)!=v for k,v in expected.items())):
        raise ValueError('Complete independently audited four-window compile benchmark required')
    if (result['status']!='complete' or result['failure'] is not None or result['plan']!=plan
            or plan['schema']!='miniworld-compiled-residual-forward-benchmark-v1'
            or plan['candidate']!=reference['candidate'] or audit['candidate_binding']!=reference['candidate']
            or plan['training_audit']!=reference['training_audit'] or audit['training_audit_binding']!=reference['training_audit']
            or plan['reference']!=reference['identity'] or audit['reference_binding']!=reference['identity']
            or plan['preview_ids']!=reference['plan']['preview_ids']
            or any(plan[k]!=inv[k] for k in ('manifest_sha256','cache_index_sha256'))):
        raise ValueError('Compile benchmark candidate/reference/data identity differs')
    if plan['compiler']!={'backend':'inductor','fullgraph':True,'dynamic':False,**COMPILE_SETTINGS}:
        raise ValueError('Compiler configuration differs')
    if plan['fixed_recipe']!={'time':.5,'model_forward_calls':2,'gaussian_noise_used':False,
            'teacher_prefix':False,'LoRA_merged':False,'rope_cache':False}:
        raise ValueError('Compile evidence recipe differs')
    for key in ('overall_passed','test_evaluated','quality_gate_passed','whole_pipeline_speed_verified'):
        if result[key] is not False or audit[key] is not False:raise ValueError('Benchmark scope changed')
    if any(audit[k] is not False for k in ('gpu_used','cuda_initialized','test_images_or_predictions_read')):
        raise ValueError('Independent audit scope changed')
    if set(plan['code_sha256'])!=set(BENCHMARK_SOURCES):raise ValueError('Compile benchmark source inventory differs')
    from audit_miniworld_compiled_residual_forward import validate_runtime
    graphs=validate_runtime(result['runtime'],result['rows'],Checks())
    compare_tree(graphs,audit['graph_accounting'],Checks())
    compare_tree(audit['summary_recomputed'],result['summary'],Checks())


def read_compile_evidence(directory,reference,inv,*,allow_pending=False):
    directory=Path(directory).resolve()
    required=('plan.json','results.json','progress.json','parity.json','runtime.json','input-bindings.json','rows.jsonl')
    missing=[n for n in (*required,'audit.json') if not (directory/n).is_file()]
    if missing or not reference.get('ready_for_gpu',False):
        if allow_pending:return {'status':'pending_compile_evidence','ready_for_gpu':False,'directory':str(directory),'missing':missing}
        raise FileNotFoundError('Completed audited compile evidence and pilot reference required: '+str(missing))
    plan=json.loads((directory/'plan.json').read_text());result=json.loads((directory/'results.json').read_text())
    audit=json.loads((directory/'audit.json').read_text());verify_compile_records(plan,result,audit,reference,inv)
    source=audit['source_sha256']
    paths={n:directory/n for n in required}
    paths.update(manifest=Path(inv['manifest_path']),cache_index=Path(inv['manifest_path']).parent.parent/'cache/index.json',
        audit_code=ROOT/'scripts/audit_miniworld_compiled_residual_forward.py',
        audit_common=ROOT/'scripts/audit_miniworld_lora_common.py',
        reference_reader=ROOT/'scripts/evaluate_miniworld_perceptual4_fast.py',
        raw_reader=ROOT/'scripts/audit_miniworld_prior_bridge_evaluation.py',
        input_hash_helper=ROOT/'scripts/audit_miniworld_deterministic_residual_evaluation.py')
    if set(paths)!=set(source):raise ValueError('Compile audit source inventory differs')
    for name,path in paths.items():
        if sha256(path)!=source[name]:raise ValueError('Compile audited source/artifact changed: '+name)
    for name,value in plan['code_sha256'].items():
        if sha256(ROOT/name)!=value:raise ValueError('Compile benchmark source changed: '+name)
    if json.loads((directory/'runtime.json').read_text())!=result['runtime'] or json.loads((directory/'parity.json').read_text())!=result['parity']:
        raise ValueError('Compile runtime/parity records differ')
    for key,count,base in (('raw_artifact_sha256',32,directory),('input_artifact_sha256',8,directory),
            ('reference_artifact_sha256',12,reference['directory'])):
        if len(audit[key])!=count:raise ValueError('Compile evidence artifact count differs')
        for name,value in audit[key].items():
            if sha256(inside(base,name))!=value:raise ValueError('Compile evidence raw/input/reference changed')
    return {'status':'passed','ready_for_gpu':True,'directory':str(directory),
        'audit_sha256':sha256(directory/'audit.json'),
        **{n.replace('.','_')+'_sha256':sha256(directory/n) for n in required},
        'helper_sha256':sha256(ROOT/'scripts/miniworld_compiled_residual_forward.py'),
        'audit_code_sha256':sha256(ROOT/'scripts/audit_miniworld_compiled_residual_forward.py'),
        'scope':'Four fixed dev previews, model-only speed and finite/exact-seed evidence. Compiled latent differences are allowed; full32 RGB quality is not yet established.'}


def warm_combined_guard(before,warm,calls):
    warm_forward_guard(calls)
    model_graphs=sum(r['new_graphs'] for r in calls)
    if warm-before<=model_graphs:raise ValueError('RMS decoder fusion captured no additional graphs')
    return {'model_graphs':model_graphs,'decoder_graphs':warm-before-model_graphs}


def graph_guard(before,warm,now):
    if warm<=before or now!=warm:raise ValueError('Fusion must compile real graphs in warmup and none in steady evaluation')


def summarize(rows,samples):
    ids={s['sample_id']:s for s in samples};routes=sorted({s['route'] for s in samples});modes=(*HISTORY,FAST_MODE)
    lookup={(r['sample_id'],r['mode']):r for r in rows}
    if len(ids)!=32 or len(routes)!=4 or any(sum(s['route']==x for s in samples)!=8 for x in routes) or len(rows)!=len(lookup) or len(rows)!=160:
        raise ValueError('Require32dev/four routes and160 records')
    if len(rows)!=160 or set(lookup)!={(s,m) for s in ids for m in modes}:raise ValueError('Incomplete160 matrix')
    for row in rows:
        require_dev(row)
        if row['evaluated_frame_indices']!=list(range(1,9)) or any(not np.isfinite(row[k]) for k in METRICS):raise ValueError('Invalid metrics')
        if any(row[k]!=ids[row['sample_id']][k] for k in ('route','recording_day')):raise ValueError('Wrong route/date')
        if row['mode']==FAST_MODE:
            verify_observations(row,lookup[row['sample_id'],FP32_MODE])
            if (row['vae_dtype'],row['time'],row['model_forward_calls'],row['gaussian_noise_used'],row['teacher_prefix'])!=('bfloat16',.5,2,False,False):raise ValueError('Fast recipe differs')
            if (row['observed_seed_exact'] is not True or row['nonfinite_raw_elements_per_chunk']!=[0,0]
                    or row['generation_timing_is_current_run'] is not True or row['model_forward_compiled'] is not True):raise ValueError('Compiled output proof differs')
            if any(not np.isfinite(row['vs_original_fp32'][k]) for k in ('latent_max_abs','latent_mean_abs')):raise ValueError('Nonfinite compiled latent difference')
            for key in ('generation_seconds','model_seconds','decode_seconds','first_four_future_ready_seconds','second_four_future_interval_seconds','full_eight_future_ready_seconds'):
                if not np.isfinite(row[key]) or row[key]<=0:raise ValueError('Finite positive synchronized timings required')
            if (row['graphs_before']!=row['graphs_after'] or row['compiled_call_end']-row['compiled_call_start']!=2
                    or row['rope_cache_v2'] is not False or row['clone_elision'] is not False):raise ValueError('Compiled forward recipe/accounting differs')
        elif row['generation_timing_is_current_run'] is not False:raise ValueError('Historical timings mislabeled')
    per_route={m:{r:{k:float(np.mean([x[k] for x in rows if x['mode']==m and x['route']==r])) for k in METRICS} for r in routes} for m in modes}
    def comparison(a,b):return {k:{**route_bootstrap([per_route[a][r][k]-per_route[b][r][k] for r in routes],samples=10000,seed=17),'per_route':{r:per_route[a][r][k]-per_route[b][r][k] for r in routes}} for k in METRICS}
    diffs={b:comparison(FAST_MODE,b) for b in HISTORY};gates={b:diffs[b]['lpips']['route_bootstrap_95pct'][1]<0 and diffs[b]['ssim']['route_bootstrap_95pct'][0]>0 for b in BASELINES}
    fresh=[r for r in rows if r['mode']==FAST_MODE]
    timings={k:{'p50':float(np.median(v:=[r[k] for r in fresh])),'p95':float(np.percentile(v,95)),'max':float(max(v))} for k in ('generation_seconds','model_seconds','decode_seconds','first_four_future_ready_seconds','second_four_future_interval_seconds','full_eight_future_ready_seconds')}
    return {'summary':{m:{k:float(np.mean([per_route[m][r][k] for r in routes])) for k in METRICS} for m in modes},'per_route':per_route,'candidate_minus_comparisons':diffs,
        'development_quality_gate':{'baseline_passed':gates,'all_three_baselines_passed_on_dev':all(gates.values())},'timing_seconds':timings,
        'development_speed_diagnostic':{'threshold_s':.8,'fresh_windows':32,'windows_below_threshold':sum(r['generation_seconds']<.8 for r in fresh),'all32_below_threshold':all(r['generation_seconds']<.8 for r in fresh),'scope':'synchronized sampler+stream decode only; encoders/condition excluded'},
        'overall_passed':False,'test_evaluated':False,'selection_is_final_test_authorization':False,'paired_noise_comparable':False}


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('pilot-reference','data-run','out'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--compile-evidence',type=Path,required=True)
    p.add_argument('--metadata-only',action='store_true');return p


@torch.no_grad()
def main():
    args=parser().parse_args();inv=inventory(args.data_run,partitions={'dev'});ids=newdev_ids(inv,json.loads(Path(inv['manifest_path']).read_text()))
    reference=read_fast_reference(args.pilot_reference,inv,ids,allow_pending=args.metadata_only)
    compile_evidence=read_compile_evidence(args.compile_evidence,reference,inv,allow_pending=args.metadata_only)
    if args.metadata_only:
        print(json.dumps({'status':compile_evidence['status'],'ready_for_gpu':reference['ready_for_gpu'] and compile_evidence['ready_for_gpu'],'windows':len(ids),'new_rows':32,'total_rows':160,'compile_evidence':compile_evidence,'cuda_initialized':torch.cuda.is_initialized()}),flush=True);return
    if args.out.exists() and any(args.out.iterdir()):raise FileExistsError('Use a new empty output directory')
    args.out.mkdir(parents=True,exist_ok=True)
    plan={'schema':'miniworld-perceptual4-compiled-development-v1','created_utc':datetime.now(timezone.utc).isoformat(),'command':shlex.join([sys.executable,*sys.argv]),
        'reference':reference['identity'],'candidate':reference['candidate'],'training_audit':reference['training_audit'],'samples':reference['plan']['samples'],'preview_ids':reference['plan']['preview_ids'],
        'manifest_sha256':inv['manifest_sha256'],'cache_index_sha256':inv['cache_index_sha256'],'optimization_contract_sha256':sha256(args.data_run/'optimization-contract.json'),
        'code_sha256':{n:sha256(ROOT/n) for n in SOURCES},'vae_sha256':sha256(VAE),'metric_frames':list(range(1,9)),'bootstrap_draws':10000,'bootstrap_seed':17,
        'history':HISTORY,'mode':FAST_MODE,'reused_rows':128,'new_rows':32,'total_rows':160,'fp32_parity_windows':4,'warmups':2,
        'time':.5,'model_forward_calls':2,'gaussian_noise_used':False,'teacher_prefix':False,'cfg':1.,'scale':.01,'decoder_case':CASES[2],'RMS_pairs':29,'compile_settings':COMPILE_SETTINGS,
        'rope_cache_v2':False,'clone_elision':False,'LoRA_merged':False,'compiled_forward':True,
        'compile_evidence':compile_evidence,'model_compile_configuration':{'backend':'inductor','fullgraph':True,'dynamic':False,**COMPILE_SETTINGS},
        'numerical_policy':'Original four FP32 outputs must be bitexact. Compiled outputs may differ; seed must remain exact, latents/decoded pixels finite, all32 future RGB rescored. No fixed graph count or latent-error equivalence threshold.',
        'timing_scope':'Synchronized wall: both DiT forwards + streaming VAE begin/reset,2+1 decode,end and finite GPU reductions. Cached UVE/seed/prior encoders, condition preparation, validation/hashes, CPU finite reads, conversion/transfer, metrics/I/O, setup excluded. Not full pipeline.',
        'first_call_scope':'Two saved warmups after configuration; first includes lazy DiT and RMS/SiLU compilation; second must compile no new graphs.32 new samples are steady after warmups. Original FP32 comparison timings historical.',
        'selection':'Development-informed compiled-forward selection after audited LPIPS4 pilot and bounded model-only compiler audit. No independent or final test claim.',
        'paired_noise_comparable':False,'overall_passed':False,'test_evaluated':False,'selection_is_final_test_authorization':False}
    atomic_json(args.out/'plan.json',plan)
    rows=[];files={}
    for sid in ids:
        for mode in HISTORY:
            row=copy.deepcopy(reference['all_rows'][sid,mode]);row.update(generation_timing_is_current_run=False,measurement_origin='copied_audited_pilot_reference',raw_directory=str(args.out.resolve()))
            rows.append(row);files[row['raw_file']]=row['raw_sha256']
        name=f'raw/{sid}__truth.npz';files[name]=reference['audit']['raw_artifact_sha256'][name]
    for name,digest in files.items():copy_verified(inside(reference['directory'],name),args.out/name,digest)
    input_files=[reference['inputs'][s] for s in ids];prior_encodings=[reference['priors'][s] for s in ids]
    for r in (*input_files,*prior_encodings):copy_verified(inside(reference['directory'],r['file']),args.out/r['file'],r['sha256'])
    for name,value in (('historical-files.json',files),('input-files.json',input_files),('prior-encodings.json',prior_encodings)):atomic_json(args.out/name,value)
    setup();engine=MotionEngine(inv);engine.vae.dtype=torch.float32
    if engine.metric_identity!=reference['metric'] or sha256(VAE)!=inv['cache_index']['identity']['vae_sha256']:raise ValueError('Metric/codec changed')
    if any(p.dtype!=torch.float32 for p in engine.vae.model.parameters()) or any(s.dtype!=torch.float32 for s in engine.vae.scale):raise ValueError('Original FP32 VAE required')
    cfg=reference['candidate']['lora_configuration'];lora=inject_attention_lora(engine.model,rank=cfg['rank'],alpha=cfg['alpha']);activate_candidate(engine,lora,reference['state'])
    samples={s:load_sample(args.data_run,inv,s) for s in ids};inputs={}
    for sid in ids:
        source,c,p=load_reference_inputs(reference,samples[sid]);inputs[sid]=(source,c.to('cuda'),p.to('cuda'))
    before=parameter_versions(engine.model.net);modules_before=module_identity(engine.model.net);original_forward=residual.forward_causal_prefix;parities=[];runtime={};stage='fp32_parity'
    def store(category,name,pred,latent):
        path=args.out/category/(name+'.npz');atomic_npz(path,prediction=pred,latents=latent)
        return {'raw_file':str(path.relative_to(args.out)),'raw_sha256':sha256(path)}
    def compare_original(sid,pred,latent):
        with np.load(args.out/reference['lookup'][sid]['raw_file'],allow_pickle=False) as raw:
            comparison=numerical_comparison(pred,latent,raw['prediction'],raw['latents'])
            comparison['observed_seed_exact']=seed_exact(latent,raw['latents'])
            return comparison
    def original(sid):
        pred,latent,timing=generate_residual(engine,*inputs[sid]);verify_observations(timing,reference['lookup'][sid])
        row={'sample_id':sid,**compare_original(sid,pred,latent),'timing':timing,**store('parity',sid,pred,latent)}
        parities.append(row);atomic_json(args.out/'parity.json',parities);return row
    decoder=None;restoration={}
    try:
        run_parities(plan['preview_ids'],original)
        stage='decoder_setup';from miniworld.vae.wan22_vae import Wan2_2_VAE
        began=time.perf_counter();decoder,decoder_info=fresh_vae(Wan2_2_VAE,CASES[2],'cuda');runtime['fresh_decoder_load_seconds']=time.perf_counter()-began
        decoder_before=parameter_versions(decoder.model);decoder_modules_before=module_identity(decoder.model)
        from torch._dynamo.utils import compile_times
        with torch._dynamo.config.patch(**COMPILE_SETTINGS):
            torch.cuda.synchronize();began=time.perf_counter()
            with fused_rms_silu(decoder.model) as fusion,compiled_residual_forward(engine.model.net) as compiled:
                torch.cuda.synchronize();runtime.update(setup_seconds=time.perf_counter()-began,fusion=fusion,compiled_forward=compiled,rope=None)
                def predict(sid):
                    call_start=len(compiled['calls'])
                    pred,latent,timing=generate_fast_residual(engine,*inputs[sid],decoder_vae=decoder)
                    verify_observations(timing,reference['lookup'][sid])
                    check_forward_calls(compiled['calls'][call_start:],steady=(stage=='steady'))
                    timing.update(model_forward_compiled=True,compiled_call_start=call_start,
                        compiled_call_end=len(compiled['calls']),rope_cache_v2=False,clone_elision=False)
                    return pred,latent,timing
                stage='warmup';graphs_start=unique_graphs();runtime['graphs_before_warmup']=graphs_start;runtime['warmups']=[]
                for i in range(2):
                    warm_before=unique_graphs();pred,latent,timing=predict(ids[0]);comparison=compare_original(ids[0],pred,latent)
                    row={'sample_id':ids[0],'index':i,'first_call_after_configuration':i==0,'timing':timing,'graphs_before':warm_before,'graphs_after':unique_graphs(),'vs_original_fp32':comparison,**store('warmup',str(i),pred,latent)}
                    runtime['warmups'].append(row);atomic_json(args.out/'runtime.json',runtime)
                    if not comparison['observed_seed_exact']:raise ValueError('Warmup changed observed seed')
                    if i==1 and unique_graphs()!=warm_before:raise ValueError('Second warmup triggered additional compilation')
                warm=unique_graphs();graph_guard(graphs_start,warm,warm)
                runtime['warmup_graph_partition']=warm_combined_guard(graphs_start,warm,compiled['calls']);runtime['graphs_after_warmup']=warm
                runtime['compiler_counters_after_warmup']=compiler_counters();runtime['compiler_phase_times_after_warmup']=compile_times()
                stage='steady';atomic_json(args.out/'runtime.json',runtime)
                with (args.out/'rows.jsonl').open('x') as log:
                    for row in rows:log.write(json.dumps(row)+'\n')
                    log.flush()
                    for i,sid in enumerate(ids):
                        gb=unique_graphs();pred,latent,timing=predict(sid);ga=unique_graphs();comparison=compare_original(sid,pred,latent)
                        raw=store('raw',sid+'__'+FAST_MODE,pred,latent)
                        row={**{k:samples[sid][k] for k in ('sample_id','route','recording_day','partition','split')},'mode':FAST_MODE,**timing,**raw,
                            'vs_original_fp32':comparison,'observed_seed_exact':comparison['observed_seed_exact'],'graphs_before':gb,'graphs_after':ga,'generation_timing_is_current_run':True,'measurement_origin':'fresh_full32_compiled_evaluation',
                            'candidate_sha256':reference['candidate']['sha256'],'input_file_sha256':reference['inputs'][sid]['sha256'],'prior_file_sha256':reference['priors'][sid]['sha256']}
                        atomic_json(args.out/'latest-output.json',row)
                        if not comparison['observed_seed_exact']:raise ValueError('Compiled recipe changed observed seed')
                        graph_guard(graphs_start,warm,gb);graph_guard(graphs_start,warm,ga)
                        row.update(score_prediction(engine.metric,pred,samples[sid]['rgb'].numpy()));rows.append(row);log.write(json.dumps(row)+'\n');log.flush()
                        progress={'stage':'evaluating','rows':len(rows),'new_completed':i+1,'total':160};atomic_json(args.out/'progress.json',progress)
                        print(json.dumps({**progress,'sample_id':sid,'seconds':row['generation_seconds'],'lpips':row['lpips']}),flush=True)
                runtime['graphs_after_steady']=unique_graphs();runtime['compiler_counters_after_steady']=compiler_counters();graph_guard(graphs_start,warm,runtime['graphs_after_steady'])
        stage='restoration'
    except Exception as error:
        atomic_json(args.out/'failure.json',{'status':'failed','stage':stage,'error_type':type(error).__name__,'error':str(error),'new_rows_completed':len(rows)-128,'runtime':runtime,'overall_passed':False})
        atomic_json(args.out/'progress.json',{'stage':'failed','rows':len(rows),'new_completed':len(rows)-128,'total':160});raise
    finally:
        restoration['original_forward_binding_restored']=residual.forward_causal_prefix is original_forward
        if 'compiled_forward' in runtime:
            restoration['compiled_context_restored']=runtime['compiled_forward']['restored'] is True
            restoration['compiled_context_model_tensors_unchanged']=runtime['compiled_forward']['model_tensors_unchanged'] is True
        restoration['original_DiT_parameters_unchanged']=parameter_versions(engine.model.net)==before
        restoration['original_DiT_modules_restored']=module_identity(engine.model.net)==modules_before
        if decoder is not None:
            restoration['BF16_decoder_parameters_unchanged']=parameter_versions(decoder.model)==decoder_before
            restoration['BF16_decoder_modules_restored']=module_identity(decoder.model)==decoder_modules_before
            restoration['BF16_decoder_cache_cleared']=not hasattr(decoder.model,'_stream_scale') and all(v is None for v in decoder.model._feat_map)
        atomic_json(args.out/'restoration.json',restoration);atomic_json(args.out/'runtime.json',runtime)
    if not all(restoration.values()):
        atomic_json(args.out/'failure.json',{'status':'failed_restoration','restoration':restoration,'overall_passed':False})
        raise ValueError('Parameters/modules/cache not restored')
    if read_compile_evidence(args.compile_evidence,reference,inv)!=compile_evidence:raise ValueError('Compilation evidence changed during evaluation')
    result=summarize(rows,plan['samples'])
    for sid in plan['preview_ids']:
        arrays={}
        for mode in ('truth','repeat_current',FP32_MODE,FAST_MODE):
            with np.load(args.out/f'raw/{sid}__{mode}.npz',allow_pickle=False) as raw:arrays[mode]=raw['truth' if mode=='truth' else 'prediction'].copy()
        contact(args.out/f'{sid}-contact.png',arrays)
    for name,expected in plan['code_sha256'].items():
        if sha256(ROOT/name)!=expected:raise ValueError('Source changed during evaluation')
    if sha256(reference['candidate']['path'])!=reference['candidate']['sha256'] or sha256(VAE)!=plan['vae_sha256']:raise ValueError('Weight bytes changed')
    for name,expected in reference['identity'].items():
        if name.endswith('_sha256'):
            filename=name.removesuffix('_sha256').replace('_jsonl','.jsonl').replace('_json','.json')
            if sha256(reference['directory']/filename)!=expected:raise ValueError('Reference changed')
    if sha256(args.data_run/'optimization-contract.json')!=plan['optimization_contract_sha256']:raise ValueError('Contract changed')
    if inventory(args.data_run,partitions={'dev'})['cache_index_sha256']!=inv['cache_index_sha256'] or sha256(inv['manifest_path'])!=inv['manifest_sha256']:raise ValueError('Data changed')
    result.update(status='complete',plan=plan,rows=rows,parity=parities,runtime=runtime,restoration=restoration,fresh_decoder=decoder_info,
        historical_artifact_sha256=files,input_files=input_files,prior_encodings=prior_encodings,metric=engine.metric_identity,environment=environment(),
        source_reference=reference['identity'],full_pipeline_timing_measured=False,
        limitations='32 fixed development windows after development-informed selection. Compiled DiT latents and BF16 RGB may change and all32 are rescored; observed seed remains exact. Full32 quality must establish whether compiled arithmetic is acceptable. Encoders/conditions cached and their cost unmeasured here. All historical timing reused, not simultaneous control. No Gaussian pairing, final-test access or independent generalization claim.')
    atomic_json(args.out/'results.json',result);atomic_json(args.out/'progress.json',{'stage':'complete','rows':160,'new_completed':32,'total':160})
    print(json.dumps({'summary':result['summary'],'quality':result['development_quality_gate'],'timing':result['timing_seconds']}),flush=True)

if __name__=='__main__':main()
