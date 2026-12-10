"""Complete fixed-dev32 precision/speed evaluation of audited perceptual4 step2304.

Four original FP32 RGB/latent parities must pass before a separate BF16/CL3d
VAE with29 compiled RMS/SiLU pairs generates32 new outputs. Optional lazy RoPE
v2 requires prior audited parity evidence. No LoRA merge, model change, Gaussian,
encoder rerun, test access or final-test authorization. Historical128 rows retain
historical timing. All new outputs and both warmups are saved losslessly.
"""
from __future__ import annotations
import argparse
import copy
from contextlib import nullcontext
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
from miniworld_rope_cache_v2 import cached_two_frame_rope
from benchmark_miniworld_fast_residual import (SOURCES as FAST_SOURCES,load_reference_inputs,
    module_identity,run_parities,COMPILE_SETTINGS)
from benchmark_miniworld_lora_merge import parameter_versions
from benchmark_miniworld_decoder_precision import CASES,fresh_vae
from benchmark_miniworld_decoder_rms_compile import fused_rms_silu,unique_graphs,compiler_counters
from evaluate_miniworld_residual_perceptual_pilot import (
    SOURCES as PILOT_SOURCES,read_pilot_reference,activate_candidate,BASELINES,MODES)
from audit_miniworld_residual_perceptual_pilot_evaluation import REQUIRED as PILOT_REQUIRED
from audit_miniworld_residual_perceptual_pilot_training import read_audited_candidate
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

FP32_MODE=MODES['perceptual4'];FAST_MODE='residual2304_perceptual4_fused_bf16'
HISTORY=(*BASELINES,FP32_MODE);METRICS=('lpips','ssim','psnr_db')
SOURCES=tuple(dict.fromkeys((*FAST_SOURCES,*PILOT_SOURCES,
 'scripts/audit_miniworld_residual_perceptual_pilot_evaluation.py',
 'scripts/miniworld_rope_cache_v2.py','scripts/evaluate_miniworld_perceptual4_fast.py')))


def verify_pilot_records(plan,result,audit,inv,ids):
    if (audit['schema'],audit['status'],audit['rows'],audit['windows'],audit['new_metric_rows_recomputed'],audit['saved_parent_parities_bitexact'])!=(
        'miniworld-residual-perceptual-pilot-development-audit-v1','passed',192,32,64,4):
        raise ValueError('Completed independent192-row pilot audit required')
    if (result['status']!='complete' or result['plan']!=plan or plan['schema']!='miniworld-residual-perceptual-pilot-development-v1'
        or [r['sample_id'] for r in plan['samples']]!=ids or plan['manifest_sha256']!=inv['manifest_sha256']
        or plan['cache_index_sha256']!=inv['cache_index_sha256'] or plan['metric_frames']!=list(range(1,9))
        or any(result[k] is not False for k in ('overall_passed','test_evaluated','selection_is_final_test_authorization'))):
        raise ValueError('Pilot identity/cohort/scope differs')
    if (plan['time'],plan['model_forward_calls'],plan['gaussian_noise_used'],plan['teacher_prefix'],plan['vae_dtype'],plan['scale'],plan['cfg'])!=(.5,2,False,False,'float32',.01,1.):
        raise ValueError('Pilot inference differs')
    if set(plan['code_sha256'])!=set(PILOT_SOURCES):raise ValueError('Pilot source inventory differs')
    if not all(audit['paired_training_verified'].values()):raise ValueError('Pilot paired training was not verified')
    for key,value in audit['recomputed'].items():compare_tree(value,result[key],Checks())
    if not result['development_quality_gate'][FP32_MODE]['all_three_baselines_passed_on_dev']:
        raise ValueError('Fixed selected FP32 candidate did not pass all three development comparisons')
    lookup={(r['sample_id'],r['mode']):r for r in result['rows']}
    if len(lookup)!=192 or any((s,m) not in lookup for s in ids for m in HISTORY):raise ValueError('Incomplete pilot rows')
    return lookup


def read_fast_reference(directory,inv,ids,*,allow_pending=False):
    directory=Path(directory).resolve();run=Path(inv['manifest_path']).resolve().parent.parent
    if directory!=run/'residual-perceptual-pilot-evaluation-2304':raise ValueError('Use fixed audited pilot2304 reference')
    names=(*PILOT_REQUIRED,'audit.json');missing=[n for n in names if not (directory/n).is_file()]
    if missing:
        if allow_pending:return {'status':'pending_reference_audit','ready_for_gpu':False,'missing':missing}
        raise FileNotFoundError(str(missing))
    plan=json.loads((directory/'plan.json').read_text());result=json.loads((directory/'results.json').read_text());audit=json.loads((directory/'audit.json').read_text())
    lookup=verify_pilot_records(plan,result,audit,inv,ids)
    for name in PILOT_REQUIRED:
        if sha256(directory/name)!=audit['source_sha256'][name]:raise ValueError('Pilot audited file changed: '+name)
    for key,name in (('audit_code','scripts/audit_miniworld_residual_perceptual_pilot_evaluation.py'),('audit_common','scripts/audit_miniworld_lora_common.py'),('old_timing_and_hash_helper','scripts/audit_miniworld_deterministic_residual_evaluation.py')):
        if sha256(ROOT/name)!=audit['source_sha256'][key]:raise ValueError('Pilot audit source changed')
    for name,expected in plan['code_sha256'].items():
        if sha256(ROOT/name)!=expected:raise ValueError('Pilot evaluation source changed')
    if audit['source_sha256']['manifest']!=inv['manifest_sha256'] or audit['source_sha256']['cache_index']!=inv['cache_index_sha256']:raise ValueError('Pilot audit data differs')
    parent=read_pilot_reference(Path(plan['reference']['directory']),inv,ids)
    if parent['identity']!=plan['reference'] or parent['identity']!=audit['reference_binding']:raise ValueError('Pilot parent ancestry changed')
    selected=read_audited_candidate(Path(plan['candidate']['perceptual4']['path']).parent.parent,run,inv)
    if (selected['candidate']!=plan['candidate']['perceptual4'] or selected['training_audit']!=plan['training_audit']['perceptual4']
        or selected['training_audit']!=audit['training_audit_binding']['perceptual4']
        or selected['config']['arm']!='perceptual4' or selected['config']['residual']['perceptual_weight']!=4.
        or selected['candidate']['step']!=2304 or selected['config']['warm_start']['sha256']!=parent['candidate']['sha256']):raise ValueError('Fixed candidate ancestry/config changed')
    for record in audit['training_audit_binding'].values():
        if sha256(Path(record['path']))!=record['sha256']:raise ValueError('Paired training audit changed')
    inputs={r['sample_id']:r for r in result['input_files']};priors={r['sample_id']:r for r in result['prior_encodings']}
    if set(inputs)!=set(ids) or set(priors)!=set(ids):raise ValueError('Input/prior coverage changed')
    for sid in ids:
        for records,key in ((inputs,'input_artifact_sha256'),(priors,'prior_artifact_sha256')):
            row=records[sid]
            if audit[key][row['file']]!=row['sha256'] or sha256(inside(directory,row['file']))!=row['sha256']:raise ValueError('Actual input/prior changed')
        for mode in HISTORY:
            row=lookup[sid,mode];require_dev(row)
            if audit['raw_artifact_sha256'][row['raw_file']]!=row['raw_sha256'] or sha256(inside(directory,row['raw_file']))!=row['raw_sha256']:raise ValueError('Pilot historical raw changed')
    return {'status':'passed','ready_for_gpu':True,'directory':directory,'plan':plan,'audit':audit,'results':result,
        'identity':{'directory':str(directory),**{n.replace('.','_')+'_sha256':sha256(directory/n) for n in names}},
        'candidate':selected['candidate'],'state':selected['state'],'training_audit':selected['training_audit'],
        'inputs':inputs,'priors':priors,'lookup':{sid:lookup[sid,FP32_MODE] for sid in ids},'all_rows':lookup,'metric':result['metric']}


def read_rope_evidence(path,enabled):
    if not enabled:
        if path is not None:raise ValueError('RoPE evidence requires explicit --rope-cache-v2')
        return None
    if path is None:raise ValueError('--rope-cache-v2 requires --rope-evidence directory')
    path=Path(path).resolve();audit=json.loads((path/'audit.json').read_text());result=json.loads((path/'results.json').read_text())
    if (audit['schema']!='miniworld-rope-cache-residual-benchmark-audit-v2' or audit['status']!='passed' or not audit['parity_passed'] or result['status']!='complete'
        or not result['schedule_output_equivalent_on_fixed_previews'] or audit['source_sha256']['results.json']!=sha256(path/'results.json')):
        raise ValueError('Passed original-context RoPE v2 benchmark audit required')
    plan=result['plan']
    if (plan['schema']!='miniworld-rope-cache-residual-benchmark-v2'
        or sha256(path/'plan.json')!=audit['source_sha256']['plan.json']
        or json.loads((path/'plan.json').read_text())!=plan):raise ValueError('RoPE evidence plan changed')
    for name,value in plan['code_sha256'].items():
        if sha256(ROOT/name)!=value:raise ValueError('RoPE benchmark source changed')
    if plan['code_sha256'].get('scripts/miniworld_rope_cache_v2.py')!=sha256(ROOT/'scripts/miniworld_rope_cache_v2.py'):
        raise ValueError('RoPE evidence is not for the current v2 helper')
    return {'directory':str(path),'audit_sha256':sha256(path/'audit.json'),'results_sha256':sha256(path/'results.json'),
        'scope':'Four previews on a prior checkpoint; selected2304 still requires full32 latent equality and complete quality/speed evaluation'}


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
            if not row['vs_original_fp32']['latent_exact'] or row['nonfinite_raw_elements_per_chunk']!=[0,0] or row['generation_timing_is_current_run'] is not True:raise ValueError('Fast output proof differs')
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
    p.add_argument('--rope-cache-v2',action='store_true');p.add_argument('--rope-evidence',type=Path)
    p.add_argument('--metadata-only',action='store_true');return p


@torch.no_grad()
def main():
    args=parser().parse_args();inv=inventory(args.data_run,partitions={'dev'});ids=newdev_ids(inv,json.loads(Path(inv['manifest_path']).read_text()))
    reference=read_fast_reference(args.pilot_reference,inv,ids,allow_pending=args.metadata_only)
    rope_evidence=read_rope_evidence(args.rope_evidence,args.rope_cache_v2)
    if args.metadata_only:
        print(json.dumps({'status':reference['status'],'ready_for_gpu':reference['ready_for_gpu'],'windows':len(ids),'new_rows':32,'total_rows':160,'rope_cache_v2':args.rope_cache_v2,'rope_evidence':rope_evidence,'cuda_initialized':torch.cuda.is_initialized()}),flush=True);return
    if args.out.exists() and any(args.out.iterdir()):raise FileExistsError('Use a new empty output directory')
    args.out.mkdir(parents=True,exist_ok=True)
    plan={'schema':'miniworld-perceptual4-fast-development-v1','created_utc':datetime.now(timezone.utc).isoformat(),'command':shlex.join([sys.executable,*sys.argv]),
        'reference':reference['identity'],'candidate':reference['candidate'],'training_audit':reference['training_audit'],'samples':reference['plan']['samples'],'preview_ids':reference['plan']['preview_ids'],
        'manifest_sha256':inv['manifest_sha256'],'cache_index_sha256':inv['cache_index_sha256'],'optimization_contract_sha256':sha256(args.data_run/'optimization-contract.json'),
        'code_sha256':{n:sha256(ROOT/n) for n in SOURCES},'vae_sha256':sha256(VAE),'metric_frames':list(range(1,9)),'bootstrap_draws':10000,'bootstrap_seed':17,
        'history':HISTORY,'mode':FAST_MODE,'reused_rows':128,'new_rows':32,'total_rows':160,'fp32_parity_windows':4,'warmups':2,
        'time':.5,'model_forward_calls':2,'gaussian_noise_used':False,'teacher_prefix':False,'cfg':1.,'scale':.01,'decoder_case':CASES[2],'RMS_pairs':29,'compile_settings':COMPILE_SETTINGS,
        'rope_cache_v2':args.rope_cache_v2,'rope_evidence':rope_evidence,'LoRA_merged':False,
        'timing_scope':'Synchronized wall: both DiT forwards + streaming VAE begin/reset,2+1 decode,end and finite GPU reductions. Cached UVE/seed/prior encoders, condition preparation, validation/hashes, CPU finite reads, conversion/transfer, metrics/I/O, setup excluded. Not full pipeline.',
        'first_call_scope':'Two saved warmups after configuration; first includes lazy compilation and any lazy RoPE first miss.32 new samples are steady after warmups. Original FP32 comparison timings historical.',
        'selection':'Development-informed precision selection after audited LPIPS4 pilot. No independent or final test claim.',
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
    before=parameter_versions(engine.model.net);modules_before=module_identity(engine.model.net);parities=[];runtime={};stage='fp32_parity'
    def store(category,name,pred,latent):
        path=args.out/category/(name+'.npz');atomic_npz(path,prediction=pred,latents=latent)
        return {'raw_file':str(path.relative_to(args.out)),'raw_sha256':sha256(path)}
    def compare_original(sid,pred,latent):
        with np.load(args.out/reference['lookup'][sid]['raw_file'],allow_pickle=False) as raw:return numerical_comparison(pred,latent,raw['prediction'],raw['latents'])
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
            with fused_rms_silu(decoder.model) as fusion,cached_two_frame_rope(engine.model.net) if args.rope_cache_v2 else nullcontext(None) as rope:
                torch.cuda.synchronize();runtime.update(setup_seconds=time.perf_counter()-began,fusion=fusion,rope=rope)
                def predict(sid):
                    counts={k:rope[k] for k in ('cache_requests','cache_hits','cache_misses','delegated_calls')} if rope else {}
                    pred,latent,timing=generate_fast_residual(engine,*inputs[sid],decoder_vae=decoder)
                    verify_observations(timing,reference['lookup'][sid]);timing['rope_cache_v2']=args.rope_cache_v2
                    timing['rope_call_counters']={k:rope[k]-v for k,v in counts.items()} if rope else {}
                    return pred,latent,timing
                stage='warmup';graphs_start=unique_graphs();runtime['graphs_before_warmup']=graphs_start;runtime['warmups']=[]
                for i in range(2):
                    pred,latent,timing=predict(ids[0]);comparison=compare_original(ids[0],pred,latent)
                    row={'sample_id':ids[0],'index':i,'first_call_after_configuration':i==0,'timing':timing,'vs_original_fp32':comparison,**store('warmup',str(i),pred,latent)}
                    runtime['warmups'].append(row);atomic_json(args.out/'runtime.json',runtime)
                    if not comparison['latent_exact']:raise ValueError('Warmup changed original DiT latents')
                warm=unique_graphs();graph_guard(graphs_start,warm,warm);runtime['graphs_after_warmup']=warm
                runtime['compiler_counters_after_warmup']=compiler_counters();runtime['compiler_phase_times_after_warmup']=compile_times()
                stage='steady';atomic_json(args.out/'runtime.json',runtime)
                with (args.out/'rows.jsonl').open('x') as log:
                    for row in rows:log.write(json.dumps(row)+'\n')
                    log.flush()
                    for i,sid in enumerate(ids):
                        gb=unique_graphs();pred,latent,timing=predict(sid);ga=unique_graphs();comparison=compare_original(sid,pred,latent)
                        raw=store('raw',sid+'__'+FAST_MODE,pred,latent)
                        row={**{k:samples[sid][k] for k in ('sample_id','route','recording_day','partition','split')},'mode':FAST_MODE,**timing,**raw,
                            'vs_original_fp32':comparison,'graphs_before':gb,'graphs_after':ga,'generation_timing_is_current_run':True,'measurement_origin':'fresh_full32_fast_evaluation',
                            'candidate_sha256':reference['candidate']['sha256'],'input_file_sha256':reference['inputs'][sid]['sha256'],'prior_file_sha256':reference['priors'][sid]['sha256']}
                        atomic_json(args.out/'latest-output.json',row)
                        if not comparison['latent_exact']:raise ValueError('Fast recipe changed original DiT latent output')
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
        limitations='32 fixed development windows after development-informed selection. BF16 RGB may change and all32 are rescored; latents must match auditedFP32 exactly. Encoders/conditions cached and their cost unmeasured here. All historical timing reused, not simultaneous control. No Gaussian pairing, final-test access or independent generalization claim.')
    atomic_json(args.out/'results.json',result);atomic_json(args.out/'progress.json',{'stage':'complete','rows':160,'new_completed':32,'total':160})
    print(json.dumps({'summary':result['summary'],'quality':result['development_quality_gate'],'timing':result['timing_seconds']}),flush=True)

if __name__=='__main__':main()
