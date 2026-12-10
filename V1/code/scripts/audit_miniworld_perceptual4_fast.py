"""Independent CPU rescore and evidence audit of the full32dev fast pilot candidate.

Recompute32x8 future scores and route bootstrap; verify160-row matrix, copied
reference pixels/observations, fourFP32 parities and two saved warmups. No GPU,
new inference, test access or claim of complete end-to-end pipeline timing.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import time
import numpy as np
import torch
from audit_miniworld_lora_common import ROOT,Checks,digest,resolve,code_hashes
from audit_miniworld_prior_bridge_evaluation import read_npz
from audit_miniworld_deterministic_residual_evaluation import compare_tree
from audit_miniworld_fast_residual import observed_hashes,validate_raw,validate_run_timing,COMPILE_SETTINGS
from evaluate_miniworld_lora_speed import numerical_comparison
from evaluate_miniworld_lora_ablations import newdev_ids,sample_provenance
from evaluate_miniworld_prior_bridge import inside
from evaluate_miniworld_expanded import score_prediction
from measure_miniworld_perceptual import load_metric,save_json
from prepare_miniworld_optimize_cache import inventory,load_sample
from evaluate_miniworld_perceptual4_fast import SOURCES,read_fast_reference,read_rope_evidence

FP32='residual2304_perceptual4';FAST='residual2304_perceptual4_fused_bf16'
BASELINES=('repeat_current','frozen_base','incumbent');HISTORY=(*BASELINES,FP32)
METRICS=('lpips','ssim','psnr_db')
REQUIRED=('plan.json','results.json','rows.jsonl','progress.json','parity.json','runtime.json','restoration.json','historical-files.json','input-files.json','prior-encodings.json')
MARKERS={'raw_directory','measurement_origin','generation_timing_is_current_run'}


def recompute_summary(rows,samples,check):
    data={s['sample_id']:s for s in samples};ids=sorted(data);routes=sorted({s['route'] for s in samples});modes=(*HISTORY,FAST)
    check(len(data)==len(samples)==32 and len(routes)==4 and all(sum(s['route']==r for s in samples)==8 for r in routes),'Wrong32dev/four-route cohort')
    lookup={(r['sample_id'],r['mode']):r for r in rows}
    check(len(rows)==len(lookup)==160 and set(lookup)=={(s,m) for s in ids for m in modes},'Wrong160 matrix')
    for r in rows:
        check(r['partition']=='dev' and r['split']=='val' and all(r[k]==data[r['sample_id']][k] for k in ('route','recording_day')),'Wrong row identity')
        check(r['evaluated_frame_indices']==list(range(1,9)) and all(np.isfinite(r[k]) for k in METRICS),'Invalid metric values/frames')
    pr={m:{r:{k:float(np.mean([x[k] for x in rows if x['mode']==m and x['route']==r])) for k in METRICS} for r in routes} for m in modes}
    draws=np.random.default_rng(17).integers(0,4,(10000,4))
    def compare(b):
        output={}
        for k in METRICS:
            d=np.asarray([pr[FAST][r][k]-pr[b][r][k] for r in routes])
            output[k]={'route_equal_mean':float(d.mean()),'route_bootstrap_95pct':np.quantile(d[draws].mean(1),[.025,.975]).tolist(),
                'routes':4,'bootstrap_replicates':10000,'bootstrap_seed':17,'resampling_unit':'complete route mean','estimator':'equal weight per route',
                'positive_routes':int((d>0).sum()),'negative_routes':int((d<0).sum()),'zero_routes':int((d==0).sum()),'per_route':dict(zip(routes,d.tolist()))}
        return output
    diffs={b:compare(b) for b in HISTORY};passed={b:diffs[b]['lpips']['route_bootstrap_95pct'][1]<0 and diffs[b]['ssim']['route_bootstrap_95pct'][0]>0 for b in BASELINES}
    fresh=[r for r in rows if r['mode']==FAST]
    timings={k:{'p50':float(np.median(v:=[r[k] for r in fresh])),'p95':float(np.percentile(v,95)),'max':float(max(v))} for k in
        ('generation_seconds','model_seconds','decode_seconds','first_four_future_ready_seconds','second_four_future_interval_seconds','full_eight_future_ready_seconds')}
    return {'summary':{m:{k:float(np.mean([pr[m][r][k] for r in routes])) for k in METRICS} for m in modes},'per_route':pr,'candidate_minus_comparisons':diffs,
        'development_quality_gate':{'baseline_passed':passed,'all_three_baselines_passed_on_dev':all(passed.values())},'timing_seconds':timings,
        'development_speed_diagnostic':{'threshold_s':.8,'fresh_windows':32,'windows_below_threshold':sum(r['generation_seconds']<.8 for r in fresh),
            'all32_below_threshold':all(r['generation_seconds']<.8 for r in fresh),'scope':'synchronized sampler+stream decode only; encoders/condition excluded'}}


def validate_runtime(runtime,restoration,enabled,check):
    check(set(restoration)=={'original_DiT_parameters_unchanged','original_DiT_modules_restored','BF16_decoder_parameters_unchanged','BF16_decoder_modules_restored','BF16_decoder_cache_cleared'} and all(v is True for v in restoration.values()),'Runtime restoration failed')
    fusion=runtime['fusion'];check(fusion['count']==len(fusion['pairs'])==29 and len({p[k] for p in fusion['pairs'] for k in ('norm','silu')})==58
        and fusion['fullgraph'] is True and fusion['dynamic'] is False and fusion['options']=={'triton.cudagraphs':False},'Wrong fusion configuration')
    before,warm,after=(runtime[k] for k in ('graphs_before_warmup','graphs_after_warmup','graphs_after_steady'))
    check(all(isinstance(v,int) for v in (before,warm,after)) and 0<=before<warm==after,'No actual fusion compilation or new steady graph')
    check(runtime['compiler_counters_after_warmup']['stats']['unique_graphs']==runtime['compiler_counters_after_steady']['stats']['unique_graphs']==warm,'Compiler counters differ')
    check(isinstance(runtime['compiler_phase_times_after_warmup'],str) and bool(runtime['compiler_phase_times_after_warmup']),'Compile phase evidence missing')
    for k in ('fresh_decoder_load_seconds','setup_seconds'):check(np.isfinite(runtime[k]) and runtime[k]>=0,'Invalid setup timing')
    if not enabled:check(runtime['rope'] is None,'Disabled RoPE unexpectedly active')
    else:
        rope=runtime['rope'];check(rope['schema']=='miniworld-two-frame-rope-cache-v2' and rope['setup_build_calls']==0
            and rope['original_two_frame_build_calls']==rope['cache_misses']==1 and rope['cache_requests']==rope['delegated_calls']==34*56
            and rope['cache_hits']==34*56-1 and len(rope['tables'])==1 and all(rope[k] is True for k in ('restored','model_tensors_unchanged','cached_tables_unchanged')),'Lazy RoPE runtime/counters/restoration differs')
    return warm


def validate_rope_call(row,enabled,first,check):
    check(row['rope_cache_v2'] is enabled,'RoPE flag differs')
    expected={'cache_requests':56,'cache_hits':55 if first else 56,'cache_misses':1 if first else 0,'delegated_calls':56} if enabled else {}
    check(row['rope_call_counters']==expected,'Lazy RoPE per-call counts differ')


def audit(out,*,metadata_only=False):
    began=time.monotonic();out=resolve(out);check=Checks();check(not torch.cuda.is_initialized(),'CPU audit must not initialize CUDA')
    missing=[n for n in REQUIRED if not (out/n).is_file()]
    if metadata_only:
        value={'status':'pending_evaluation' if missing else 'ready_for_cpu_audit','missing':missing,'cuda_initialized':False,'audit_written':False};print(json.dumps(value),flush=True);return value
    if missing:raise FileNotFoundError('Completed full32 evaluation required: '+str(missing))
    if (out/'audit.json').exists():raise FileExistsError('Preserve previous audit')
    plan=json.loads((out/'plan.json').read_text());result=json.loads((out/'results.json').read_text());rows=[json.loads(x) for x in (out/'rows.jsonl').read_text().splitlines() if x.strip()]
    check(result['status']=='complete' and result['plan']==plan and result['rows']==rows,'Incomplete results/plan/log')
    check(json.loads((out/'progress.json').read_text())=={'stage':'complete','rows':160,'new_completed':32,'total':160},'Incomplete progress')
    check((plan['schema'],plan['history'],plan['mode'],plan['reused_rows'],plan['new_rows'],plan['total_rows'],plan['fp32_parity_windows'],plan['warmups'])==
        ('miniworld-perceptual4-fast-development-v1',list(HISTORY),FAST,128,32,160,4,2),'Fixed selection/matrix changed')
    check((plan['time'],plan['model_forward_calls'],plan['gaussian_noise_used'],plan['teacher_prefix'],plan['cfg'],plan['scale'],plan['metric_frames'],plan['bootstrap_draws'],plan['bootstrap_seed'],plan['RMS_pairs'],plan['LoRA_merged'])==
        (.5,2,False,False,1.,.01,list(range(1,9)),10000,17,29,False),'Recipe/frames/CI changed')
    for value in (plan,result):check(all(value[k] is False for k in ('overall_passed','test_evaluated','selection_is_final_test_authorization','paired_noise_comparable')),'Development scope overclaim')
    check(result['full_pipeline_timing_measured'] is False and plan['compile_settings']==COMPILE_SETTINGS,'Timing or compile scope differs')
    check(set(plan['code_sha256'])==set(SOURCES),'Code inventory differs');code_hashes(plan['code_sha256'],check)
    data_run=resolve(plan['reference']['directory']).parent;inv=inventory(data_run,partitions={'dev'});ids=newdev_ids(inv,json.loads(Path(inv['manifest_path']).read_text()))
    check(plan['manifest_sha256']==inv['manifest_sha256'] and plan['cache_index_sha256']==inv['cache_index_sha256'],'Data changed')
    check(plan['optimization_contract_sha256']==digest(data_run/'optimization-contract.json'),'Frozen contract changed')
    reference=read_fast_reference(resolve(plan['reference']['directory']),inv,ids)
    check(reference['identity']==plan['reference']==result['source_reference'] and reference['candidate']==plan['candidate']
        and reference['training_audit']==plan['training_audit'] and reference['plan']['samples']==plan['samples'],'Audited selected weights/data ancestry changed')
    check(plan['preview_ids']==reference['plan']['preview_ids'] and len(plan['preview_ids'])==4,'Fixed preview set changed')
    check(read_rope_evidence(resolve(plan['rope_evidence']['directory']) if plan['rope_evidence'] else None,plan['rope_cache_v2'])==plan['rope_evidence'],'RoPE prior evidence differs')
    check([(r['sample_id'],r['mode']) for r in rows]==[(s,m) for s in ids for m in HISTORY]+[(s,FAST) for s in ids],'Wrong row order')
    lookup={(r['sample_id'],r['mode']):r for r in rows};files={};raw_hashes={};input_hashes={};prior_hashes={}
    for sid in ids:
        for mode in HISTORY:
            row=lookup[sid,mode];old=reference['all_rows'][sid,mode]
            check({k:v for k,v in row.items() if k not in MARKERS}=={k:v for k,v in old.items() if k not in MARKERS}
                and row['generation_timing_is_current_run'] is False and row['measurement_origin']=='copied_audited_pilot_reference','Historical score/timing changed')
            files[row['raw_file']]=row['raw_sha256']
        name=f'raw/{sid}__truth.npz';files[name]=reference['audit']['raw_artifact_sha256'][name]
    check(files==result['historical_artifact_sha256']==json.loads((out/'historical-files.json').read_text()),'Historical index differs')
    for name,sha in files.items():check(digest(out/name)==digest(reference['directory']/name)==sha,'Historical bytes changed');raw_hashes[name]=sha
    inp=json.loads((out/'input-files.json').read_text());pri=json.loads((out/'prior-encodings.json').read_text())
    check(inp==result['input_files']==[reference['inputs'][s] for s in ids] and pri==result['prior_encodings']==[reference['priors'][s] for s in ids],'Input/prior indexes differ')
    for records,key,target in ((inp,'input_artifact_sha256',input_hashes),(pri,'prior_artifact_sha256',prior_hashes)):
        for row in records:
            check(digest(out/row['file'])==digest(reference['directory']/row['file'])==row['sha256']==reference['audit'][key][row['file']],'Causal input/P bytes differ');target[row['file']]=row['sha256']
    runtime=json.loads((out/'runtime.json').read_text());restoration=json.loads((out/'restoration.json').read_text())
    check(runtime==result['runtime'] and restoration==result['restoration'],'Runtime index differs');warm=validate_runtime(runtime,restoration,plan['rope_cache_v2'],check)
    decoder_dir=data_run/'decoder-rms-compile';da=json.loads((decoder_dir/'audit.json').read_text())
    check(da['status']=='passed' and da['source_sha256']['results.json']==digest(decoder_dir/'results.json'),'Decoder precision evidence changed')
    precision=json.loads((decoder_dir/'results.json').read_text())['runtime']['eager']['precision']
    check(result['fresh_decoder']==precision and plan['decoder_case']=={k:precision[k] for k in ('name','weights','channels_last_3d')},'Fresh decoder state/scale changed')
    from miniworld_runtime import VAE
    check(digest(VAE)==plan['vae_sha256']==inv['cache_index']['identity']['vae_sha256'],'VAE bytes changed')
    parity=json.loads((out/'parity.json').read_text());check(parity==result['parity'] and [r['sample_id'] for r in parity]==plan['preview_ids'],'Four original parities incomplete')
    check(len(runtime['warmups'])==2,'Two warmups missing')
    parities={r['sample_id']:r for r in parity};errors={k:0. for k in METRICS};rescored=[];extra_hashes={};timing_count=0
    torch.set_num_threads(2);metric,identity=load_metric(ROOT/'.deps/miniworld');check(identity==result['metric']==reference['metric'],'Metric weights/implementation differ')
    for index,sid in enumerate(ids):
        sample=load_sample(data_run,inv,sid);check(sample['partition']=='dev' and sample_provenance(sample,inv)==plan['samples'][index],'Wrong actual sample')
        actual=read_npz(out/reference['inputs'][sid]['file']);p=read_npz(out/reference['priors'][sid]['file']);check(set(p)=={'static_prior'},'Prior fields differ')
        hashes=observed_hashes(actual,p['static_prior'],sample,check);seed=actual['initial_latent'];truth=read_npz(out/f'raw/{sid}__truth.npz')['truth']
        check(np.array_equal(truth,sample['rgb'].numpy()),'Truth does not match fixed dev')
        old=lookup[sid,FP32];original=read_npz(out/old['raw_file']);validate_raw(original,seed,check)
        check(all(old[k]==v for k,v in hashes.items()),'Actual input hashes do not match FP32 reference')
        def check_output(record,arm,expected,comparison_field=None):
            nonlocal timing_count
            check(record['raw_file']==expected and digest(out/expected)==record['raw_sha256'],'Saved raw path/hash changed')
            raw=read_npz(out/expected);validate_raw(raw,seed,check)
            comparison=numerical_comparison(raw['prediction'],raw['latents'],original['prediction'],original['latents'])
            compare_tree(comparison,record[comparison_field] if comparison_field else {k:record[k] for k in comparison},check)
            check(comparison['latent_exact'] and (comparison['rgb_exact'] if arm=='original_fp32' else True),'Original parity/fast latent equality failed')
            timing=record.get('timing',record);validate_run_timing(timing,arm,hashes,precision['scale'],check);timing_count+=1
            check(not any(k in timing for k in ('condition_seconds','prior_encode_seconds','standalone_inference_seconds_including_prior_encode')),'Cached timings claim encoder measurement')
            extra_hashes[expected]=record['raw_sha256'];return raw
        if sid in parities:check_output(parities[sid],'original_fp32',f'parity/{sid}.npz')
        if sid==ids[0]:
            for i,w in enumerate(runtime['warmups']):
                check(w['sample_id']==sid and w['index']==i and w['first_call_after_configuration'] is (i==0),'Warmup order/cold flag differs')
                check_output(w,'fused_bf16',f'warmup/{i}.npz','vs_original_fp32');validate_rope_call(w['timing'],plan['rope_cache_v2'],i==0,check)
        row=lookup[sid,FAST];raw=check_output(row,'fused_bf16',f'raw/{sid}__{FAST}.npz','vs_original_fp32')
        check(row['candidate_sha256']==plan['candidate']['sha256'] and row['input_file_sha256']==reference['inputs'][sid]['sha256'] and row['prior_file_sha256']==reference['priors'][sid]['sha256'],'Selected weight/input bindings differ')
        check(row['measurement_origin']=='fresh_full32_fast_evaluation' and row['generation_timing_is_current_run'] is True and row['graphs_before']==row['graphs_after']==warm,'Fresh timing/new graph changed')
        validate_rope_call(row,plan['rope_cache_v2'],False,check)
        scores=score_prediction(metric,raw['prediction'],truth)
        for k in METRICS:
            err=max(abs(scores[k]-row[k]),float(np.max(np.abs(np.asarray(scores[k+'_per_frame'])-row[k+'_per_frame']))));errors[k]=max(errors[k],err)
            check(err<=(2e-6 if k=='lpips' else 1e-10),'Saved-pixel metric mismatch')
        rescored.append({**row,**scores})
        if (index+1)%8==0:print(json.dumps({'windows':index+1,'rescored':len(rescored),'max_metric_error':errors}),flush=True)
    recomputed=recompute_summary([*rows[:128],*rescored],plan['samples'],check)
    for key,value in recomputed.items():compare_tree(value,result[key],check)
    check(timing_count==38 and len(extra_hashes)==38 and len(raw_hashes)==160,'Missing32fresh+4parity+2warmup or historical outputs')
    check(not torch.cuda.is_initialized(),'CPU audit initialized CUDA')
    report={'schema':'miniworld-perceptual4-fast-development-audit-v1','status':'passed','completed_utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.monotonic()-began,'checks':check.count,
        'rows':160,'windows':32,'copied_rows_exact':128,'copied_raw_files_exact':160,'new_metric_rows_recomputed':32,'future_frames_recomputed':256,
        'original_FP32_parities_bitexact':4,'saved_warmup_outputs_checked':2,'all32_fast_latents_bitexact':True,'timing_records_checked':timing_count,
        'metric_max_absolute_error':errors,'recomputed':recomputed,'reference_binding':reference['identity'],'training_audit_binding':reference['training_audit'],
        'source_sha256':{**{n:digest(out/n) for n in REQUIRED},'manifest':inv['manifest_sha256'],'cache_index':inv['cache_index_sha256'],'optimization_contract':digest(data_run/'optimization-contract.json'),
            'audit_code':digest(Path(__file__)),'audit_common':digest(ROOT/'scripts/audit_miniworld_lora_common.py'),
            **{name:digest(ROOT/'scripts'/name) for name in ('audit_miniworld_fast_residual.py','audit_miniworld_deterministic_residual_evaluation.py','audit_miniworld_prior_bridge_evaluation.py','evaluate_miniworld_lora_speed.py','measure_miniworld_perceptual.py','evaluate_miniworld_expanded.py')}},
        'raw_artifact_sha256':{**raw_hashes,**extra_hashes},'input_artifact_sha256':input_hashes,'prior_artifact_sha256':prior_hashes,
        'runtime_restoration_record':restoration,'compiler_runtime_record':{k:v for k,v in runtime.items() if k.startswith('graphs_')},'decoder_precision_audit_sha256':digest(decoder_dir/'audit.json'),
        'gpu_used':False,'cuda_initialized':False,'test_images_or_predictions_read':False,'overall_passed':False,
        'limitations':'Independent saved-pixel metric and route-bootstrap recomputation, not GPU replay. Restored parameter/module/cache, raw-preclamp finite counts and compiler counters remain runtime/source evidence; unclamped tensors and parameter snapshots are not saved.38 synchronized sampler/decode wall records include checked reductions/begin/end; prior/seed/UVE/condition costs excluded and not measured as zero.32 fresh timings follow two saved warmups; historicalFP32 timings are not simultaneous controls. Development-informed selection, LPIPS shared with training, no Gaussian pairing or final-test/generalization claim.'}
    save_json(out/'audit.json',report);print(json.dumps({k:report[k] for k in ('status','checks','elapsed_seconds','metric_max_absolute_error')}),flush=True);return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--metadata-only',action='store_true');a=p.parse_args();audit(a.out,metadata_only=a.metadata_only)
