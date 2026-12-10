"""Independent CPU rescore and evidence audit of the full32dev compiled DiT + BF16 decoder candidate.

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
from evaluate_miniworld_perceptual4_compiled import SOURCES,read_fast_reference,read_compile_evidence
from audit_miniworld_perceptual4_fast import validate_runtime as validate_decoder_runtime

FP32='residual2304_perceptual4';FAST='residual2304_perceptual4_compiled_fused_bf16'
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
    check(all(np.isfinite(r[k]) and r[k]>0 for r in fresh for k in
        ('generation_seconds','model_seconds','decode_seconds','first_four_future_ready_seconds',
         'second_four_future_interval_seconds','full_eight_future_ready_seconds')),'Invalid positive steady timing')
    timings={k:{'p50':float(np.median(v:=[r[k] for r in fresh])),'p95':float(np.percentile(v,95)),'max':float(max(v))} for k in
        ('generation_seconds','model_seconds','decode_seconds','first_four_future_ready_seconds','second_four_future_interval_seconds','full_eight_future_ready_seconds')}
    return {'summary':{m:{k:float(np.mean([pr[m][r][k] for r in routes])) for k in METRICS} for m in modes},'per_route':pr,'candidate_minus_comparisons':diffs,
        'development_quality_gate':{'baseline_passed':passed,'all_three_baselines_passed_on_dev':all(passed.values())},'timing_seconds':timings,
        'development_speed_diagnostic':{'threshold_s':.8,'fresh_windows':32,'windows_below_threshold':sum(r['generation_seconds']<.8 for r in fresh),
            'all32_below_threshold':all(r['generation_seconds']<.8 for r in fresh),'scope':'synchronized sampler+stream decode only; encoders/condition excluded'}}


def validate_compiled_runtime(runtime,restoration,rows,check):
    required={'original_forward_binding_restored','original_DiT_parameters_unchanged',
        'original_DiT_modules_restored','BF16_decoder_parameters_unchanged',
        'BF16_decoder_modules_restored','BF16_decoder_cache_cleared',
        'compiled_context_restored','compiled_context_model_tensors_unchanged'}
    check(set(restoration)==required and all(v is True for v in restoration.values()),'Compiler/decoder restoration differs')
    warm=validate_decoder_runtime(runtime,{k:v for k,v in restoration.items()
        if k not in ('original_forward_binding_restored','compiled_context_restored','compiled_context_model_tensors_unchanged')},False,check)
    info=runtime['compiled_forward'];calls=info['calls']
    check(info['schema']=='miniworld-compiled-residual-forward-v1' and info['backend']=='inductor'
        and info['compile_configuration']=={'fullgraph':True,'dynamic':False,**COMPILE_SETTINGS},'Wrong pure-forward compiler contract')
    check(info['restored'] is True and info['model_tensors_unchanged'] is True
        and info['gpu_numerical_or_latency_verified'] is False and info['future_labels_accepted'] is False,'Compiler restoration/claim differs')
    check(np.isfinite(info['setup_seconds']) and info['setup_seconds']>=0,'Invalid compiler lazy setup time')
    context=info['precision_context']
    check(context['autocast_enabled'] is True and context['autocast_dtype']=='torch.bfloat16'
        and context['inference_mode'] is True and context['grad_enabled'] is False,'Not actual BF16 inference context')
    check(context['float32_matmul_precision'] in ('highest','high','medium')
        and all(isinstance(context[k],bool) for k in ('cuda_matmul_allow_tf32',
            'cuda_matmul_allow_fp16_reduced_precision_reduction','cuda_matmul_allow_bf16_reduced_precision_reduction')),'Missing actual math context')
    check(len(calls)==68,'Two warmups plus32 predictions require68 compiled prefix calls')
    warmups=runtime['warmups'];fresh=[r for r in rows if r['mode']==FAST]
    check(len(warmups)==2 and len(fresh)==32,'Warmup/steady coverage differs')
    start=runtime['graphs_before_warmup']
    check(warmups[0]['graphs_before']==start and warmups[0]['graphs_after']==warm
        and warmups[1]['graphs_before']==warmups[1]['graphs_after']==warm,'Second warmup compiled additional graphs')
    previous=start
    for i,call in enumerate(calls):
        check((call['index'],call['frames'],call['first_shape_call'],call['status'])==
            (i,2+i%2,i<2,'complete'),'Compiled call sequence differs')
        check(isinstance(call['new_graphs'],int) and (call['new_graphs']>0 if i<2 else call['new_graphs']==0)
            and call['unique_graphs_after']-call['unique_graphs_before']==call['new_graphs'],'Unexpected first/steady graph construction')
        expected=previous if i<2 else warm
        check(call['unique_graphs_before']==expected,'Global graph count at compiled entry differs')
        check(np.isfinite(call['host_dispatch_seconds']) and call['host_dispatch_seconds']>=0,'Invalid host dispatch record')
        previous=call['unique_graphs_after']
    dit_graphs=sum(c['new_graphs'] for c in calls[:2]);decoder_graphs=warm-start-dit_graphs
    check(dit_graphs>=2 and decoder_graphs>0,'Real first-shape and decoder compilation required')
    check(runtime['warmup_graph_partition']=={'model_graphs':dit_graphs,'decoder_graphs':decoder_graphs},
        'Recorded model/decoder graph partition differs')
    for i,record in enumerate([*warmups,*fresh]):
        timing=record.get('timing',record)
        check(timing['compiled_call_start']==2*i and timing['compiled_call_end']==2*i+2
            and timing['model_forward_compiled'] is True and timing['rope_cache_v2'] is False
            and timing['clone_elision'] is False,'Per-window compiler/transform accounting differs')
        check(sum(c['host_dispatch_seconds'] for c in calls[2*i:2*i+2])<=timing['model_seconds']+1e-6,
            'Host dispatch exceeds enclosing synchronized model interval')
    return warm,{'compiled_forward_calls':68,'first_prefix_graphs':dit_graphs,
        'first_decoder_graphs':decoder_graphs,'steady_new_graphs':0,'first_shape_host_dispatch_seconds':
        {str(c['frames']):c['host_dispatch_seconds'] for c in calls[:2]},
        'host_dispatch_is_gpu_latency':False}


def compare_saved_output(raw,original,seed,require_exact,check):
    validate_raw(raw,seed,check)
    comparison=numerical_comparison(raw['prediction'],raw['latents'],original['prediction'],original['latents'])
    comparison['observed_seed_exact']=bool(np.array_equal(raw['latents'][:,:,:1],seed))
    check(comparison['observed_seed_exact'],'Compiled output changed independent seed')
    if require_exact:check(comparison['latent_exact'] and comparison['rgb_exact'],'Original parity failed')
    return comparison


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
        ('miniworld-perceptual4-compiled-development-v1',list(HISTORY),FAST,128,32,160,4,2),'Fixed selection/matrix changed')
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
    check(plan['rope_cache_v2'] is False and plan['clone_elision'] is False and plan['compiled_forward'] is True,'Unplanned inference transform')
    check(plan['model_compile_configuration']=={'backend':'inductor','fullgraph':True,'dynamic':False,**COMPILE_SETTINGS},'Model compiler configuration differs')
    compile_evidence=read_compile_evidence(resolve(plan['compile_evidence']['directory']),reference,inv)
    check(compile_evidence==plan['compile_evidence'],'Model-only compile evidence changed')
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
    check(runtime==result['runtime'] and restoration==result['restoration'],'Runtime index differs');warm,compile_accounting=validate_compiled_runtime(runtime,restoration,rows,check)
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
            raw=read_npz(out/expected)
            comparison=compare_saved_output(raw,original,seed,arm=='original_fp32',check)
            compare_tree(comparison,record[comparison_field] if comparison_field else {k:record[k] for k in comparison},check)
            timing=record.get('timing',record);validate_run_timing(timing,arm,hashes,precision['scale'],check);timing_count+=1
            check(not any(k in timing for k in ('condition_seconds','prior_encode_seconds','standalone_inference_seconds_including_prior_encode')),'Cached timings claim encoder measurement')
            extra_hashes[expected]=record['raw_sha256'];return raw
        if sid in parities:check_output(parities[sid],'original_fp32',f'parity/{sid}.npz')
        if sid==ids[0]:
            for i,w in enumerate(runtime['warmups']):
                check(w['sample_id']==sid and w['index']==i and w['first_call_after_configuration'] is (i==0),'Warmup order/cold flag differs')
                check_output(w,'fused_bf16',f'warmup/{i}.npz','vs_original_fp32')
        row=lookup[sid,FAST];raw=check_output(row,'fused_bf16',f'raw/{sid}__{FAST}.npz','vs_original_fp32')
        check(row['candidate_sha256']==plan['candidate']['sha256'] and row['input_file_sha256']==reference['inputs'][sid]['sha256'] and row['prior_file_sha256']==reference['priors'][sid]['sha256'],'Selected weight/input bindings differ')
        check(row['measurement_origin']=='fresh_full32_compiled_evaluation' and row['generation_timing_is_current_run'] is True and row['graphs_before']==row['graphs_after']==warm,'Fresh timing/new graph changed')
        check(row['observed_seed_exact'] is True,'Saved new-row seed claim differs')
        scores=score_prediction(metric,raw['prediction'],truth)
        check(scores['evaluated_frame_indices']==row['evaluated_frame_indices']==list(range(1,9)),
            'Scoring frames differ or observed frame entered metric')
        for k in METRICS:
            err=max(abs(scores[k]-row[k]),float(np.max(np.abs(np.asarray(scores[k+'_per_frame'])-row[k+'_per_frame']))));errors[k]=max(errors[k],err)
            check(err<=(2e-6 if k=='lpips' else 1e-10),'Saved-pixel metric mismatch')
        rescored.append({**row,**scores})
        if (index+1)%8==0:print(json.dumps({'windows':index+1,'rescored':len(rescored),'max_metric_error':errors}),flush=True)
    recomputed=recompute_summary([*rows[:128],*rescored],plan['samples'],check)
    for key,value in recomputed.items():compare_tree(value,result[key],check)
    check(timing_count==38 and len(extra_hashes)==38 and len(raw_hashes)==160,'Missing32fresh+4parity+2warmup or historical outputs')
    check(not torch.cuda.is_initialized(),'CPU audit initialized CUDA')
    report={'schema':'miniworld-perceptual4-compiled-development-audit-v1','status':'passed','completed_utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.monotonic()-began,'checks':check.count,
        'rows':160,'windows':32,'copied_rows_exact':128,'copied_raw_files_exact':160,'new_metric_rows_recomputed':32,'future_frames_recomputed':256,
        'original_FP32_parities_bitexact':4,'saved_warmup_outputs_checked':2,'all32_compiled_latents_finite_and_seed_exact':True,'compiled_latent_differences_recomputed':32,'compile_accounting':compile_accounting,'compile_evidence_binding':compile_evidence,'timing_records_checked':timing_count,
        'metric_max_absolute_error':errors,'recomputed':recomputed,'reference_binding':reference['identity'],
        'candidate_binding':reference['candidate'],'training_audit_binding':reference['training_audit'],
        'source_sha256':{**{n:digest(out/n) for n in REQUIRED},'manifest':inv['manifest_sha256'],'cache_index':inv['cache_index_sha256'],'optimization_contract':digest(data_run/'optimization-contract.json'),
            'audit_code':digest(Path(__file__)),'audit_common':digest(ROOT/'scripts/audit_miniworld_lora_common.py'),
            **{name:digest(ROOT/'scripts'/name) for name in ('audit_miniworld_fast_residual.py','audit_miniworld_deterministic_residual_evaluation.py','audit_miniworld_prior_bridge_evaluation.py','evaluate_miniworld_lora_speed.py','measure_miniworld_perceptual.py','evaluate_miniworld_expanded.py','audit_miniworld_perceptual4_fast.py','audit_miniworld_compiled_residual_forward.py')}},
        'raw_artifact_sha256':{**raw_hashes,**extra_hashes},'input_artifact_sha256':input_hashes,'prior_artifact_sha256':prior_hashes,
        'runtime_restoration_record':restoration,'compiler_runtime_record':{k:v for k,v in runtime.items() if k.startswith('graphs_')},'decoder_precision_audit_sha256':digest(decoder_dir/'audit.json'),
        'gpu_used':False,'cuda_initialized':False,'test_images_or_predictions_read':False,'overall_passed':False,
        'selection_is_final_test_authorization':False,'full_pipeline_timing_measured':False,
        'limitations':'Compiled latent differences are allowed; no numerical equivalence assumed. Independent saved-pixel metric and route-bootstrap recomputation, not GPU replay. Restored parameter/module/cache, raw-preclamp finite counts and compiler counters remain runtime/source evidence; unclamped tensors and parameter snapshots are not saved.38 synchronized sampler/decode wall records include checked reductions/begin/end; prior/seed/UVE/condition costs excluded and not measured as zero.32 fresh timings follow two saved warmups; historicalFP32 timings are not simultaneous controls. Development-informed selection, LPIPS shared with training, no Gaussian pairing or final-test/generalization claim.'}
    save_json(out/'audit.json',report);print(json.dumps({k:report[k] for k in ('status','checks','elapsed_seconds','metric_max_absolute_error')}),flush=True);return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--metadata-only',action='store_true');a=p.parse_args();audit(a.out,metadata_only=a.metadata_only)
