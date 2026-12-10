"""Independent CPU pixel/route audit of the192-row LPIPS1/4 pilot matrix.

Reuse audited128 historical rows; rescore64 new outputs (512 future frames).
Verify all four saved parent parities and copied causal inputs/prior bytes.
No GPU or video-model replay, no test payloads and no final-test authorization.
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
from audit_miniworld_deterministic_residual_evaluation import compare_tree,input_hashes,validate_timing
from measure_miniworld_perceptual import load_metric,save_json
from evaluate_miniworld_expanded import score_prediction
from evaluate_miniworld_lora_speed import numerical_comparison
from evaluate_miniworld_lora_ablations import newdev_ids,sample_provenance
from prepare_miniworld_optimize_cache import inventory,load_sample
from evaluate_miniworld_prior_bridge import inside
from evaluate_miniworld_residual_perceptual_pilot import (
    SOURCES as EVAL_SOURCES,read_pilot_reference,validate_pair)
from audit_miniworld_residual_perceptual_pilot_training import read_audited_candidate,compare_arms

ARMS=('control','perceptual4')
MODES={'control':'residual2304_control','perceptual4':'residual2304_perceptual4'}
PARENT='deterministic_residual2048_t0.5'
BASELINES=('repeat_current','frozen_base','incumbent')
HISTORY=(*BASELINES,PARENT)
METRICS=('lpips','ssim','psnr_db')
MARKERS={'raw_directory','measurement_origin','generation_timing_is_current_run'}
REQUIRED=('plan.json','results.json','rows.jsonl','progress.json','parity.json',
    'historical-files.json','input-files.json','prior-encodings.json')


def validate_cached_timing(row,check):
    """No new encoder measurements exist. Zero only pads the old validator API."""
    check(not any(k in row for k in ('condition_seconds','prior_encode_seconds',
        'standalone_inference_seconds_including_prior_encode')),'Cached pilot falsely reports a measured full-pipeline cost')
    validate_timing({**row,'condition_seconds':0.,'prior_encode_seconds':0.,
        'standalone_inference_seconds_including_prior_encode':row['generation_seconds']},check)


def validate_historical(actual,previous,check):
    check({k:v for k,v in actual.items() if k not in MARKERS}==
          {k:v for k,v in previous.items() if k not in MARKERS},'Historical scores/raw/provenance changed')
    check(actual['generation_timing_is_current_run'] is False
        and actual['measurement_origin']=='copied_audited_residual_reference','Historical timing origin differs')


def recompute_summary(rows,samples,check):
    ids=[s['sample_id'] for s in samples];data={s['sample_id']:s for s in samples}
    routes=sorted({s['route'] for s in samples});modes=(*HISTORY,*MODES.values())
    check(len(ids)==len(set(ids))==32 and len(routes)==4 and len({s['recording_day'] for s in samples})==4
        and all(sum(s['route']==r for s in samples)==8 for r in routes),'Wrong32dev/four-route cohort')
    lookup={(r['sample_id'],r['mode']):r for r in rows}
    check(len(rows)==len(lookup)==192 and set(lookup)=={(sid,m) for sid in ids for m in modes},'Incomplete192-row matrix')
    for row in rows:
        check(row['partition']=='dev' and row['split']=='val' and all(row[k]==data[row['sample_id']][k] for k in ('route','recording_day')),'Nondev/mismatched row')
        check(row['evaluated_frame_indices']==list(range(1,9)) and all(np.isfinite(row[k]) for k in METRICS),'Invalid metric frames or values')
    per_route={m:{r:{k:float(np.mean([x[k] for x in rows if x['mode']==m and x['route']==r])) for k in METRICS} for r in routes} for m in modes}
    draws=np.random.default_rng(17).integers(0,4,(10000,4))
    def compare(a,b):
        result={}
        for metric in METRICS:
            delta=np.array([per_route[a][r][metric]-per_route[b][r][metric] for r in routes])
            result[metric]={'route_equal_mean':float(delta.mean()),
                'route_bootstrap_95pct':np.quantile(delta[draws].mean(1),[.025,.975]).tolist(),
                'routes':4,'bootstrap_replicates':10000,'bootstrap_seed':17,'resampling_unit':'complete route mean',
                'estimator':'equal weight per route','positive_routes':int((delta>0).sum()),
                'negative_routes':int((delta<0).sum()),'zero_routes':int((delta==0).sum()),'per_route':dict(zip(routes,delta.tolist()))}
        return result
    comparisons={m:{b:compare(m,b) for b in HISTORY} for m in MODES.values()}
    gates={m:{b:comparisons[m][b]['lpips']['route_bootstrap_95pct'][1]<0
        and comparisons[m][b]['ssim']['route_bootstrap_95pct'][0]>0 for b in BASELINES} for m in MODES.values()}
    timings={m:{k:{'p50':float(np.median(v:=[r[k] for r in rows if r['mode']==m])),
        'p95':float(np.percentile(v,95)),'max':float(max(v))} for k in ('generation_seconds','model_seconds','decode_seconds')} for m in MODES.values()}
    return {'summary':{m:{k:float(np.mean([per_route[m][r][k] for r in routes])) for k in METRICS} for m in modes},
        'per_route':per_route,'candidate_minus_comparisons':comparisons,
        'perceptual4_minus_control':compare(MODES['perceptual4'],MODES['control']),
        'development_quality_gate':{m:{'baseline_passed':v,'all_three_baselines_passed_on_dev':all(v.values())} for m,v in gates.items()},
        'timing_seconds':timings}


def audit(out,*,metadata_only=False):
    began=time.monotonic();out=resolve(out).resolve();check=Checks()
    missing=[n for n in REQUIRED if not (out/n).is_file()]
    if metadata_only:
        value={'status':'pending_evaluation' if missing else 'ready_for_cpu_audit','missing':missing,
            'cuda_initialized':torch.cuda.is_initialized(),'audit_passed':False}
        print(json.dumps(value),flush=True);return value
    if missing:raise FileNotFoundError('Completed pilot evaluation required: '+str(missing))
    if (out/'audit.json').exists():raise FileExistsError('Preserve existing audit')
    plan=json.loads((out/'plan.json').read_text());result=json.loads((out/'results.json').read_text())
    rows=[json.loads(x) for x in (out/'rows.jsonl').read_text().splitlines() if x.strip()]
    check(result['status']=='complete' and result['plan']==plan and result['rows']==rows,'Plan/log/results disagree')
    check(json.loads((out/'progress.json').read_text())=={'stage':'complete','rows':192,'new_completed':64,'total':192},'Incomplete progress')
    check((plan['schema'],plan['cohort'],plan['arms'],plan['modes'],plan['parent_mode'],
        plan['metric_frames'],plan['bootstrap_draws'],plan['bootstrap_seed'],plan['new_rows'],plan['reused_rows'],plan['total_rows'])==(
        'miniworld-residual-perceptual-pilot-development-v1','newdev32',list(ARMS),MODES,PARENT,list(range(1,9)),10000,17,64,128,192),'Pilot plan differs')
    check((plan['time'],plan['model_forward_calls'],plan['gaussian_noise_used'],plan['teacher_prefix'],plan['vae_dtype'],plan['scale'],plan['cfg'],plan['paired_update_interval'])==
        (.5,2,False,False,'float32',.01,1.,[2048,2304]),'Pilot deterministic inference or update interval differs')
    for value in (plan,result):
        check(all(value[k] is False for k in ('overall_passed','test_evaluated','selection_is_final_test_authorization')),'Development overclaims final approval')
    check(set(plan['code_sha256'])==set(EVAL_SOURCES),'Evaluation source inventory differs');code_hashes(plan['code_sha256'],check)
    data_run=resolve(plan['reference']['directory']).parent;inv=inventory(data_run,partitions={'dev'})
    ids=newdev_ids(inv,json.loads(Path(inv['manifest_path']).read_text()))
    from miniworld_runtime import VAE
    check(plan['vae_sha256']==inv['cache_index']['identity']['vae_sha256']==digest(VAE),'Original VAE weights changed')
    check(plan['manifest_sha256']==inv['manifest_sha256'] and plan['cache_index_sha256']==inv['cache_index_sha256'],'Data/cache changed')
    reference=read_pilot_reference(resolve(plan['reference']['directory']),inv,ids)
    check(plan['reference']==result['source_reference']==reference['identity'] and plan['samples']==reference['plan']['samples'],'Audited parent reference changed')
    candidates={a:read_audited_candidate(resolve(plan['candidate'][a]['path']).parent.parent,data_run,inv) for a in ARMS}
    validate_pair(candidates,reference);paired=compare_arms(candidates['control'],candidates['perceptual4'],check)
    for arm,c in candidates.items():
        check(plan['candidate'][arm]==c['candidate'] and plan['training_audit'][arm]==c['training_audit'],'Candidate/checkpoint/training audit changed')
        check(plan['initial_component_sha256']==c['initial_component_sha256'],'Pilot initial Adam/RNG differs')
    old_lookup={(r['sample_id'],r['mode']):r for r in reference['results']['rows']}
    expected_order=[(sid,m) for sid in ids for m in HISTORY]
    expected_order += [(sid,MODES[a]) for i,sid in enumerate(ids) for a in (ARMS if i%2==0 else ARMS[::-1])]
    check([(r['sample_id'],r['mode']) for r in rows]==expected_order,'Historical/new interleaved row order differs')
    lookup={(r['sample_id'],r['mode']):r for r in rows};raw_hashes={};files={}
    for sid in ids:
        for mode in HISTORY:
            row,old=lookup[sid,mode],old_lookup[sid,mode];validate_historical(row,old,check)
            files[row['raw_file']]=row['raw_sha256']
        name=f'raw/{sid}__truth.npz';files[name]=reference['audit']['raw_artifact_sha256'][name]
    check(files==result['historical_artifact_sha256']==json.loads((out/'historical-files.json').read_text()),'Copied-file index changed')
    for name,value in files.items():
        check(digest(inside(out,name))==digest(inside(reference['directory'],name))==value,'Historical raw bytes differ');raw_hashes[name]=value
    inputs=json.loads((out/'input-files.json').read_text());priors=json.loads((out/'prior-encodings.json').read_text())
    check(inputs==result['input_files']==[reference['inputs'][sid] for sid in ids]
        and priors==result['prior_encodings']==[reference['priors'][sid] for sid in ids],'Copied input/prior indexes changed')
    input_artifacts={};prior_artifacts={}
    for index,target in ((inputs,input_artifacts),(priors,prior_artifacts)):
        for row in index:
            name=row['file'];value=row['sha256']
            check(digest(inside(out,name))==digest(inside(reference['directory'],name))==value,'Actual observation/prior bytes differ');target[name]=value
    parity=json.loads((out/'parity.json').read_text())
    check(parity==result['parity'] and [r['sample_id'] for r in parity]==plan['preview_ids']==reference['plan']['preview_ids']
        and len(parity)==len(set(plan['preview_ids']))==4,'Missing/flexible parent parity set')
    parity_hashes={}
    for row in parity:
        sid=row['sample_id'];raw=read_npz(inside(out,row['raw_file']));old=read_npz(inside(out,old_lookup[sid,PARENT]['raw_file']))
        check(digest(inside(out,row['raw_file']))==row['raw_sha256'],'Parent parity bytes changed')
        comparison=numerical_comparison(raw['prediction'],raw['latents'],old['prediction'],old['latents'])
        compare_tree({k:row[k] for k in comparison},comparison,check)
        check(comparison['rgb_exact'] and comparison['latent_exact'],'Saved parent parity not bitexact')
        validate_cached_timing(row['timing'],check);parity_hashes[row['raw_file']]=row['raw_sha256']
    torch.set_num_threads(2);metric,identity=load_metric(ROOT/'.deps/miniworld')
    check(identity==result['metric']==reference['metric'],'Metric weights/implementation identity differs')
    errors={k:0. for k in METRICS};rescored=[];counts={a:0 for a in ARMS}
    for i,sid in enumerate(ids):
        sample=load_sample(data_run,inv,sid)
        check(sample['partition']=='dev' and sample_provenance(sample,inv)==plan['samples'][i],'Actual sample/provenance differs')
        actual=read_npz(inside(out,reference['inputs'][sid]['file']));p=read_npz(inside(out,reference['priors'][sid]['file']))
        check(set(actual)=={'condition','initial_latent','observed_rgb'} and set(p)=={'static_prior'},'Future/noise fields in observations')
        prior=p['static_prior'];condition=actual['condition'];seed=actual['initial_latent']
        check(condition.shape==(1,3,1105,16,28) and seed.shape==(1,48,1,16,28) and prior.shape==(1,48,3,16,28)
            and all(x.dtype==np.float32 and np.isfinite(x).all() for x in (condition,seed,prior)),'Invalid actual input/P')
        check(np.array_equal(actual['observed_rgb'],sample['rgb'][0].numpy()) and np.array_equal(seed,sample['initial_latent'].numpy()),'Independent observed seed/RGB changed')
        latest=sample['uve_features'][-1:].numpy()[None]
        check(np.array_equal(condition[:,:,720:1104],np.repeat(latest,3,axis=1)) and np.all(condition[:,:,1104:]==1),'Latest UVE/validity differs')
        hashes=input_hashes(actual,prior);truth=read_npz(out/f'raw/{sid}__truth.npz')['truth']
        check(np.array_equal(truth,sample['rgb'].numpy()),'Scoring truth differs')
        for arm in (ARMS if i%2==0 else ARMS[::-1]):
            counts[arm]+=1;row=lookup[sid,MODES[arm]]
            check(row['arm']==arm and row['candidate_sha256']==plan['candidate'][arm]['sha256'],'Wrong candidate for row')
            check(row['measurement_origin']=='fresh_pilot_evaluation' and row['generation_timing_is_current_run'] is True
                and row['causal_inputs_from_audited_reference'] is True,'Fresh output/timing origin differs')
            check(row['arm_generation_index']==counts[arm] and row['first_candidate_call_after_parent_parity']==(counts[arm]==1),'First-call metadata changed')
            check((row['prediction_kind'],row['time'],row['current_slot'],row['model_forward_calls'],row['generated_prefix_latents'],row['sampling_steps'],row['cfg'],row['vae_dtype'])==
                ('deterministic_static_prior_residual',.5,2,2,1,None,1.,'float32'),'Inference recipe differs')
            check(row['generated_prefix_detached'] is True and row['teacher_prefix'] is False and row['gaussian_noise_used'] is False
                and not any(k in row for k in ('noise_seed','noise_sha256')),'Generated prefix or no-Gaussian contract differs')
            check(all(row[k]==v==old_lookup[sid,PARENT][k] for k,v in hashes.items())
                and row['input_file_sha256']==reference['inputs'][sid]['sha256']
                and row['prior_file_sha256']==reference['priors'][sid]['sha256'],'Actual condition/seed/prior hash differs')
            validate_cached_timing(row,check)
            path=inside(out,row['raw_file']);raw=read_npz(path)
            check(digest(path)==row['raw_sha256'] and set(raw)=={'prediction','latents'},'New output raw changed')
            check(raw['prediction'].shape==(9,256,448,3) and raw['prediction'].dtype==np.uint8
                and raw['latents'].shape==prior.shape and raw['latents'].dtype==np.float32
                and np.isfinite(raw['latents']).all() and np.array_equal(raw['latents'][:,:,:1],seed),'Output shape/finite/seed differs')
            scores=score_prediction(metric,raw['prediction'],truth)
            check(scores['evaluated_frame_indices']==row['evaluated_frame_indices']==list(range(1,9)),'Observed frame entered score')
            for name in METRICS:
                error=max(abs(scores[name]-row[name]),float(np.max(np.abs(np.asarray(scores[name+'_per_frame'])-row[name+'_per_frame']))))
                errors[name]=max(errors[name],error);check(error<=(2e-6 if name=='lpips' else 1e-10),'Pixel metric differs')
            rescored.append({**row,**scores});raw_hashes[row['raw_file']]=row['raw_sha256']
        if (i+1)%4==0:print(json.dumps({'windows':i+1,'rescored':len(rescored),'max_metric_error':errors}),flush=True)
    recomputed=recompute_summary([*rows[:128],*rescored],plan['samples'],check)
    for key,value in recomputed.items():compare_tree(value,result[key],check)
    check(not torch.cuda.is_initialized(),'CPU audit initialized CUDA')
    report={'schema':'miniworld-residual-perceptual-pilot-development-audit-v1','status':'passed','checks':check.count,
        'completed_utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.monotonic()-began,
        'rows':192,'windows':32,'copied_rows_exact':128,'copied_raw_files_exact':160,'new_metric_rows_recomputed':64,
        'future_frames_recomputed':512,'saved_parent_parities_bitexact':4,'actual_input_files_verified':32,'actual_prior_files_verified':32,
        'metric_max_absolute_error':errors,'paired_training_verified':paired,
        'training_audit_binding':{a:c['training_audit'] for a,c in candidates.items()},'reference_binding':reference['identity'],
        'recomputed':recomputed,'source_sha256':{**{n:digest(out/n) for n in REQUIRED},
            'manifest':inv['manifest_sha256'],'cache_index':inv['cache_index_sha256'],
            'audit_code':digest(Path(__file__)),'audit_common':digest(ROOT/'scripts/audit_miniworld_lora_common.py'),
            'old_timing_and_hash_helper':digest(ROOT/'scripts/audit_miniworld_deterministic_residual_evaluation.py')},
        'raw_artifact_sha256':raw_hashes,'parity_artifact_sha256':parity_hashes,
        'input_artifact_sha256':input_artifacts,'prior_artifact_sha256':prior_artifacts,
        'gpu_used':False,'cuda_initialized':False,'test_images_or_predictions_read':False,'overall_passed':False,
        'limitations':'Saved-tensor/source/record audit, no DiT or VAE regeneration. Four parent parities and no-candidate-before-gate are bound source evidence plus saved exact pixels. Historical128 scores/timing reused from independent audit. New generation timings include first call per arm after parent warmup; no arm-specific warmup, not process-cold. Cached prior/condition costs excluded and never claimed as zero measured full-pipeline cost. LPIPS-Squeeze is shared training/evaluation supervision; development tuning is not independent test success. No Gaussian pairing or original-flow equivalence.'}
    save_json(out/'audit.json',report);print(json.dumps({k:report[k] for k in ('status','checks','elapsed_seconds','metric_max_absolute_error')}),flush=True);return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--metadata-only',action='store_true');args=parser.parse_args();audit(args.out,metadata_only=args.metadata_only)
