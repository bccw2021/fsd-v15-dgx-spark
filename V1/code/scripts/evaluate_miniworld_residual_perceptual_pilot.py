"""Fixed dev32 matched LPIPS1/4 pilot evaluation; never opens the sealed test.

Two audited residual2048 continuations each add256 updates. Reuse the same
audited observed seed/UVE/motion/current-only prior, original FP32 VAE and
two-forward deterministic sampler. Four parent parities precede any new
prediction. Historical three baselines plus parent form128 rows;64 new rows
complete192. Historical timings are not fresh concurrent controls.
"""
from __future__ import annotations
import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import sys
import numpy as np
import torch

from miniworld_runtime import ROOT, VAE, setup, sha256, environment
from miniworld_lora import inject_attention_lora
from benchmark_miniworld_fast_residual import SOURCES as REFERENCE_SOURCES, read_reference, load_reference_inputs
from evaluate_miniworld_deterministic_residual import MODE as PARENT_MODE, generate_residual, verify_observations
from evaluate_miniworld_lora_ablations import newdev_ids, require_dev
from evaluate_miniworld_lora_speed import numerical_comparison
from evaluate_miniworld_lora_extension import copy_verified
from evaluate_miniworld_lora import atomic_npz
from evaluate_miniworld_prior_bridge import inside
from evaluate_miniworld_motion import MotionEngine, contact
from evaluate_miniworld_expanded import score_prediction
from prepare_miniworld_optimize_cache import inventory, load_sample, atomic_json
from summarize_miniworld_expanded import route_bootstrap

ARMS=('control','perceptual4')
MODES={arm:'residual2304_'+arm for arm in ARMS}
BASELINES=('repeat_current','frozen_base','incumbent')
HISTORY=(*BASELINES,PARENT_MODE)
METRICS=('lpips','ssim','psnr_db')
SOURCES=tuple(dict.fromkeys((*REFERENCE_SOURCES,
    'scripts/train_miniworld_residual_perceptual_pilot.py',
    'scripts/preflight_miniworld_residual_perceptual_pilot.py',
    'scripts/audit_miniworld_residual_perceptual_pilot_training.py',
    'scripts/evaluate_miniworld_residual_perceptual_pilot.py')))


def read_pilot_reference(directory,inv,ids,*,allow_pending=False):
    """The frozen reader deliberately returns no results key; bind our own read."""
    reference=read_reference(directory,inv,ids,allow_pending=allow_pending)
    if not reference['ready_for_gpu']:return reference
    path=reference['directory']/'results.json'
    expected=reference['identity']['results_json_sha256']
    if sha256(path)!=expected:raise ValueError('Reference results changed before supplemental read')
    results=json.loads(path.read_text())
    if sha256(path)!=expected or results['plan']!=reference['plan']:
        raise ValueError('Reference results changed while reading')
    lookup={(r['sample_id'],r['mode']):r for r in results['rows']}
    if len(lookup)!=len(results['rows']) or any((sid,m) not in lookup for sid in ids for m in HISTORY):
        raise ValueError('Missing/duplicate audited historical baseline or parent rows')
    for sid in ids:
        for mode in HISTORY:
            row=lookup[sid,mode]
            if reference['audit']['raw_artifact_sha256'].get(row['raw_file'])!=row['raw_sha256']:
                raise ValueError('Historical raw row lacks its independent audit binding')
    return {**reference,'results':results}


def validate_pair(candidates,reference):
    if set(candidates)!=set(ARMS):raise ValueError('Need both fixed pilot arms')
    configs=[]
    for arm in ARMS:
        c=candidates[arm]
        if (not c['ready_for_gpu'] or c['config']['arm']!=arm
            or c['config']['warm_start']['sha256']!=reference['candidate']['sha256']
            or c['candidate']['step']!=2304
            or c['candidate']['lora_configuration']!=reference['candidate']['lora_configuration']
            or c['config']['residual']['perceptual_weight']!=(1. if arm=='control' else 4.)):
            raise ValueError('Pilot checkpoint arm, parent, weights or LoRA configuration differs')
        config=copy.deepcopy(c['config'])
        for key in ('arm','loss','pilot_preflight'):config.pop(key)
        config['residual'].pop('perceptual_weight')
        configs.append(config)
    if configs[0]!=configs[1] or candidates['control']['initial_component_sha256']!=candidates['perceptual4']['initial_component_sha256']:
        raise ValueError('Both arms must have identical complete initialization and paired configuration')


def activate_candidate(engine,lora,state):
    """Reload both adapters for every arm switch; never reuse stale motion state."""
    if lora.configuration()!=state['lora_configuration']:
        raise ValueError('Loaded pilot LoRA configuration differs')
    lora.load_state_dict(state['lora'],strict=True)
    engine.states['motion']=state['adapter'];engine.active=None
    engine.activate('motion');engine.model.eval()


def run_parent_parities(ids,verify):
    rows=[]
    for sid in ids:rows.append(verify(sid))
    require_parent_parities(rows,ids)
    return rows


def summarize(rows,samples):
    ids={s['sample_id']:s for s in samples};routes=sorted({s['route'] for s in samples})
    modes=(*HISTORY,*MODES.values());lookup={(r['sample_id'],r['mode']):r for r in rows}
    if len(ids)!=32 or len({s['recording_day'] for s in samples})!=4 or len(routes)!=4 or any(sum(s['route']==r for s in samples)!=8 for r in routes):
        raise ValueError('Require the same four eight-window development routes')
    if len(rows)!=192 or len(lookup)!=192 or set(lookup)!={(sid,m) for sid in ids for m in modes}:
        raise ValueError('Require all128 historical and64 new paired rows')
    for row in rows:
        require_dev(row)
        if any(row[k]!=ids[row['sample_id']][k] for k in ('route','recording_day')):
            raise ValueError('Route or day mismatch')
        if row['evaluated_frame_indices']!=list(range(1,9)) or any(not np.isfinite(row[k]) for k in METRICS):
            raise ValueError('Only eight finite future frame metrics')
        if row['mode'] in MODES.values():
            verify_observations(row,lookup[row['sample_id'],PARENT_MODE])
            if (row['time'],row['model_forward_calls'],row['gaussian_noise_used'],row['teacher_prefix'],row['vae_dtype'])!=(.5,2,False,False,'float32'):
                raise ValueError('Pilot inference differs from parent recipe')
            if any(k in row for k in ('noise_seed','noise_sha256','mixed_initialization_sha256_after_seed_clamp')):
                raise ValueError('No Gaussian claimed for deterministic prediction')
            if (row['sampling_steps'] is not None or row['cfg']!=1.
                or row['generation_timing_is_current_run'] is not True
                or row['input_file_sha256']!=lookup[row['sample_id'],PARENT_MODE]['input_file_sha256']
                or row['prior_file_sha256']!=lookup[row['sample_id'],PARENT_MODE]['prior_file_sha256']):
                raise ValueError('Fresh timing or reused causal input identity differs')
            if any(not np.isfinite(row[k]) or row[k]<=0 for k in ('generation_seconds','model_seconds','decode_seconds')):
                raise ValueError('Missing finite positive measured sampler/decode timing')
        elif row['generation_timing_is_current_run'] is not False:
            raise ValueError('Historical timings cannot be treated as current measurements')
    for arm,mode in MODES.items():
        actual=[row for row in rows if row['mode']==mode]
        if ([row['arm_generation_index'] for row in actual]!=list(range(1,33))
            or [row['first_candidate_call_after_parent_parity'] for row in actual]!=[True]+[False]*31):
            raise ValueError('First-call and generation order metadata differs')
    per_route={m:{r:{k:float(np.mean([x[k] for x in rows if x['mode']==m and x['route']==r]))
        for k in METRICS} for r in routes} for m in modes}
    def compare(a,b):
        return {k:{**route_bootstrap([per_route[a][r][k]-per_route[b][r][k] for r in routes],samples=10000,seed=17),
            'per_route':{r:per_route[a][r][k]-per_route[b][r][k] for r in routes}} for k in METRICS}
    comparisons={m:{b:compare(m,b) for b in HISTORY} for m in MODES.values()}
    gates={m:{b:comparisons[m][b]['lpips']['route_bootstrap_95pct'][1]<0 and
        comparisons[m][b]['ssim']['route_bootstrap_95pct'][0]>0 for b in BASELINES} for m in MODES.values()}
    return {'summary':{m:{k:float(np.mean([per_route[m][r][k] for r in routes])) for k in METRICS} for m in modes},
        'per_route':per_route,'candidate_minus_comparisons':comparisons,
        'perceptual4_minus_control':compare(MODES['perceptual4'],MODES['control']),
        'development_quality_gate':{m:{'baseline_passed':v,'all_three_baselines_passed_on_dev':all(v.values())} for m,v in gates.items()},
        'timing_seconds':{m:{k:{'p50':float(np.median(v:=[r[k] for r in rows if r['mode']==m])),
            'p95':float(np.percentile(v,95)),'max':float(max(v))} for k in ('generation_seconds','model_seconds','decode_seconds')}
            for m in MODES.values()},'overall_passed':False,'test_evaluated':False,
        'selection_is_final_test_authorization':False}


def require_parent_parities(rows,ids):
    if [r['sample_id'] for r in rows]!=list(ids) or len(rows)!=4 or len(set(ids))!=4 or any(not r['rgb_exact'] or not r['latent_exact'] for r in rows):
        raise ValueError('All four original parent RGB and latent parities must pass first')


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('control-run','perceptual4-run','data-run','reference','out'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--metadata-only',action='store_true')
    return p


@torch.inference_mode()
def main():
    args=parser().parse_args();inv=inventory(args.data_run,partitions={'dev'})
    ids=newdev_ids(inv,json.loads(Path(inv['manifest_path']).read_text()))
    reference=read_pilot_reference(args.reference,inv,ids,allow_pending=args.metadata_only)
    from audit_miniworld_residual_perceptual_pilot_training import read_audited_candidate
    candidates={a:read_audited_candidate(getattr(args,a+'_run'),args.data_run,inv,allow_pending=args.metadata_only) for a in ARMS}
    if reference['ready_for_gpu'] and all(c['ready_for_gpu'] for c in candidates.values()):validate_pair(candidates,reference)
    if args.metadata_only:
        print(json.dumps({'ready_for_gpu':reference['ready_for_gpu'] and all(c['ready_for_gpu'] for c in candidates.values()),
            'candidate_status':{a:c['status'] for a,c in candidates.items()},'reference_status':reference['status'],
            'windows':len(ids),'new_predictions':64,'cuda_initialized':torch.cuda.is_initialized(),'test_evaluated':False}),flush=True);return
    if args.out.exists() and any(args.out.iterdir()):raise FileExistsError('Use a new empty evaluation directory')
    validate_pair(candidates,reference)
    args.out.mkdir(parents=True,exist_ok=True)
    plan={'schema':'miniworld-residual-perceptual-pilot-development-v1','created_utc':datetime.now(timezone.utc).isoformat(),
        'command':shlex.join([sys.executable,*sys.argv]),'samples':reference['plan']['samples'],
        'preview_ids':reference['plan']['preview_ids'],'reference':reference['identity'],
        'candidate':{a:c['candidate'] for a,c in candidates.items()},'training_audit':{a:c['training_audit'] for a,c in candidates.items()},
        'initial_component_sha256':candidates['control']['initial_component_sha256'],
        'manifest_sha256':inv['manifest_sha256'],'cache_index_sha256':inv['cache_index_sha256'],
        'code_sha256':{n:sha256(ROOT/n) for n in SOURCES},'arms':ARMS,'modes':MODES,'parent_mode':PARENT_MODE,
        'metric_frames':list(range(1,9)),'bootstrap_draws':10000,'bootstrap_seed':17,
        'new_rows':64,'reused_rows':128,'total_rows':192,'parent_parity_windows':4,
        'cohort':'newdev32','scale':.01,'cfg':1.,'vae_sha256':sha256(VAE),
        'time':.5,'model_forward_calls':2,'gaussian_noise_used':False,'teacher_prefix':False,'vae_dtype':'float32',
        'paired_update_interval':[2048,2304],'timing_scope':'Sampler plus original streaming VAE begin/reset/end; cached causal inputs reused. Encoders/conditions, adapter switch/loading, conversion/I/O and CPU metrics excluded. All32 include each arm first call after parent parity warmup; no candidate-specific warmup, not process-cold. No full-pipeline speed claim.',
        'candidate_warmup_policy':'No arm-specific warmup; all32 timings include first call after four parent parities',
        'arm_order':'Each window alternates control/perceptual4 then perceptual4/control by zero-based window parity',
        'historical_timing_is_current_run':False,'test_evaluated':False,'overall_passed':False,'selection_is_final_test_authorization':False}
    atomic_json(args.out/'plan.json',plan)
    old_lookup={(r['sample_id'],r['mode']):r for r in reference['results']['rows']}
    rows=[];files={}
    for sid in ids:
        for mode in HISTORY:
            row=copy.deepcopy(old_lookup[sid,mode]);row['generation_timing_is_current_run']=False
            row['measurement_origin']='copied_audited_residual_reference'
            row['raw_directory']=str(args.out.resolve());rows.append(row);files[row['raw_file']]=row['raw_sha256']
        name=f'raw/{sid}__truth.npz';files[name]=reference['audit']['raw_artifact_sha256'][name]
    for name,digest in files.items():copy_verified(inside(reference['directory'],name),args.out/name,digest)
    atomic_json(args.out/'historical-files.json',files)
    input_files=[reference['inputs'][sid] for sid in ids]
    prior_encodings=[reference['priors'][sid] for sid in ids]
    for row in (*input_files,*prior_encodings):
        copy_verified(inside(reference['directory'],row['file']),args.out/row['file'],row['sha256'])
    atomic_json(args.out/'input-files.json',input_files)
    atomic_json(args.out/'prior-encodings.json',prior_encodings)
    setup();engine=MotionEngine(inv);engine.vae.dtype=torch.float32
    if engine.metric_identity!=reference['metric'] or sha256(VAE)!=inv['cache_index']['identity']['vae_sha256']:
        raise ValueError('Metric/VAE identity changed')
    if any(p.dtype!=torch.float32 for p in engine.vae.model.parameters()) or any(v.dtype!=torch.float32 for v in engine.vae.scale):
        raise ValueError('Original FP32 VAE only')
    cfg=reference['candidate']['lora_configuration'];lora=inject_attention_lora(engine.model,rank=cfg['rank'],alpha=cfg['alpha'])
    if lora.configuration()!=cfg:raise ValueError('Parent LoRA shape/config differs')
    samples={sid:load_sample(args.data_run,inv,sid) for sid in ids};inputs={}
    for sid in ids:
        source,condition,prior=load_reference_inputs(reference,samples[sid]);inputs[sid]=(source,condition.to('cuda'),prior.to('cuda'))
    activate_candidate(engine,lora,reference['state']);parity=[]
    def verify_parent(sid):
        pred,latent,timing=generate_residual(engine,*inputs[sid]);verify_observations(timing,old_lookup[sid,PARENT_MODE])
        with np.load(args.out/old_lookup[sid,PARENT_MODE]['raw_file'],allow_pickle=False) as raw:
            comparison=numerical_comparison(pred,latent,raw['prediction'],raw['latents'])
        path=args.out/'parity'/f'{sid}.npz';atomic_npz(path,prediction=pred,latents=latent)
        parity.append({'sample_id':sid,**comparison,'timing':timing,'raw_file':str(path.relative_to(args.out)),'raw_sha256':sha256(path)})
        atomic_json(args.out/'parity.json',parity)
        return parity[-1]
    run_parent_parities(plan['preview_ids'],verify_parent)
    call_counts={a:0 for a in ARMS}
    with (args.out/'rows.jsonl').open('x') as log:
        for row in rows:log.write(json.dumps(row)+'\n')
        log.flush()
        for i,sid in enumerate(ids):
            for arm in (ARMS if i%2==0 else ARMS[::-1]):
                c=candidates[arm];activate_candidate(engine,lora,c['state']);source,condition,prior=inputs[sid]
                pred,latent,timing=generate_residual(engine,source,condition,prior);verify_observations(timing,old_lookup[sid,PARENT_MODE])
                call_counts[arm]+=1
                mode=MODES[arm];path=args.out/'raw'/f'{sid}__{mode}.npz';atomic_npz(path,prediction=pred,latents=latent)
                row={**{k:samples[sid][k] for k in ('sample_id','route','recording_day','partition','split')},'mode':mode,'arm':arm,
                    **score_prediction(engine.metric,pred,samples[sid]['rgb'].numpy()),**timing,
                    'candidate_sha256':c['candidate']['sha256'],'raw_file':str(path.relative_to(args.out)),'raw_sha256':sha256(path),
                    'raw_directory':str(args.out.resolve()),'generation_timing_is_current_run':True,
                    'measurement_origin':'fresh_pilot_evaluation','causal_inputs_from_audited_reference':True,
                    'input_file_sha256':reference['inputs'][sid]['sha256'],
                    'prior_file_sha256':reference['priors'][sid]['sha256'],
                    'arm_generation_index':call_counts[arm],
                    'first_candidate_call_after_parent_parity':call_counts[arm]==1}
                rows.append(row);log.write(json.dumps(row)+'\n');log.flush()
                progress={'stage':'evaluating','rows':len(rows),'total':192,'new_completed':len(rows)-128}
                atomic_json(args.out/'progress.json',progress);print(json.dumps({**progress,'arm':arm,'sample_id':sid,'lpips':row['lpips'],'ssim':row['ssim']}),flush=True)
    result=summarize(rows,plan['samples'])
    for sid in plan['preview_ids']:
        with np.load(args.out/f'raw/{sid}__truth.npz',allow_pickle=False) as raw:arrays={'truth':raw['truth'].copy()}
        for mode in ('repeat_current',PARENT_MODE,*MODES.values()):
            with np.load(args.out/f'raw/{sid}__{mode}.npz',allow_pickle=False) as raw:arrays[mode]=raw['prediction'].copy()
        contact(args.out/f'{sid}-contact.png',arrays)
    for name,digest in plan['code_sha256'].items():
        if sha256(ROOT/name)!=digest:raise ValueError('Source changed during evaluation: '+name)
    for c in candidates.values():
        if sha256(c['candidate']['path'])!=c['candidate']['sha256']:raise ValueError('Checkpoint changed')
    for key,path in (('manifest_sha256',Path(inv['manifest_path'])),('cache_index_sha256',Path(args.data_run)/'cache/index.json')):
        if sha256(path)!=plan[key]:raise ValueError('Data identity changed during evaluation')
    for name,digest in reference['identity'].items():
        if name.endswith('_sha256'):
            filename=name.removesuffix('_sha256').replace('_jsonl','.jsonl').replace('_json','.json')
            if sha256(reference['directory']/filename)!=digest:raise ValueError('Reference changed during evaluation')
    result.update(status='complete',plan=plan,rows=rows,parity=parity,metric=engine.metric_identity,environment=environment(),
        source_reference=reference['identity'],historical_artifact_sha256=files,
        input_files=input_files,prior_encodings=prior_encodings,
        input_encoder_timing_origin='Historical input indexes copied for provenance; no current encoder/condition timing measured',
        limitations='Development-informed pilot; both arms trained256 updates from identical2048 state. Comparisons to parent include extra training. All predictions causal; canonical Gaussian N/A. Test remains sealed.')
    atomic_json(args.out/'results.json',result);atomic_json(args.out/'progress.json',{'stage':'complete','rows':192,'new_completed':64,'total':192})
    print(json.dumps({'summary':result['summary'],'gate':result['development_quality_gate']},indent=2),flush=True)


if __name__=='__main__':main()
