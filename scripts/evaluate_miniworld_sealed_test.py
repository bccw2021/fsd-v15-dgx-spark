"""One frozen recipe on reserved test64, with all baselines before LoRA.

Requires a separately frozen release and isolated test cache. There is no
checkpoint/parameter selection or training here. All test predictions, inputs,
canonical baseline noise and metrics are saved; success awaits an independent
CPU audit. Original train/dev identities are never replaced by the test index.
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

from miniworld_runtime import ROOT,BASE,VAE,setup,sha256,environment
from miniworld_lora import inject_attention_lora,LoRALinear
from miniworld_compiled_residual_forward import compiled_residual_forward
from miniworld_partitioned_residual_inference import observed_input,build_condition,current_rgb,generate_partitioned_residual
from miniworld_causal_warm_start import encode_observed_static_prior
from miniworld_motion_condition import condition_for_motion
from miniworld_sealed_test_contract import BASELINES,CANDIDATE,MODES,validate_cohort,summarize
from prepare_miniworld_sealed_test_cache import validate_release
from prepare_miniworld_optimize_cache import inventory,load_sample,atomic_json
from evaluate_miniworld_perceptual4_fast import read_fast_reference
from evaluate_miniworld_perceptual4_compiled import (SOURCES as COMPILED_SOURCES,FAST_MODE as DEV_MODE,
    check_forward_calls,warm_combined_guard)
from evaluate_miniworld_residual_perceptual_pilot import activate_candidate
from evaluate_miniworld_lora_ablations import newdev_ids
from evaluate_miniworld_lora_warm_start import prior_contract
from evaluate_miniworld_lora import atomic_npz
from evaluate_miniworld_lora_speed import numerical_comparison
from evaluate_miniworld_expanded import score_prediction,sample_seed,tensor_digest
from evaluate_miniworld_motion import MotionEngine,contact
from diagnose_miniworld_quality import generate as incumbent_generate
from train_miniworld_lora import checkpoint_training_info,assert_days_disjoint
from benchmark_miniworld_fast_residual import load_reference_inputs,COMPILE_SETTINGS
from benchmark_miniworld_decoder_precision import CASES,fresh_vae
from benchmark_miniworld_decoder_rms_compile import fused_rms_silu,unique_graphs,compiler_counters
from benchmark_miniworld_lora_merge import parameter_versions

SOURCES=tuple(dict.fromkeys((*COMPILED_SOURCES,
 'scripts/prepare_miniworld_sealed_test_cache.py','scripts/inspect_miniworld_sealed_test_metadata.py',
 'scripts/miniworld_partitioned_residual_inference.py','scripts/miniworld_sealed_test_contract.py',
 'scripts/evaluate_miniworld_sealed_test.py')))


def cohort_from_readiness(readiness):
    if any(r['eval_partition']!='test' for r in readiness['samples']):
        raise ValueError('Readiness contains an unreserved partition; relabeling is forbidden')
    samples=[{k:r[k] for k in ('sample_id','route','recording_day','split')}|{'partition':r['eval_partition']}
        for r in readiness['samples']]
    validate_cohort(samples)
    return samples


def reference_arrays(directory,row):
    path=directory/row['raw_file']
    if sha256(path)!=row['raw_sha256']:raise ValueError('Reference raw changed')
    with np.load(path,allow_pickle=False) as raw:
        return {k:raw[k].copy() for k in raw.files}


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('data-run','test-run','release','out'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--metadata-only',action='store_true');return p


@torch.no_grad()
def main():
    args=parser().parse_args()
    release=validate_release(args.data_run,args.test_run,args.release)
    recipe=release['recipe'];readiness=release['readiness'];samples_meta=cohort_from_readiness(readiness)
    ids=[r['sample_id'] for r in samples_meta];allowed=set(ids)
    train_inv=inventory(args.data_run,partitions={'dev'})
    dev_ids=newdev_ids(train_inv,json.loads(Path(train_inv['manifest_path']).read_text()))
    reference=read_fast_reference(args.data_run/'residual-perceptual-pilot-evaluation-2304',train_inv,dev_ids)
    candidate=recipe['candidate']
    if (ROOT/candidate['path']).resolve()!=Path(reference['candidate']['path']).resolve() or any(
        candidate[k]!=reference['candidate'][k] for k in ('sha256','step')):raise ValueError('Released candidate changed')
    for name,digest in recipe['source_sha256'].items():
        if sha256(ROOT/name)!=digest:raise ValueError('Frozen recipe source changed: '+name)
    if not set(SOURCES)<=set(recipe['source_sha256']):raise ValueError('Recipe does not bind complete evaluation sources')
    dev_dir=ROOT/recipe['development_evidence']['directory']
    dev_result=json.loads((dev_dir/'results.json').read_text())
    dev_lookup={r['sample_id']:r for r in dev_result['rows'] if r['mode']==DEV_MODE}
    if set(dev_lookup)!=set(dev_ids):raise ValueError('Complete compiled development reference required')
    preview_ids=reference['plan']['preview_ids']
    old=ROOT/'runs/miniworld-motion-20261207';incumbent_path=old/'training/checkpoint-1000.pt'
    incumbent_history=checkpoint_training_info(incumbent_path,sha256(BASE))
    assert_days_disjoint(incumbent_history['training_recording_days'],{s['recording_day'] for s in samples_meta})
    if sha256(incumbent_path)!=readiness['baseline_recipes']['incumbent']['checkpoint']['sha256']:
        raise ValueError('Frozen incumbent differs')
    if args.metadata_only:
        print(json.dumps({'status':'recipe_validated_metadata_only','test_windows':64,
            'test_cache_present':(args.test_run/'cache/index.json').is_file(),
            'cuda_initialized':torch.cuda.is_initialized(),'test_payload_opened':False}),flush=True);return
    test_inv=inventory(args.test_run,partitions={'test'})
    if (test_inv['manifest_sha256']!=train_inv['manifest_sha256'] or
        test_inv['cache_identity_sha256']!=train_inv['cache_identity_sha256'] or
        test_inv['cache_index']['identity']!=train_inv['cache_index']['identity'] or
        set(test_inv['cache_rows'])!=allowed or test_inv['cache_index']['complete_partitions']!=['test']):
        raise ValueError('Isolated exact64 test cache with original frozen encoder identity required')
    if args.out.exists() and any(args.out.iterdir()):raise FileExistsError('Preserve each test evaluation attempt')
    args.out.mkdir(parents=True,exist_ok=True)
    plan={'schema':'miniworld-sealed-test-evaluation-v1','created_utc':datetime.now(timezone.utc).isoformat(),
        'command':shlex.join([sys.executable,*sys.argv]),'release':release['release_info'],'recipe':recipe,
        'samples':samples_meta,'preview_ids':[next(s['sample_id'] for s in samples_meta if s['route']==route)
            for route in sorted({s['route'] for s in samples_meta})],
        'dev_parity_ids':preview_ids,'candidate':reference['candidate'],'training_audit':reference['training_audit'],
        'incumbent':incumbent_history,'original_manifest_sha256':train_inv['manifest_sha256'],
        'original_cache_index_sha256':train_inv['cache_index_sha256'],'test_cache_index_sha256':test_inv['cache_index_sha256'],
        'encoder_identity_sha256':test_inv['cache_identity_sha256'],'metric':reference['metric'],
        'code_sha256':{n:sha256(ROOT/n) for n in SOURCES},'base_sha256':sha256(BASE),'vae_sha256':sha256(VAE),
        'modes':MODES,'metric_frames':list(range(1,9)),'bootstrap_draws':10000,'bootstrap_seed':17,
    'baseline_order':'Every baseline finishes before attention LoRA injection. Same canonical Gaussian for the two stochastic baselines; deterministic candidate/repeat N/A.',
        'candidate_warmups':2,'candidate_dev_parities':4,
        'timing_scope':'Synchronized two-forward residual sampler plus checked streaming VAE2+1 decode. Observed UVE/seed/prior encoders, condition preparation, CPU metrics/conversion/IO excluded.',
        'test_used_for_selection':False,'test_metadata_disclosure':readiness['metadata_access_disclosure'],
        'test_video_holdout_scope':'Video-head route/day holdout. Some dates were used by earlier separate trajectory research; no whole dual-branch generalization claim.',
        'overall_passed':False}
    atomic_json(args.out/'plan.json',plan)
    setup();engine=MotionEngine(train_inv);engine.vae.dtype=torch.float32;engine.scale=.01
    engine.register('motion',incumbent_path,1000,old)
    incumbent={k:v.clone() for k,v in engine.states['motion'].items()}
    if engine.metric_identity!=reference['metric']:raise ValueError('Metric implementation changed')
    rows=[];parities=[];runtime={};input_records=[];stage='baseline_dev_parity';decoder=None
    def save(category,name,**arrays):
        path=args.out/category/(name+'.npz');atomic_npz(path,**arrays)
        return {'file':str(path.relative_to(args.out)),'sha256':sha256(path)}
    def prediction_file(category,name,pred,latent=None):
        arrays={'prediction':pred}
        if latent is not None:arrays['latents']=latent.detach().float().cpu().numpy() if isinstance(latent,torch.Tensor) else latent
        item=save(category,name,**arrays);return {'raw_file':item['file'],'raw_sha256':item['sha256']}
    def baseline(sample,mode,partition,allowed_ids):
        if any(isinstance(m,LoRALinear) for m in engine.model.modules()):raise ValueError('Baseline after LoRA injection')
        source=observed_input(sample,partition=partition,allowed_ids=allowed_ids)
        if mode=='repeat_current':
            frame=current_rgb(sample,partition=partition,allowed_ids=allowed_ids)
            return np.repeat(frame[None].numpy(),9,axis=0),None,{'generation_seconds':0.,'gaussian_noise_used':False}
        if mode=='frozen_base':return engine.generate(source,'static_base',steps=8)
        if mode=='incumbent':
            engine.states['motion']=incumbent;engine.active=None
            pred,latent,timing=incumbent_generate(engine,source,8,1.,.01)
            timing['noise_seed']=sample_seed(source['sample_id'],17)
            return pred,latent,timing
        raise ValueError('Unknown fixed baseline')
    def record(sample,mode,pred,latent,timing,log):
        sid=sample['sample_id'];raw=prediction_file('raw',sid+'__'+mode,pred,latent)
        row={**{k:sample[k] for k in ('sample_id','route','recording_day','partition','split')},
            'mode':mode,**raw,**timing,**score_prediction(engine.metric,pred,sample['rgb'].numpy()),
            'generation_timing_is_current_run':True}
        rows.append(row);log.write(json.dumps(row)+'\n');log.flush()
        atomic_json(args.out/'progress.json',{'stage':stage,'rows':len(rows),'total':256})
        print(json.dumps({'stage':stage,'rows':len(rows),'mode':mode,'sample_id':sid,
            'generation_seconds':row['generation_seconds']}),flush=True)
    try:
        dev_samples={sid:load_sample(args.data_run,train_inv,sid) for sid in preview_ids}
        for sid,sample in dev_samples.items():
            for mode in BASELINES:
                pred,latent,timing=baseline(sample,mode,'dev',set(preview_ids))
                expected=reference_arrays(reference['directory'],reference['all_rows'][sid,mode])
                exact=np.array_equal(pred,expected['prediction'])
                latent_exact=latent is None or np.array_equal(latent.detach().float().cpu().numpy(),expected['latents'])
                row={'sample_id':sid,'mode':mode,'prediction_exact':bool(exact),'latent_exact':bool(latent_exact),
                    'timing':timing,**prediction_file('parity',sid+'__'+mode,pred,latent)}
                parities.append(row);atomic_json(args.out/'parity.json',parities)
                if not exact or not latent_exact:raise ValueError('Original baseline dev parity failed')
        stage='test_inputs';samples={};inputs={}
        for sid in ids:
            sample=load_sample(args.test_run,test_inv,sid);samples[sid]=sample
            source=observed_input(sample,partition='test',allowed_ids=allowed)
            began=time.perf_counter();condition,meta=build_condition(source,partition='test',allowed_ids=allowed)
            torch.cuda.synchronize();condition_seconds=time.perf_counter()-began
            static_condition,static_meta=condition_for_motion(source,rollout_frames=3,units_per_meter=0.,feature_mode='none')
            frame=current_rgb(sample,partition='test',allowed_ids=allowed)
            torch.cuda.synchronize();began=time.perf_counter()
            with torch.autocast('cuda',enabled=False):prior,pmeta=encode_observed_static_prior(engine.vae,frame,device='cuda')
            torch.cuda.synchronize();prior_seconds=time.perf_counter()-began
            contract=prior_contract(prior,source['initial_latent'].cuda())
            noise=torch.randn((1,48,3,16,28),generator=torch.Generator(device='cuda').manual_seed(sample_seed(sid,17)),device='cuda')
            inp=save('inputs',sid,observed_rgb=frame.numpy(),initial_latent=source['initial_latent'].numpy(),
                condition=condition.float().cpu().numpy(),static_condition=static_condition.float().cpu().numpy(),
                prior=prior.float().cpu().numpy(),canonical_noise=noise.cpu().numpy())
            inp.update(sample_id=sid,condition_metadata=meta,prior_metadata=pmeta,prior_contract=contract,
                static_condition_metadata=static_meta,static_condition_sha256=tensor_digest(static_condition),
                condition_sha256=tensor_digest(condition),
                condition_seconds=condition_seconds,prior_encoding_seconds=prior_seconds,
                source_sha256=test_inv['data_rows'][sid]['sha256'],cache_sha256=test_inv['cache_rows'][sid]['sha256'],
                noise_seed=sample_seed(sid,17),noise_sha256=tensor_digest(noise))
            input_records.append(inp);inputs[sid]=(source,condition,prior)
            save('raw',sid+'__truth',truth=sample['rgb'].numpy())
            atomic_json(args.out/'input-files.json',input_records)
        stage='test_baselines'
        with (args.out/'rows.jsonl').open('x') as log:
            for sid in ids:
                for mode in BASELINES:
                    pred,latent,timing=baseline(samples[sid],mode,'test',allowed)
                    if mode!='repeat_current' and timing['noise_sha256']!=input_records[ids.index(sid)]['noise_sha256']:
                        raise ValueError('Baseline canonical noise differs')
                    inp=input_records[ids.index(sid)]
                    if mode=='frozen_base' and timing['condition_sha256']!=inp['static_condition_sha256']:
                        raise ValueError('Frozen baseline actual condition differs')
                    if mode=='incumbent':
                        timing['expected_condition_sha256']=inp['condition_sha256']
                        timing['expected_condition_hash_scope']='Recomputed with original condition_for_motion on identical allowlisted observations; original diagnostic does not export actual tensor hash'
                    record(samples[sid],mode,pred,latent,timing,log)
            stage='candidate_setup';cfg=reference['candidate']['lora_configuration']
            lora=inject_attention_lora(engine.model,rank=cfg['rank'],alpha=cfg['alpha'])
            activate_candidate(engine,lora,reference['state']);model_before=parameter_versions(engine.model.net)
            from miniworld.vae.wan22_vae import Wan2_2_VAE
            decoder,decoder_info=fresh_vae(Wan2_2_VAE,CASES[2],'cuda');decoder_before=parameter_versions(decoder.model)
            dev_inputs={sid:load_reference_inputs(reference,sample) for sid,sample in dev_samples.items()}
            def predict(sid,partition):
                source,c,p=inputs[sid] if partition=='test' else dev_inputs[sid]
                cb=len(compiled['calls'])
                pred,latent,timing=generate_partitioned_residual(engine,source,c.cuda(),p.cuda(),decoder_vae=decoder,
                    partition=partition,allowed_ids=allowed if partition=='test' else set(preview_ids))
                check_forward_calls(compiled['calls'][cb:],steady=stage!='candidate_warmup' or cb>=2)
                timing.update(compiled_call_start=cb,compiled_call_end=len(compiled['calls']),
                    model_forward_compiled=True,rope_cache_v2=False,clone_elision=False)
                return pred,latent,timing
            with torch._dynamo.config.patch(**COMPILE_SETTINGS),fused_rms_silu(decoder.model) as fusion,compiled_residual_forward(engine.model.net) as compiled:
                runtime.update(fusion=fusion,compiled=compiled,warmups=[],graphs_before_warmup=unique_graphs())
                stage='candidate_warmup'
                for index in range(2):
                    gb=unique_graphs()
                    pred,latent,timing=predict(preview_ids[0],'dev')
                    runtime['warmups'].append({'index':index,'sample_id':preview_ids[0],'timing':timing,
                        'graphs_before':gb,'graphs_after':unique_graphs(),
                        **prediction_file('warmup',str(index),pred,latent)})
                    atomic_json(args.out/'runtime.json',runtime)
                    if index==1 and unique_graphs()!=gb:raise ValueError('Second warmup recompiled')
                warmed=unique_graphs();runtime['graphs_after_warmup']=warmed
                runtime['warmup_graph_partition']=warm_combined_guard(runtime['graphs_before_warmup'],warmed,compiled['calls'])
                stage='candidate_dev_parity'
                for sid in preview_ids:
                    gb=unique_graphs()
                    pred,latent,timing=predict(sid,'dev');expected=reference_arrays(dev_dir,dev_lookup[sid])
                    comparison=numerical_comparison(pred,latent,expected['prediction'],expected['latents'])
                    row={'sample_id':sid,'mode':CANDIDATE,**comparison,'timing':timing,
                        **prediction_file('parity',sid+'__'+CANDIDATE,pred,latent)}
                    parities.append(row);atomic_json(args.out/'parity.json',parities)
                    if not comparison['rgb_exact'] or not comparison['latent_exact']:raise ValueError('Partitioned candidate dev parity failed')
                    if unique_graphs()!=warmed or gb!=warmed:raise ValueError('Dev parity recompiled after warmup')
                stage='test_candidate'
                for sid in ids:
                    gb=unique_graphs();cb=len(compiled['calls']);pred,latent,timing=predict(sid,'test')
                    if unique_graphs()!=warmed or gb!=warmed:raise ValueError('Steady test graph changed')
                    timing.update(graphs_before=gb,graphs_after=unique_graphs(),compiled_call_start=cb,
                        compiled_call_end=len(compiled['calls']),input_file_sha256=input_records[ids.index(sid)]['sha256'])
                    record(samples[sid],CANDIDATE,pred,latent,timing,log)
                runtime.update(graphs_after_steady=unique_graphs(),compiler_counters=compiler_counters())
            runtime['original_DiT_parameters_unchanged']=parameter_versions(engine.model.net)==model_before
            runtime['decoder_parameters_unchanged']=parameter_versions(decoder.model)==decoder_before
            runtime['decoder_cache_cleared']=not hasattr(decoder.model,'_stream_scale') and all(v is None for v in decoder.model._feat_map)
            if not all(runtime[k] for k in ('original_DiT_parameters_unchanged','decoder_parameters_unchanged')):
                raise ValueError('Inference mutated selected weights')
            if not runtime['decoder_cache_cleared'] or not compiled['restored'] or not compiled['model_tensors_unchanged']:
                raise ValueError('Compiled inference context or decoder cache not restored')
    except Exception as error:
        atomic_json(args.out/'failure.json',{'stage':stage,'error_type':type(error).__name__,'error':str(error),'rows':len(rows)})
        atomic_json(args.out/'runtime.json',runtime);raise
    atomic_json(args.out/'runtime.json',runtime)
    result=summarize(rows,samples_meta)
    for sid in plan['preview_ids']:
        arrays={}
        for mode in ('truth',*MODES):
            with np.load(args.out/f'raw/{sid}__{mode}.npz',allow_pickle=False) as raw:
                arrays[mode]=raw['truth' if mode=='truth' else 'prediction'].copy()
        contact(args.out/f'{sid}-contact.png',arrays)
    for name,digest in plan['code_sha256'].items():
        if sha256(ROOT/name)!=digest:raise ValueError('Frozen source changed during final evaluation')
    if (sha256(args.data_run/'cache/index.json')!=plan['original_cache_index_sha256'] or
        sha256(args.test_run/'cache/index.json')!=plan['test_cache_index_sha256'] or
        sha256(args.data_run/'data/manifest.json')!=plan['original_manifest_sha256']):raise ValueError('Data identity changed')
    validate_release(args.data_run,args.test_run,args.release)
    result.update(status='complete',plan=plan,rows=rows,runtime=runtime,parities=parities,input_files=input_records,
        environment=environment(),metric=engine.metric_identity,fresh_decoder=decoder_info)
    atomic_json(args.out/'results.json',result);atomic_json(args.out/'progress.json',{'stage':'complete_pending_audit','rows':256,'total':256})
    print(json.dumps({'quality':result['quality_gate'],'speed':result['speed_gate'],'provisional':result['provisional_all_gates_passed']}),flush=True)


if __name__=='__main__':main()
