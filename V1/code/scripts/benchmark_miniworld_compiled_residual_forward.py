"""Bounded selected2304 DiT-only compile diagnostic on four fixed dev windows.

No decoder, RGB quality, test payload or end-to-end speed claim. Original eager
rollout must match audited FP32-reference latents exactly. Compiled differences
are measured rather than assumed absent; any adoption needs full dev32 quality.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from datetime import datetime,timezone
import json
from pathlib import Path
import shlex
import sys
import time
import numpy as np
import torch

from miniworld_runtime import ROOT,setup,load_model,sha256,environment
from miniworld_conditioned import inject_uve_conditioner
from miniworld_lora import inject_attention_lora
import miniworld_deterministic_residual as residual
from miniworld_compiled_residual_forward import compiled_residual_forward
from evaluate_miniworld_perceptual4_fast import SOURCES as REFERENCE_SOURCES,read_fast_reference
from benchmark_miniworld_fast_residual import load_reference_inputs
from benchmark_miniworld_decoder_rms_compile import unique_graphs,compiler_counters
from benchmark_miniworld_lora_merge import parameter_versions
from evaluate_miniworld_deterministic_residual import rollout_observed,input_hashes,verify_observations
from evaluate_miniworld_lora_ablations import newdev_ids
from evaluate_miniworld_lora_extension import copy_verified
from evaluate_miniworld_lora import atomic_npz
from prepare_miniworld_optimize_cache import inventory,load_sample,atomic_json

ARMS=('eager','compiled')
SOURCES=tuple(dict.fromkeys((*REFERENCE_SOURCES,'scripts/miniworld_compiled_residual_forward.py',
    'scripts/benchmark_miniworld_compiled_residual_forward.py')))


def schedule(ids):
    if len(ids)!=len(set(ids)) or len(ids)!=4:raise ValueError('Four fixed windows required')
    return [{'sample_id':sid,'window_index':i,'repetition':r,'arm':a,'order_in_pair':j}
        for i,sid in enumerate(ids) for r in range(3)
        for j,a in enumerate(ARMS if (i+r)%2==0 else ARMS[::-1])]


def latent_difference(actual,expected):
    if actual.shape!=expected.shape or actual.dtype!=np.float32 or expected.dtype!=np.float32:
        raise ValueError('Original FP32 latent shape/dtype required')
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():raise ValueError('Nonfinite latent')
    d=np.abs(actual.astype(np.float64)-expected.astype(np.float64))
    return {'latent_exact':bool(np.array_equal(actual,expected)),'latent_max_abs':float(d.max()),
        'latent_mean_abs':float(d.mean()),'latent_max_abs_per_frame':[float(d[:,:,i].max()) for i in range(d.shape[2])]}


@contextmanager
def forward_binding(function):
    before=residual.forward_causal_prefix
    try:
        residual.forward_causal_prefix=function
        yield
    finally:residual.forward_causal_prefix=before


def summarize(rows,ids):
    expected=schedule(ids)
    if len(rows)!=24 or any(any(row[k]!=e[k] for k in e) for row,e in zip(rows,expected)):
        raise ValueError('Complete fixed interleaved schedule required')
    if any(not np.isfinite(r['model_wall_seconds']) or r['model_wall_seconds']<=0 for r in rows):
        raise ValueError('Finite positive synchronized timings required')
    result={a:{'p50_model_s':float(np.median(v:=[r['model_wall_seconds'] for r in rows if r['arm']==a])),
        'p95_model_s':float(np.percentile(v,95)),'max_model_s':float(max(v))} for a in ARMS}
    lookup={(r['sample_id'],r['repetition'],r['arm']):r for r in rows}
    d=[lookup[s,r,'compiled']['model_wall_seconds']-lookup[s,r,'eager']['model_wall_seconds'] for s in ids for r in range(3)]
    result['paired_compiled_minus_eager_s']={'median':float(np.median(d)),'min':min(d),'max':max(d),'count':12}
    return result


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('pilot-reference','data-run','out'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--metadata-only',action='store_true');args=p.parse_args()
    inv=inventory(args.data_run,partitions={'dev'});ids=newdev_ids(inv,json.loads(Path(inv['manifest_path']).read_text()))
    reference=read_fast_reference(args.pilot_reference,inv,ids,allow_pending=args.metadata_only)
    if args.metadata_only:
        print(json.dumps({'ready_for_gpu':reference['ready_for_gpu'],'cuda_initialized':torch.cuda.is_initialized(),
            'candidate_step':2304,'windows':4,'measured_rollouts':24,'test_evaluated':False}),flush=True);return
    selected=reference['plan']['preview_ids'];ordered=schedule(selected)
    if args.out.exists() and any(args.out.iterdir()):raise FileExistsError('Use a new empty directory')
    args.out.mkdir(parents=True,exist_ok=True)
    plan={'schema':'miniworld-compiled-residual-forward-benchmark-v1','created_utc':datetime.now(timezone.utc).isoformat(),
        'command':shlex.join([sys.executable,*sys.argv]),'candidate':reference['candidate'],'training_audit':reference['training_audit'],
        'reference':reference['identity'],'preview_ids':selected,'schedule':ordered,'warmups_per_arm':2,
        'code_sha256':{n:sha256(ROOT/n) for n in SOURCES},'manifest_sha256':inv['manifest_sha256'],'cache_index_sha256':inv['cache_index_sha256'],
        'compiler':{'backend':'inductor','fullgraph':True,'dynamic':False,'suppress_errors':False,
            'recompile_limit':64,'accumulated_recompile_limit':256},
        'fixed_recipe':{'time':.5,'model_forward_calls':2,'gaussian_noise_used':False,'teacher_prefix':False,'LoRA_merged':False,'rope_cache':False},
        'timing_scope':'Synchronized wall for complete original residual rollout, including causal tensor validation and both original velocity/generated finite checks. Cached UVE/seed/prior/condition, CPU conversion/hash, loading, I/O excluded. No VAE or RGB quality measurement.',
        'cold_scope':'Two saved warmups per arm after four eager-reference parity calls; first compiled warmup includes both shape compilations. Setup and warmup separately recorded; not process cold.',
        'numeric_policy':'Eager must match selected2304 audited latents exactly. Compiled must be finite with unchanged observed seed; all differences saved. No quality-equivalence claim from small latent error.',
        'overall_passed':False,'test_evaluated':False,'quality_gate_passed':False,'whole_pipeline_speed_verified':False}
    atomic_json(args.out/'plan.json',plan)
    setup();model,model_info=load_model(3,256,448,checkpointing=False)
    uve=inject_uve_conditioner(model);lora=inject_attention_lora(model,rank=8,alpha=8.)
    if lora.configuration()!=reference['state']['lora_configuration']:raise ValueError('LoRA structure changed')
    uve.load_state_dict(reference['state']['adapter'],strict=True);lora.load_state_dict(reference['state']['lora'],strict=True);model.eval()
    inputs={};expected={};bindings={}
    for sid in selected:
        sample=load_sample(args.data_run,inv,sid);source,c,prior=load_reference_inputs(reference,sample)
        source=dict(source);source['initial_latent']=source['initial_latent'].to('cuda')
        inputs[sid]=(source,c.to('cuda'),prior.to('cuda'))
        binding={'input':reference['inputs'][sid],'prior':reference['priors'][sid],'reference_raw':reference['lookup'][sid]['raw_file'],
            'reference_raw_sha256':reference['lookup'][sid]['raw_sha256']};bindings[sid]=binding
        for entry in (binding['input'],binding['prior']):
            copy_verified(reference['directory']/entry['file'],args.out/entry['file'],entry['sha256'])
        with np.load(reference['directory']/binding['reference_raw'],allow_pickle=False) as raw:expected[sid]=raw['latents'].copy()
    atomic_json(args.out/'input-bindings.json',bindings)
    versions=parameter_versions(model.net);original=residual.forward_causal_prefix
    parities=[];rows=[];runtime={'warmups':[]};failure=None;stage='eager_parity'
    def generate(sid,category,name):
        source,condition,prior=inputs[sid]
        before=input_hashes(source['initial_latent'],condition,prior);verify_observations(before,reference['lookup'][sid])
        torch.cuda.synchronize();began=time.perf_counter()
        with torch.inference_mode():latents,diagnostics=rollout_observed(model.net,source,condition,prior)
        torch.cuda.synchronize();elapsed=time.perf_counter()-began
        if input_hashes(source['initial_latent'],condition,prior)!=before:raise ValueError('Causal inputs changed')
        array=latents.float().cpu().numpy().copy()
        if not np.array_equal(array[:,:,:1],expected[sid][:,:,:1]):raise ValueError('Observed seed changed')
        comparison=latent_difference(array,expected[sid]);path=args.out/category/(name+'.npz')
        atomic_npz(path,latents=array)
        return {'sample_id':sid,**diagnostics,**before,**comparison,'model_wall_seconds':elapsed,
            'raw_file':str(path.relative_to(args.out)),'raw_sha256':sha256(path)}
    try:
        for sid in selected:
            row=generate(sid,'parity',sid);parities.append(row);atomic_json(args.out/'parity.json',parities)
            if not row['latent_exact']:raise ValueError('Eager selected2304 latent parity failed')
        stage='compile_context'
        with compiled_residual_forward(model.net) as compiled:
            runtime['compiled']=compiled;wrapper=residual.forward_causal_prefix;start_graphs=unique_graphs()
            stage='warmup'
            for arm in ARMS:
                for index in range(2):
                    with forward_binding(original if arm=='eager' else wrapper):row=generate(selected[0],'warmup',f'{arm}__{index}')
                    row.update(arm=arm,index=index);runtime['warmups'].append(row);atomic_json(args.out/'runtime.json',runtime)
            warmed=unique_graphs();runtime.update(graphs_before_warmup=start_graphs,graphs_after_warmup=warmed,
                compiler_counters_after_warmup=compiler_counters())
            if warmed<=start_graphs:raise ValueError('No real compiled graph captured')
            stage='steady'
            with (args.out/'rows.jsonl').open('x') as log:
                for item in ordered:
                    if unique_graphs()!=warmed:raise ValueError('Steady graph count changed before forward')
                    with forward_binding(original if item['arm']=='eager' else wrapper):
                        row=generate(item['sample_id'],'raw',f"{item['sample_id']}__{item['arm']}__{item['repetition']}")
                    row.update(item);row.update(graphs_before=warmed,graphs_after=unique_graphs())
                    rows.append(row);log.write(json.dumps(row)+'\n');log.flush()
                    atomic_json(args.out/'progress.json',{'stage':stage,'completed':len(rows),'total':24})
                    if row['graphs_after']!=warmed:raise ValueError('Compilation contaminated steady timing')
                    print(json.dumps({k:row[k] for k in ('sample_id','arm','repetition','model_wall_seconds','latent_max_abs')}),flush=True)
            runtime['graphs_after_steady']=unique_graphs();runtime['compiler_counters_after_steady']=compiler_counters()
    except Exception as error:
        failure={'stage':stage,'exception_type':type(error).__name__,'message':str(error)}
    finally:
        restored=residual.forward_causal_prefix is original;unchanged=parameter_versions(model.net)==versions
        runtime.update(forward_binding_restored=restored,model_parameters_unchanged=unchanged)
        atomic_json(args.out/'runtime.json',runtime)
    if not restored or not unchanged:failure=failure or {'stage':'restoration','message':'Original binding/parameter identity changed'}
    repeats=[]
    if failure is None:
        for sid in selected:
            for arm in ARMS:
                group=[r for r in rows if r['sample_id']==sid and r['arm']==arm];arrays=[]
                for row in group:
                    with np.load(args.out/row['raw_file'],allow_pickle=False) as raw:arrays.append(raw['latents'].copy())
                repeats.append({'sample_id':sid,'arm':arm,'all_three_exact':all(np.array_equal(arrays[0],a) for a in arrays[1:])})
        if not all(r['all_three_exact'] for r in repeats):failure={'stage':'repeatability','message':'Within-arm repeated outputs differ'}
    for name,value in plan['code_sha256'].items():
        if sha256(ROOT/name)!=value:failure=failure or {'stage':'source_binding','message':name+' changed'}
    result={'status':'failed' if failure else 'complete','plan':plan,'failure':failure,'rows':rows,'parity':parities,'runtime':runtime,
        'summary':summarize(rows,selected) if failure is None else {},'repeatability':repeats,'model_info':model_info,'environment':environment(),
        'overall_passed':False,'test_evaluated':False,'quality_gate_passed':False,'whole_pipeline_speed_verified':False}
    atomic_json(args.out/'results.json',result);atomic_json(args.out/'progress.json',{'stage':result['status'],'completed':len(rows),'total':24})
    print(json.dumps({'status':result['status'],'summary':result['summary'],'failure':failure}),flush=True)
    if failure:raise SystemExit(1)


if __name__=='__main__':main()
