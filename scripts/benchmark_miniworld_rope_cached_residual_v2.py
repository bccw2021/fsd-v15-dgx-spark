"""Contingent four-preview GPU schedule benchmark; no training or quality gate.

One fresh BF16/channels-last VAE and one29-pair RMS fusion context serve both
serial and same-precision lazy-context table-reuse arms. LoRA stays unmerged. Four original FP32
parities and four serial BF16 latent parities precede all24 measured outputs.
Every warmup/parity/repetition is saved, including unsuccessful comparisons.
Metadata-only mode never initializes CUDA or opens sample cache payloads.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import sys
import time

import numpy as np
import torch

from miniworld_runtime import ROOT, VAE, setup, sha256, environment
from miniworld_lora import inject_attention_lora
from benchmark_miniworld_lora_merge import parameter_versions
from benchmark_miniworld_fast_residual import (SOURCES as REFERENCE_SOURCES, COMPILE_SETTINGS,
    read_reference, load_reference_inputs, module_identity)
from benchmark_miniworld_decoder_precision import CASES, fresh_vae
from benchmark_miniworld_decoder_rms_compile import fused_rms_silu, unique_graphs, compiler_counters
from miniworld_fast_residual_decoder import generate_fast_residual
from miniworld_rope_cache_v2 import cached_two_frame_rope
from contextlib import contextmanager
from evaluate_miniworld_deterministic_residual import generate_residual, verify_observations
from evaluate_miniworld_lora_ablations import newdev_ids
from evaluate_miniworld_lora_speed import numerical_comparison
from evaluate_miniworld_lora import atomic_npz
from evaluate_miniworld_motion import MotionEngine
from evaluate_miniworld_prior_bridge import inside
from prepare_miniworld_optimize_cache import inventory, load_sample, atomic_json

ARMS = ("serial_bf16", "rope_cache_bf16")
REPETITIONS = 3
SOURCES = tuple(dict.fromkeys((*REFERENCE_SOURCES,
    "scripts/miniworld_rope_cache_v2.py", "scripts/benchmark_miniworld_rope_cached_residual_v2.py")))


class BenchmarkFailure(RuntimeError):
    def __init__(self, status, message):
        super().__init__(message); self.status=status


def interleaved_schedule(selected):
    if len(selected)!=4 or len(set(selected))!=4:
        raise ValueError("Four distinct fixed reference previews required")
    return [{"sample_id":sid, "window_index":i, "repetition":r, "arm":arm, "order_in_pair":j}
            for i,sid in enumerate(selected) for r in range(REPETITIONS)
            for j,arm in enumerate(ARMS if (i+r)%2==0 else ARMS[::-1])]


def require_four_parities(rows, selected, *, rgb_required):
    if ([r["sample_id"] for r in rows]!=list(selected) or len(rows)!=4 or len(set(selected))!=4
            or any(r["latent_exact"] is not True or (rgb_required and r["rgb_exact"] is not True) for r in rows)):
        raise BenchmarkFailure("failed_parity", "Four ordered exact prerequisite parities required")


def require_steady_graphs(warm_graphs, before, after):
    if warm_graphs<1 or before!=warm_graphs or after!=warm_graphs:
        raise BenchmarkFailure("failed_compilation", "New compilation contaminated a post-warmup call")


def repeat_report(rows, load_raw):
    """Independently reopen all24 saved outputs to check pairs and repeats."""
    lookup={(r['sample_id'],r['repetition'],r['arm']):r for r in rows}
    ids=list(dict.fromkeys(r['sample_id'] for r in rows))
    if len(ids)!=4 or len(rows)!=24 or len(lookup)!=24 or set(lookup)!={(sid,r,a) for sid in ids for r in range(3) for a in ARMS}:
        raise ValueError("All24 distinct saved measured outputs are required")
    outputs={key:load_raw(row) for key,row in lookup.items()}; pairs=[]; repeats=[]
    for sid in ids:
        for r in range(3):
            comparison=numerical_comparison(*outputs[sid,r,'rope_cache_bf16'],*outputs[sid,r,'serial_bf16'])
            pairs.append({'sample_id':sid,'repetition':r,**comparison})
        for arm in ARMS:
            for r in (1,2):
                comparison=numerical_comparison(*outputs[sid,r,arm],*outputs[sid,0,arm])
                repeats.append({'sample_id':sid,'arm':arm,'repetition':r,'reference_repetition':0,**comparison})
    return {'pairs':pairs,'repetitions':repeats,
            'all_pairs_exact':all(r['rgb_exact'] and r['latent_exact'] for r in pairs),
            'all_repetitions_exact':all(r['rgb_exact'] and r['latent_exact'] for r in repeats)}


def timing_summary(rows):
    result={}
    for arm in ARMS:
        values=np.asarray([r['timing']['generation_seconds'] for r in rows if r['arm']==arm],dtype=np.float64)
        if len(values)!=12 or not np.isfinite(values).all() or np.any(values<0):
            raise ValueError("Require12 finite synchronized wall times per arm")
        result[arm]={'p50_generation_s':float(np.median(values)),
            'p95_generation_s':float(np.percentile(values,95)),'max_generation_s':float(values.max())}
    lookup={(r['sample_id'],r['repetition'],r['arm']):r for r in rows}
    differences=[lookup[sid,rep,'rope_cache_bf16']['timing']['generation_seconds']-
                 lookup[sid,rep,'serial_bf16']['timing']['generation_seconds']
                 for sid,rep,arm in lookup if arm=='serial_bf16']
    result['paired_rope_cache_minus_serial_wall_s']={'median':float(np.median(differences)),
        'min':float(min(differences)),'max':float(max(differences)),'count':len(differences)}
    return result


@contextmanager
def temporary_rope_method(rope, method):
    had_override = "_get_freqs" in rope.__dict__
    previous = rope.__dict__.get("_get_freqs")
    try:
        rope._get_freqs = method
        yield
    finally:
        if had_override: rope._get_freqs = previous
        else: del rope._get_freqs


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('reference','data-run','out'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--metadata-only',action='store_true')
    return p


@torch.no_grad()
def main():
    args=parser().parse_args();inv=inventory(args.data_run,partitions={'dev'})
    ids=newdev_ids(inv,json.loads(Path(inv['manifest_path']).read_text()))
    reference=read_reference(args.reference,inv,ids,allow_pending=args.metadata_only)
    if args.metadata_only:
        selected=reference['plan']['preview_ids'] if reference['ready_for_gpu'] else None
        if selected is not None:interleaved_schedule(selected)
        print(json.dumps({'status':reference['status'],'ready_for_gpu':reference['ready_for_gpu'],
            'missing':reference.get('missing',[]),'preview_ids':selected,'arms':ARMS,'repetitions':3,
            'measured_outputs':24,'warmups_per_arm':2,'cuda_initialized':torch.cuda.is_initialized(),
            'test_evaluated':False,'actual_GPU_pending':True}),flush=True);return
    selected=reference['plan']['preview_ids'];schedule=interleaved_schedule(selected)
    if args.out.exists() and any(args.out.iterdir()):raise FileExistsError('Use a new empty benchmark directory')
    args.out.mkdir(parents=True,exist_ok=True)
    plan={'schema':'miniworld-rope-cache-residual-benchmark-v2','created_utc':datetime.now(timezone.utc).isoformat(),
        'command':shlex.join([sys.executable,*sys.argv]),'reference':reference['identity'],
        'candidate':reference['candidate'],'training_audit':reference['training_audit'],'preview_ids':selected,
        'schedule':schedule,'arms':ARMS,'repetitions':3,'warmups_per_arm':2,'warmup_sample':selected[0],
        'original_FP32_exact_prerequisites':4,'serial_BF16_latent_exact_prerequisites':4,'rope_cache_BF16_RGB_latent_exact_prerequisites':4,
        'manifest_sha256':inv['manifest_sha256'],'cache_index_sha256':inv['cache_index_sha256'],
        'vae_sha256':sha256(VAE),'code_sha256':{name:sha256(ROOT/name) for name in SOURCES},
        'compile_settings':COMPILE_SETTINGS.copy(),'RMS_pairs':29,'decoder_case':CASES[2],
        'one_fusion_context_and_one_decoder_shared_across_arms':True,'LoRA_merged':False,
        'rope_cache_policy':'Lazy original first-call return, complete autocast/inference/matmul context key; no eager prefill',
        'time':.5,'model_forward_calls':2,'gaussian_noise_used':False,'teacher_prefix':False,
        'timing_scope':'Synchronized generation_seconds wall interval: two full-prefix DiT calls,2+1 decoder steps, begin/reset/end and finite GPU reductions; unchanged serial schedule.',
        'excluded_costs':'Saved causal UVE/seed/prior/condition encoders, input hashes/precision validation, CPU finite-count reads, output conversion/transfer, I/O and separately measured fusion/context-install setup. Lazy RoPE construction and guard copies are included in the first real cached warmup. No end-to-end speed claim.',
        'cold_scope':'First schedule call in one shared fusion context after four FP32 parity calls; not process-cold. Both arms share serial decoder compilation. Context installation builds no table. The first actual cached call builds the original table in its real autocast/inference/math context; table and guard-copy costs are inside that first warmup. Per-table precision context and per-call miss/hit counts are recorded. Setup, cold warmup and steady timing are separate.',
        'repeat_evidence':'All24 measured RGB+latent NPZ saved independently, then reopened for pair/repeat comparison; extra warmup/parity NPZ separate.',
        'order':'For window index i and repetition r, serial first iff (i+r)%2==0; no hidden timing exclusions.',
        'paired_noise_comparable':False,'selection_is_final_test_authorization':False,
        'test_evaluated':False,'overall_passed':False,'scope':'Only four existing development previews; contingent schedule experiment, never quality-gate or immutable paired-noise-contract override'}
    atomic_json(args.out/'plan.json',plan)
    rows=[];fp32=[];serial_parity=[];rope_parity=[];runtime={};controls={};bf16_controls={}; failure=None
    engine=decoder=None;net_before=decoder_before=None;modules_before=decoder_modules_before=None
    restoration={};summary={};repeat={};decoder_info=None;original_rope=cached_rope=None;stage='model_setup'
    def save_output(directory,name,pred,latent):
        path=args.out/directory/(name+'.npz');atomic_npz(path,prediction=pred,latents=latent)
        return {'raw_file':str(path.relative_to(args.out)),'raw_sha256':sha256(path)}
    try:
        if plan['vae_sha256']!=inv['cache_index']['identity']['vae_sha256']:raise ValueError('Original VAE source differs')
        setup();engine=MotionEngine(inv);engine.vae.dtype=torch.float32
        if engine.metric_identity!=reference['metric']:raise ValueError('Original metric identity changed')
        if any(p.dtype!=torch.float32 for p in engine.vae.model.parameters()) or any(s.dtype!=torch.float32 for s in engine.vae.scale):
            raise ValueError('Original reference VAE must retain FP32 precision')
        cfg=reference['candidate']['lora_configuration'];lora=inject_attention_lora(engine.model,rank=cfg['rank'],alpha=cfg['alpha'])
        if lora.configuration()!=cfg:raise ValueError('LoRA configuration differs')
        lora.load_state_dict(reference['state']['lora'],strict=True);engine.states['motion']=reference['state']['adapter']
        engine.active=None;engine.activate('motion');engine.model.eval()
        net_before=parameter_versions(engine.model.net);modules_before=module_identity(engine.model.net)
        samples={sid:load_sample(args.data_run,inv,sid) for sid in selected};inputs={}
        for sid in selected:
            source,condition,prior=load_reference_inputs(reference,samples[sid])
            inputs[sid]=(source,condition.to('cuda'),prior.to('cuda'))
        stage='original_FP32_parity'
        for sid in selected:
            pred,latent,timing=generate_residual(engine,*inputs[sid]);verify_observations(timing,reference['lookup'][sid])
            item=save_output('parity',sid+'__original_fp32',pred,latent)
            old=reference['lookup'][sid];path=inside(reference['directory'],old['raw_file'])
            if sha256(path)!=old['raw_sha256']:raise ValueError('Audited original prediction changed')
            with np.load(path,allow_pickle=False) as data:
                comparison=numerical_comparison(pred,latent,data['prediction'],data['latents'])
            fp32.append({'sample_id':sid,**item,**comparison,'timing':timing,'reference_raw_sha256':old['raw_sha256']})
            controls[sid]=(pred,latent);atomic_json(args.out/'fp32-parity.json',fp32)
        require_four_parities(fp32,selected,rgb_required=True)
        stage='fresh_BF16_decoder'
        from miniworld.vae.wan22_vae import Wan2_2_VAE
        from torch._dynamo.utils import compile_times
        torch.cuda.synchronize();began=time.perf_counter()
        decoder,decoder_info=fresh_vae(Wan2_2_VAE,CASES[2],'cuda')
        torch.cuda.synchronize();runtime['fresh_decoder_load_seconds']=time.perf_counter()-began
        decoder_before=parameter_versions(decoder.model);decoder_modules_before=module_identity(decoder.model)
        original_rope=engine.model.net.feat_rope._get_freqs
        def predict(arm,sid):
            method=original_rope if arm=='serial_bf16' else cached_rope
            info=runtime['rope_cache']
            counter_names=('cache_requests','cache_hits','cache_misses','delegated_calls','original_two_frame_build_calls')
            before_counts={k:info[k] for k in counter_names}
            with temporary_rope_method(engine.model.net.feat_rope,method):
                result=generate_fast_residual(engine,*inputs[sid],decoder_vae=decoder)
            verify_observations(result[2],reference['lookup'][sid])
            t=result[2]
            deltas={k:info[k]-before_counts[k] for k in counter_names}
            expected=0 if arm=='serial_bf16' else 2*len(engine.model.net.blocks)
            expected_misses=int(arm=='rope_cache_bf16' and before_counts['cache_requests']==0)
            if (deltas['cache_requests']!=expected or deltas['delegated_calls']!=expected
                    or deltas['cache_misses']!=expected_misses
                    or deltas['original_two_frame_build_calls']!=expected_misses
                    or deltas['cache_hits']!=expected-expected_misses):
                raise ValueError('Unexpected lazy first-miss/per-prefix RoPE cache/delegation count')
            if arm=='rope_cache_bf16':
                if len(info['tables'])!=1:raise ValueError('Actual rollout must keep one fixed precision context')
                key=info['tables'][0]['key']
                if (key['autocast_enabled'] is not True or key['autocast_dtype']!='torch.bfloat16'
                        or key['inference_mode'] is not True or key['grad_enabled'] is not False):
                    raise ValueError('Lazy table was not constructed in actual BF16 inference context')
            t.update(rope_cache_used=arm=='rope_cache_bf16',rope_cache_hits=deltas['cache_hits'],
                rope_cache_requests=deltas['cache_requests'],rope_cache_misses=deltas['cache_misses'],
                rope_cache_original_build_calls=deltas['original_two_frame_build_calls'],
                rope_cache_delegated_calls=deltas['delegated_calls'])
            if (t['model_forward_calls'],t['time'],t['gaussian_noise_used'],t['teacher_prefix'],
                t['vae_dtype'],t['nonfinite_raw_elements_per_chunk'])!=(2,.5,False,False,'bfloat16',[0,0]):
                raise ValueError('Prediction/finite-count contract changed')
            if parameter_versions(engine.model.net)!=net_before or parameter_versions(decoder.model)!=decoder_before:
                raise ValueError('Schedule execution mutated model parameters')
            if hasattr(decoder.model,'_stream_scale') or any(v is not None for v in decoder.model._feat_map):
                raise ValueError('Decoder stream/cache was not reset after generation')
            return result
        with torch._dynamo.config.patch(**COMPILE_SETTINGS):
            torch.cuda.synchronize();began=time.perf_counter()
            with fused_rms_silu(decoder.model) as fusion:
                torch.cuda.synchronize();runtime['fusion_setup_seconds']=time.perf_counter()-began
                runtime['fusion']=fusion
                if fusion['count']!=29:raise ValueError('Expected exactly29 fused RMS/SiLU pairs')
                torch.cuda.synchronize();began=time.perf_counter()
                with cached_two_frame_rope(engine.model.net) as rope_cache:
                    torch.cuda.synchronize();runtime['rope_cache_setup_seconds']=time.perf_counter()-began
                    cached_rope=engine.model.net.feat_rope._get_freqs
                    runtime['rope_cache']=rope_cache
                    if rope_cache['original_two_frame_build_calls'] or rope_cache['tables']:
                        raise ValueError('Lazy context must not prefill a table during setup')
                    graphs_start=unique_graphs();runtime['graphs_before_warmup']=graphs_start
                    runtime['warmups']=[];stage='warmup'
                    for arm in ARMS:
                        for index in range(2):
                            before=unique_graphs();torch.cuda.synchronize();began=time.perf_counter()
                            pred,latent,timing=predict(arm,selected[0]);torch.cuda.synchronize()
                            wall=time.perf_counter()-began
                            record={'arm':arm,'sample_id':selected[0],'warmup_index':index,
                                'cold_configuration_call':index==0,'timing':timing,
                                'outer_wall_including_validation_conversion_seconds':wall,
                                'graphs_before':before,'graphs_after':unique_graphs(),
                                **save_output('warmup',f'{arm}__{index}',pred,latent)}
                            runtime['warmups'].append(record);atomic_json(args.out/'runtime.json',runtime)
                    warm_graphs=unique_graphs();runtime['graphs_after_warmup']=warm_graphs
                    if warm_graphs<=graphs_start:raise BenchmarkFailure('failed_compilation','No real RMS compiled graphs recorded')
                    runtime['compiler_counters_after_warmup']=compiler_counters()
                    runtime['compiler_phase_times_after_warmup']=compile_times()
                    stage='serial_BF16_latent_parity'
                    for sid in selected:
                        before=unique_graphs();pred,latent,timing=predict('serial_bf16',sid)
                        row={'sample_id':sid,**save_output('parity',sid+'__serial_bf16',pred,latent),
                            **numerical_comparison(pred,latent,*controls[sid]),'timing':timing}
                        bf16_controls[sid]=(pred,latent)
                        serial_parity.append(row);atomic_json(args.out/'serial-bf16-parity.json',serial_parity)
                        require_steady_graphs(warm_graphs,before,unique_graphs())
                    require_four_parities(serial_parity,selected,rgb_required=False)
                    stage='rope_cache_BF16_exact_parity'
                    for sid in selected:
                        before=unique_graphs();pred,latent,timing=predict('rope_cache_bf16',sid)
                        row={'sample_id':sid,**save_output('parity',sid+'__rope_cache_bf16',pred,latent),
                            **numerical_comparison(pred,latent,*bf16_controls[sid]),'timing':timing}
                        rope_parity.append(row);atomic_json(args.out/'rope-cache-bf16-parity.json',rope_parity)
                        require_steady_graphs(warm_graphs,before,unique_graphs())
                    require_four_parities(rope_parity,selected,rgb_required=True)
                    stage='measured_interleaved_repetitions'
                    with (args.out/'rows.jsonl').open('x') as log:
                        for entry in schedule:
                            sid,arm,rep=entry['sample_id'],entry['arm'],entry['repetition']
                            before=unique_graphs();pred,latent,timing=predict(arm,sid);after=unique_graphs()
                            row={**entry,'route':samples[sid]['route'],'timing':timing,
                                'graphs_before':before,'graphs_after':after,
                                'vs_original_FP32':numerical_comparison(pred,latent,*controls[sid]),
                                **save_output('raw',f'{sid}__{arm}__repeat{rep}',pred,latent)}
                            rows.append(row);log.write(json.dumps(row)+'\n');log.flush()
                            atomic_json(args.out/'progress.json',{'stage':stage,'completed':len(rows),'total':24})
                            require_steady_graphs(warm_graphs,before,after)
                            print(json.dumps({'arm':arm,'sample_id':sid,'repetition':rep,
                                'generation_seconds':timing['generation_seconds']}),flush=True)
                    runtime['graphs_after_steady']=unique_graphs()
                    runtime['compiler_counters_after_steady']=compiler_counters()
                    atomic_json(args.out/'runtime.json',runtime)
        # Persist mutable context restoration flags only after both contexts exit.
        atomic_json(args.out/'runtime.json',runtime)
        def load_raw(row):
            path=inside(args.out,row['raw_file'])
            if sha256(path)!=row['raw_sha256']:raise ValueError('Saved repetition changed')
            with np.load(path,allow_pickle=False) as data:
                if set(data.files)!={'prediction','latents'}:raise ValueError('Unexpected saved output fields')
                return data['prediction'].copy(),data['latents'].copy()
        stage='saved_output_recheck';repeat=repeat_report(rows,load_raw);summary=timing_summary(rows)
        atomic_json(args.out/'repeat-parity.json',repeat)
        if (not repeat['all_pairs_exact'] or not repeat['all_repetitions_exact']
                or any(not r['vs_original_FP32']['latent_exact'] for r in rows)):
            raise BenchmarkFailure('failed_parity','Saved serial/rope_cache pairs or repetitions differ; outputs retained')
        stage='final_source_binding'
        for name,digest in plan['code_sha256'].items():
            if sha256(ROOT/name)!=digest:raise ValueError('Benchmark source changed: '+name)
        if sha256(VAE)!=plan['vae_sha256'] or sha256(reference['candidate']['path'])!=reference['candidate']['sha256']:
            raise ValueError('Checkpoint changed during benchmark')
        if (sha256(args.data_run/'data/manifest.json')!=plan['manifest_sha256']
                or sha256(args.data_run/'cache/index.json')!=plan['cache_index_sha256']):
            raise ValueError('Frozen data manifest/cache index changed during benchmark')
    except Exception as error:
        failure={'status':error.status if isinstance(error,BenchmarkFailure) else 'failed_execution',
                 'stage':stage,'exception_type':type(error).__name__,'message':str(error),
                 'nonfinite_counts':getattr(error,'counts',None),'failure_timing':getattr(error,'timing',None)}
    finally:
        if net_before is not None:
            after=parameter_versions(engine.model.net)
            restoration['original_DiT_parameters_unchanged']=after==net_before
            restoration['original_DiT_modules_restored']=module_identity(engine.model.net)==modules_before
            atomic_json(args.out/'dit-parameter-versions.json',{'before':net_before,'after':after})
        if decoder_before is not None:
            after=parameter_versions(decoder.model)
            restoration['BF16_decoder_parameters_unchanged']=after==decoder_before
            restoration['BF16_decoder_module_forwards_restored']=module_identity(decoder.model)==decoder_modules_before
            restoration['BF16_decoder_cache_cleared']=not hasattr(decoder.model,'_stream_scale') and all(v is None for v in decoder.model._feat_map)
            atomic_json(args.out/'decoder-parameter-versions.json',{'before':decoder_before,'after':after})
        if original_rope is not None:
            now=engine.model.net.feat_rope._get_freqs
            restoration['original_rope_method_restored']=(getattr(now,'__self__',None) is getattr(original_rope,'__self__',None) and getattr(now,'__func__',now) is getattr(original_rope,'__func__',original_rope))
        if any(value is not True for value in restoration.values()):
            failure={'status':'failed_restoration','stage':stage,'prior_failure':failure,'restoration':restoration}
    atomic_json(args.out/'runtime.json',runtime)
    status='complete' if failure is None else failure['status']
    result={'status':status,'plan':plan,'rows':rows,'FP32_parity':fp32,'serial_BF16_parity':serial_parity,
        'rope_cache_BF16_parity':rope_parity,
        'runtime':runtime,'fresh_decoder':decoder_info,'restoration':restoration,'repeat_parity':repeat,
        'summary':summary,'failure':failure,'environment':environment() if engine is not None else None,
        'schedule_output_equivalent_on_fixed_previews':failure is None,
        'quality_gate_passed':False,'whole_pipeline_speed_verified':False,'paired_noise_comparable':False,
        'test_evaluated':False,'overall_passed':False,'selection_is_final_test_authorization':False}
    atomic_json(args.out/'results.json',result)
    atomic_json(args.out/'progress.json',{'stage':status,'completed':len(rows),'total':24})
    print(json.dumps({'status':status,'summary':summary,'failure':failure},indent=2),flush=True)
    if failure is not None:raise SystemExit(1)


if __name__=='__main__':main()
