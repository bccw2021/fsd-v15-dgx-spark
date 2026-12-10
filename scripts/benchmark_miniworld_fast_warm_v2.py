"""Four fixed development previews: warm sampler plus fused BF16 decoder, v2.

This is a precision/latency diagnostic, not a complete development or test gate.
Original FP32 decoding, BF16 fused decoding, and additional separate LoRA merge
are compared using the same actual causal inputs and explicit 1/2/4 steps.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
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
from miniworld_lora_inference import merged_attention_inference
from miniworld_fast_warm_decoder import generate_fast_warm
from benchmark_miniworld_lora_merge import parameter_versions
from benchmark_miniworld_decoder_precision import CASES, fresh_vae
from benchmark_miniworld_decoder_rms_compile import (
    SOURCES as DECODER_SOURCES, fused_rms_silu, unique_graphs)
from evaluate_miniworld_image_strong_steps import (
    CORRECT, SOURCES as STEP_SOURCES, generate_warm_steps)
from evaluate_miniworld_image_strong_ablations import read_reference, verify_reference_inputs
from evaluate_miniworld_lora_ablations import newdev_ids, observed_input
from evaluate_miniworld_prior_bridge import validate_paired_inputs
from evaluate_miniworld_lora_speed import numerical_comparison
from evaluate_miniworld_lora import atomic_npz
from evaluate_miniworld_expanded import score_prediction
from evaluate_miniworld_motion import MotionEngine
from prepare_miniworld_optimize_cache import inventory, load_sample
from train_miniworld_matched import atomic_json

ARMS = ('original_fp32', 'fused_bf16', 'merged_fused_bf16')
COMPILE_SETTINGS = {'recompile_limit':64, 'accumulated_recompile_limit':256, 'suppress_errors':False}
SOURCES = tuple(dict.fromkeys((*STEP_SOURCES, *DECODER_SOURCES,
    'scripts/miniworld_fast_warm_decoder.py', 'scripts/miniworld_lora_inference.py',
    'scripts/benchmark_miniworld_lora_merge.py', 'scripts/benchmark_miniworld_fast_warm.py',
    'scripts/benchmark_miniworld_fast_warm_v2.py')))


def assert_repeat_exact(runs):
    if len(runs) != 3 or any(not np.array_equal(r[0], runs[0][0]) or
            not np.array_equal(r[1], runs[0][1]) for r in runs[1:]):
        raise ValueError('Require three identical outputs within each inference arm')


def assert_steady_graphs(arm, before, after_warmup, after_steady):
    if arm not in ARMS:
        raise ValueError('Unknown benchmark arm')
    if arm == 'fused_bf16' and after_warmup <= before:
        raise RuntimeError('Fused arm did not capture any new compiled graph')
    if after_steady != after_warmup:
        raise RuntimeError('New compilation contaminated steady timings')


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('reference', 'data-run', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--steps', type=int, choices=(1, 2, 4), required=True)
    parser.add_argument('--metadata-only', action='store_true')
    args = parser.parse_args()
    inv = inventory(args.data_run, partitions={'dev'})
    ids = newdev_ids(inv, json.loads(Path(inv['manifest_path']).read_text()))
    reference = read_reference(args.reference, inv, ids, CORRECT, allow_pending=args.metadata_only)
    if args.metadata_only and reference['status'] != 'passed':
        print(json.dumps({'status':reference['status'], 'ready_for_gpu':False,
            'missing':reference.get('missing',[]), 'windows':4, 'steps':args.steps,
            'cuda_initialized':torch.cuda.is_initialized(), 'test_evaluated':False})); return
    selected = reference['plan']['preview_ids']
    if len(selected) != 4 or len({inv['data_rows'][sid]['route'] for sid in selected}) != 4:
        raise ValueError('Use four original fixed route previews')
    if args.metadata_only:
        print(json.dumps({'status':'passed', 'ready_for_gpu':True, 'windows':4, 'steps':args.steps,
            'cuda_initialized':torch.cuda.is_initialized(), 'test_evaluated':False})); return
    if args.out.exists() and any(args.out.iterdir()): raise FileExistsError('Use an empty output directory')
    args.out.mkdir(parents=True, exist_ok=True)
    plan = {'schema':'miniworld-fast-warm-benchmark-v2', 'created_utc':datetime.now(timezone.utc).isoformat(),
        'command':shlex.join([sys.executable,*sys.argv]), 'reference':reference['identity'],
        'candidate':reference['candidate'], 'preview_ids':selected, 'steps':args.steps,
        'manifest_sha256':inv['manifest_sha256'], 'cache_index_sha256':inv['cache_index_sha256'],
        'compile_settings':COMPILE_SETTINGS.copy(),
        'previous_failed_attempt':{'directory':'runs/miniworld-optimize-20261207/fast-warm-steps1',
            'failure_sha256':sha256(ROOT/'runs/miniworld-optimize-20261207/fast-warm-steps1/failure.json'),
            'reason':'Default recompile_limit8 failed at first fused warmup; use the same64/256 limits as the completed decoder-rms-compile benchmark, with suppress_errors=False'},
        'arms':ARMS, 'repetitions':3, 'rho':.5, 'cfg':1., 'metric_frames':list(range(1,9)),
        'timing_scope':'Synchronized sampler and streaming decoder including end; excludes begin/reset, causal encoders, condition/prior construction, input validation, CPU RGB conversion and transfer. Fast arms include pre-clamp finite reductions.',
        'cold_scope':'First call after each configuration, following original8 parity in the same GPU process; not process-cold. A second warmup is separate. Compile/merge setup excluded from steady repetitions; setup plus first-call generation is separately recorded.',
        'order_limitation':'Fixed original, fused, merged order, not counterbalanced; small speed changes are descriptive only.',
        'quality_limitation':'Only four predeclared development windows, no quality acceptance claim or test authorization.',
        'vae_sha256':sha256(VAE), 'code_sha256':{name:sha256(ROOT/name) for name in SOURCES}}
    atomic_json(args.out/'plan.json', plan)
    if plan['vae_sha256'] != inv['cache_index']['identity']['vae_sha256']:
        raise ValueError('Original VAE checkpoint differs from the audited data cache')
    setup(); engine = MotionEngine(inv); engine.vae.dtype = torch.float32
    if engine.metric_identity != reference['metric']: raise ValueError('Metric identity changed')
    cfg = reference['candidate']['lora_configuration']
    lora = inject_attention_lora(engine.model, rank=cfg['rank'], alpha=cfg['alpha'])
    if lora.configuration() != cfg: raise ValueError('LoRA configuration changed')
    lora.load_state_dict(reference['state']['lora'], strict=True)
    engine.states['motion'] = reference['state']['adapter']; engine.active = None
    engine.activate('motion'); engine.model.eval()
    before = parameter_versions(engine.model.net)
    samples = {sid:load_sample(args.data_run, inv, sid) for sid in selected}; inputs = {}; parities = []
    for sid in selected:
        row = reference['lookup'][sid,CORRECT]
        saved, prior = verify_reference_inputs(reference['directory'], sid,
            reference['inputs'][sid], reference['priors'][sid], row)
        source = observed_input(samples[sid])
        if (not torch.equal(source['initial_latent'], saved['initial_latent'])
                or not torch.equal(samples[sid]['rgb'][0], saved['observed_rgb'])):
            raise ValueError('Observed seed/current RGB differs from original actual input')
        inputs[sid] = (source, saved['condition'].to('cuda'), saved['gaussian_noise'].to('cuda'), prior.to('cuda'))
        pred, latent, timing = generate_warm_steps(engine, *inputs[sid], 8)
        validate_paired_inputs(timing, row)
        with np.load(args.reference/row['raw_file'], allow_pickle=False) as old:
            comparison = numerical_comparison(pred, latent, old['prediction'], old['latents'])
        if not comparison['rgb_exact'] or not comparison['latent_exact']:
            raise ValueError('Original eight-step parity failed before accelerated benchmark')
        path = args.out/'parity'/f'{sid}__original8.npz'
        atomic_npz(path,prediction=pred,latents=latent)
        parities.append({'sample_id':sid, **comparison, 'timing':timing,
            'reference_raw_sha256':row['raw_sha256'], 'raw_file':str(path.relative_to(args.out)),
            'raw_sha256':sha256(path), 'reference_input':reference['inputs'][sid],
            'reference_prior':reference['priors'][sid]})
        atomic_json(args.out/'parity.json',{'status':'passed' if len(parities)==4 else 'in_progress','rows':parities})
    from miniworld.vae.wan22_vae import Wan2_2_VAE
    decoder, decoder_info = fresh_vae(Wan2_2_VAE, CASES[2], 'cuda')
    with torch._dynamo.config.patch(**COMPILE_SETTINGS):
        rows = []; runtime = {}; controls = {}
        for arm in ARMS:
            is_fast = arm != 'original_fp32'
            fusion = fused_rms_silu(decoder.model) if is_fast else nullcontext({'count':0})
            merge = merged_attention_inference(engine.model.net) if arm == 'merged_fused_bf16' else nullcontext({'count':0})
            torch.cuda.synchronize(); began = time.perf_counter()
            with fusion as fusion_info, merge as merge_info:
                torch.cuda.synchronize(); setup_seconds = time.perf_counter()-began
                def predict(sid):
                    if sha256(reference['candidate']['path']) != reference['candidate']['sha256']:
                        raise ValueError('Candidate checkpoint changed during benchmark')
                    if is_fast:
                        output = generate_fast_warm(engine, *inputs[sid], .5, steps=args.steps, decoder_vae=decoder)
                    else:
                        output = generate_warm_steps(engine, *inputs[sid], args.steps)
                    validate_paired_inputs(output[2], reference['lookup'][sid,CORRECT])
                    return output
                graphs_before = unique_graphs(); warmups = [predict(selected[0]) for _ in range(2)]
                graphs_warm = unique_graphs()
                if arm == 'fused_bf16' and graphs_warm <= graphs_before:
                    raise RuntimeError('Fused arm did not capture any new compiled graph')
                runtime[arm] = {'setup_seconds':setup_seconds, 'fusion':fusion_info, 'merge':merge_info,
                    'warmup_timings':[x[2] for x in warmups], 'graphs_before':graphs_before, 'graphs_after_warmup':graphs_warm,
                    'first_configuration_call_including_setup_seconds':setup_seconds+warmups[0][2]['generation_seconds'],
                    'warmup_order':['first_call_after_configuration','second_warmup_call']}
                del warmups
                for sid in selected:
                    runs = [predict(sid) for _ in range(3)]; assert_repeat_exact(runs)
                    pred, latent, _ = runs[0]
                    if arm == 'original_fp32': controls[sid] = (pred, latent)
                    comparison = numerical_comparison(pred, latent, *controls[sid])
                    if arm == 'fused_bf16' and not comparison['latent_exact']:
                        raise ValueError('Decoder-only precision change altered sampler latents')
                    path = args.out/'raw'/f'{sid}__{arm}.npz'
                    atomic_npz(path, prediction=pred, latents=latent)
                    row = {'sample_id':sid, 'route':samples[sid]['route'], 'arm':arm, 'steps':args.steps,
                        'timings':[x[2] for x in runs], 'same_arm_repeats_exact':True, 'vs_original':comparison,
                        'quality':score_prediction(engine.metric,pred,samples[sid]['rgb'].numpy()),
                        'raw_file':str(path.relative_to(args.out)), 'raw_sha256':sha256(path)}
                    rows.append(row); atomic_json(args.out/'progress.json', {'completed':len(rows), 'total':12})
                    print(json.dumps({'arm':arm, 'sample_id':sid,
                        'p50_generation_s':float(np.median([r[2]['generation_seconds'] for r in runs]))}), flush=True)
                graphs_steady = unique_graphs()
                assert_steady_graphs(arm,graphs_before,graphs_warm,graphs_steady)
                runtime[arm]['graphs_after_steady'] = graphs_steady
            if parameter_versions(engine.model.net) != before: raise ValueError('Original network parameters changed')
    summary = {}
    for arm in ARMS:
        group = [r for r in rows if r['arm'] == arm]
        times = [t['generation_seconds'] for r in group for t in r['timings']]
        summary[arm] = {'p50_generation_s':float(np.median(times)), 'p95_generation_s':float(np.percentile(times,95)),
            'max_generation_s':max(times), 'quality':{k:float(np.mean([r['quality'][k] for r in group]))
                for k in ('lpips','ssim','psnr_db')}, 'max_rgb_abs_vs_original':max(r['vs_original']['rgb_max_abs_0_255'] for r in group)}
    for name,digest in plan['code_sha256'].items():
        if sha256(ROOT/name) != digest: raise ValueError('Frozen source changed: '+name)
    if sha256(VAE) != plan['vae_sha256'] or sha256(reference['candidate']['path']) != reference['candidate']['sha256']:
        raise ValueError('Model checkpoint changed during benchmark')
    atomic_json(args.out/'results.json', {'status':'complete', 'plan':plan, 'rows':rows,
        'summary':summary, 'runtime':runtime, 'parity':parities, 'fresh_decoder':decoder_info,
        'environment':environment(), 'metric':engine.metric_identity, 'original_model_restored':True,
        'test_evaluated':False, 'overall_passed':False})
    atomic_json(args.out/'progress.json',{'stage':'complete','completed':12,'total':12,'parity_windows':4})
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == '__main__': main()
