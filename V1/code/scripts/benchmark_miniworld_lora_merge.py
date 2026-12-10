"""Four fixed development previews: separate merged attention weight benchmark.

Compare unmerged/merged BF16 DiT computation with the same FP32 VAE and eight
warm-start steps. This measures a numerical inference variant, not training or
final acceptance. The independent paired evaluation provides actual inputs.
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

from miniworld_runtime import ROOT, setup, sha256, environment
from miniworld_lora import inject_attention_lora
from miniworld_lora_inference import merged_attention_inference
from evaluate_miniworld_bridge_ablations import SOURCES as REFERENCE_SOURCES, read_reference, verify_reference_inputs
from evaluate_miniworld_lora_ablations import newdev_ids, observed_input
from evaluate_miniworld_lora_warm_start import generate_warm
from evaluate_miniworld_prior_bridge import validate_paired_inputs
from evaluate_miniworld_lora_speed import numerical_comparison
from evaluate_miniworld_lora import atomic_npz
from evaluate_miniworld_expanded import score_prediction
from evaluate_miniworld_motion import MotionEngine
from prepare_miniworld_optimize_cache import inventory, load_sample
from train_miniworld_matched import atomic_json

SOURCES = tuple(dict.fromkeys((*REFERENCE_SOURCES,
    'scripts/miniworld_lora_inference.py', 'scripts/benchmark_miniworld_lora_merge.py',
    'scripts/evaluate_miniworld_lora_speed.py')))
MODE = 'image_auxiliary2048_rho0.5'


def parameter_versions(net):
    return [(name, id(p), p._version) for name, p in net.named_parameters()]


def validate_reference_audit(directory, audit):
    if audit['status'] != 'passed': raise ValueError('Reference independent audit must pass')
    files = {'plan':'plan.json', 'results':'results.json', 'rows':'rows.jsonl',
             'inputs':'input-files.json', 'prior_encodings':'prior-encodings.json'}
    for key, name in files.items():
        if audit['source_sha256'].get(key) != sha256(directory/name):
            raise ValueError('Reference audit binding changed: '+key)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('reference', 'data-run', 'out'): p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--metadata-only', action='store_true')
    args = p.parse_args()
    inv = inventory(args.data_run, partitions={'dev'})
    ids = newdev_ids(inv, json.loads(Path(inv['manifest_path']).read_text()))
    reference = read_reference(args.reference, inv, ids, MODE)
    selected = reference['plan']['preview_ids']
    if len(selected) != 4 or len({inv['data_rows'][sid]['route'] for sid in selected}) != 4:
        raise ValueError('Require the original four fixed development route previews')
    audit_path = args.reference/'audit.json'
    audit = json.loads(audit_path.read_text())
    validate_reference_audit(args.reference, audit)
    if args.metadata_only:
        print(json.dumps({'status':'passed', 'windows':4, 'test_evaluated':False,
                          'cuda_initialized':torch.cuda.is_initialized()})); return
    if args.out.exists() and any(args.out.iterdir()): raise FileExistsError('Use a fresh output directory')
    args.out.mkdir(parents=True, exist_ok=True)
    plan = {'schema':'miniworld-lora-merge-benchmark-v1', 'created_utc':datetime.now(timezone.utc).isoformat(),
        'command':shlex.join([sys.executable,*sys.argv]), 'reference':reference['identity'],
        'reference_audit_sha256':sha256(audit_path), 'candidate':reference['candidate'],
        'preview_ids':selected, 'arms':['unmerged','merged_separate'], 'repetitions':3,
        'rho':.5, 'sampling_steps':8, 'cfg':1., 'vae_dtype':'float32', 'metric_frames':list(range(1,9)),
        'timing_scope':'Synchronized sampler plus streaming FP32 decode; prior/condition use saved causal inputs and their construction is excluded; RGB conversion/CPU transfer excluded by frozen generate_warm',
        'cold_scope':'Two full generations per arm precede timed repeats; merge construction separately timed and excluded from warm generation',
        'order_limitation':'Fixed unmerged then merged, not counterbalanced; small timing differences cannot be attributed confidently',
        'code_sha256':{name:sha256(ROOT/name) for name in SOURCES},
        'test_evaluated':False, 'overall_passed':False}
    atomic_json(args.out/'plan.json', plan)
    setup(); engine = MotionEngine(inv); engine.vae.dtype = torch.float32
    if engine.metric_identity != reference['metric']: raise ValueError('Reference metric identity differs')
    cfg = reference['candidate']['lora_configuration']
    lora = inject_attention_lora(engine.model, rank=cfg['rank'], alpha=cfg['alpha'])
    lora.load_state_dict(reference['state']['lora'], strict=True)
    engine.states['motion'] = reference['state']['adapter']; engine.active = None
    engine.activate('motion'); engine.model.eval()
    before = parameter_versions(engine.model.net)
    samples = {sid:load_sample(args.data_run,inv,sid) for sid in selected}
    inputs = {}
    for sid in selected:
        row = reference['lookup'][sid,MODE]
        saved, prior = verify_reference_inputs(reference['directory'],sid,
            reference['inputs'][sid],reference['priors'][sid],row)
        inputs[sid] = (observed_input(samples[sid]), saved['condition'].to('cuda'),
                      saved['gaussian_noise'].to('cuda'),prior.to('cuda'))
    def predict(sid):
        result = generate_warm(engine,*inputs[sid],.5)
        validate_paired_inputs(result[2], reference['lookup'][sid,MODE])
        return result
    rows = []; runtime = {}; controls = {}
    for arm in plan['arms']:
        torch.cuda.synchronize(); began = time.perf_counter()
        context = nullcontext({'count':0}) if arm=='unmerged' else merged_attention_inference(engine.model.net)
        with context as merge_info:
            torch.cuda.synchronize(); merge_seconds = time.perf_counter()-began
            warmups = []
            for _ in range(2):
                _, _, timing = predict(selected[0]); warmups.append(timing['generation_seconds'])
            runtime[arm] = {'merge':merge_info,'merge_seconds':merge_seconds,'warmup_generation_seconds':warmups}
            for sid in selected:
                runs = [predict(sid) for _ in range(3)]
                prediction, latents, _ = runs[0]
                if any(not np.array_equal(x[0],prediction) or not np.array_equal(x[1],latents) for x in runs[1:]):
                    raise ValueError('Repeated inference is not identical within the same arm')
                if arm=='unmerged':
                    with np.load(args.reference/reference['lookup'][sid,MODE]['raw_file'],allow_pickle=False) as saved:
                        ref_rgb, ref_latent = saved['prediction'].copy(),saved['latents'].copy()
                    if not np.array_equal(ref_rgb,prediction) or not np.array_equal(ref_latent,latents):
                        raise ValueError('Unmerged inference differs from the frozen actual-input reference')
                    controls[sid]=(prediction,latents)
                path = args.out/'raw'/f'{sid}__{arm}.npz'
                atomic_npz(path,prediction=prediction,latents=latents)
                row = {'sample_id':sid,'route':samples[sid]['route'],'arm':arm,
                    'generation_seconds':[v[2]['generation_seconds'] for v in runs],
                    'sampler_and_overhead_seconds':[v[2].get('sampler_and_overhead_seconds') for v in runs],
                    'same_arm_repeats_exact':True,
                    'vs_unmerged':numerical_comparison(prediction,latents,*controls[sid]),
                    'quality':score_prediction(engine.metric,prediction,samples[sid]['rgb'].numpy()),
                    'raw_file':str(path.relative_to(args.out)),'raw_sha256':sha256(path)}
                rows.append(row); atomic_json(args.out/'progress.json',{'completed':len(rows),'total':8})
                print(json.dumps({'arm':arm,'sample_id':sid,'p50_generation_s':float(np.median(row['generation_seconds']))}),flush=True)
        if parameter_versions(engine.model.net)!=before: raise ValueError('Original model tensors changed')
    summary = {}
    for arm in plan['arms']:
        group = [r for r in rows if r['arm']==arm]
        values = [v for r in group for v in r['generation_seconds']]
        summary[arm] = {'p50_generation_s':float(np.median(values)), 'p95_generation_s':float(np.percentile(values,95)),
            'quality':{k:float(np.mean([r['quality'][k] for r in group])) for k in ('lpips','ssim','psnr_db')},
            'max_latent_abs_vs_unmerged':max(r['vs_unmerged']['latent_max_abs'] for r in group),
            'max_rgb_abs_vs_unmerged':max(r['vs_unmerged']['rgb_max_abs_0_255'] for r in group)}
    for name,digest in plan['code_sha256'].items():
        if sha256(ROOT/name)!=digest: raise ValueError('Benchmark source changed: '+name)
    atomic_json(args.out/'results.json',{'status':'complete','plan':plan,'rows':rows,'runtime':runtime,
        'summary':summary,'environment':environment(),'metric':engine.metric_identity,
        'original_model_restored':True,'test_evaluated':False,'overall_passed':False})
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
