"""Newdev32 UVE/motion controls for the audited deterministic residual2048.

Correct32 is reused, three new arms add96 rows; no other historical matrix is
copied. All four fixed correct RGB/latent parities must pass before ablations.
Two original full-prefix DiT calls and FP32 VAE, no Gaussian or teacher prefix.
"""
from __future__ import annotations
import argparse
import copy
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
from miniworld_experiment_condition import deterministic_donors
from miniworld_causal_warm_start import encode_observed_static_prior
from benchmark_miniworld_fast_residual import (SOURCES as READER_SOURCES, read_reference,
    load_reference_inputs, run_parities)
from evaluate_miniworld_deterministic_residual import MODE, generate_residual, input_hashes, verify_observations
from evaluate_miniworld_image_strong_ablations import build_ablation_conditions, check_condition_controls
from evaluate_miniworld_lora_ablations import newdev_ids, require_dev, observed_input, sample_provenance
from evaluate_miniworld_lora_warm_start import current_rgb, prior_contract
from evaluate_miniworld_lora_speed import numerical_comparison
from evaluate_miniworld_lora_extension import copy_verified
from evaluate_miniworld_lora import atomic_npz
from evaluate_miniworld_prior_bridge import inside
from evaluate_miniworld_motion import MotionEngine, contact
from evaluate_miniworld_expanded import score_prediction
from prepare_miniworld_optimize_cache import inventory, load_sample
from summarize_miniworld_expanded import route_bootstrap
from train_miniworld_matched import atomic_json

ARMS = ('zero_uve', 'wrong_uve', 'zero_motion')
METRICS = ('lpips', 'ssim', 'psnr_db')
SOURCES = tuple(dict.fromkeys((*READER_SOURCES,
    'scripts/evaluate_miniworld_image_strong_ablations.py',
    'scripts/evaluate_miniworld_deterministic_residual_ablations.py')))


def validate_ablation_hashes(row, correct, arm):
    if arm not in ARMS: raise ValueError('Unknown residual ablation')
    if any(k in row for k in ('noise_seed', 'noise_sha256', 'mixed_initialization_sha256_before_seed_clamp',
            'mixed_initialization_sha256_after_seed_clamp')): raise ValueError('No Gaussian pairing exists for residual inference')
    keys = ('observed_seed_sha256', 'prior_sha256') + (('pose_sha256',) if arm != 'zero_motion' else ('uve_sha256', 'validity_sha256'))
    if any(row.get(k) is None or row[k] != correct[k] for k in keys): raise ValueError('Ablation changed recipient or uncontrolled inputs')
    if arm == 'wrong_uve' and row['validity_sha256'] != correct['validity_sha256']: raise ValueError('Wrong UVE changed recipient validity')


def generate_arm(engine, source, condition, prior):
    return generate_residual(engine, observed_input(source), condition, prior)


def parity_before_ablations(previews, verify, generate):
    """No ablation callback can execute until every fixed control passes."""
    parity = run_parities(previews, verify)
    return parity, generate()


def summarize(rows, samples):
    modes = (MODE, *(MODE+'__'+a for a in ARMS)); identity = {s['sample_id']: s for s in samples}
    routes = sorted({s['route'] for s in samples}); pairs = {(r['sample_id'], r['mode']): r for r in rows}
    if len(samples) != 32 or len(identity) != 32 or len(routes) != 4 or any(sum(s['route'] == r for s in samples) != 8 for r in routes):
        raise ValueError('Use fixed four eight-window development routes')
    if len(rows) != len(pairs) or len(rows) != 128 or set(pairs) != {(sid, m) for sid in identity for m in modes}:
        raise ValueError('Exactly correct32 plus ablation96 required')
    for row in rows:
        require_dev(row)
        if any(row[k] != identity[row['sample_id']][k] for k in ('route', 'recording_day')) or row['evaluated_frame_indices'] != list(range(1, 9)) or any(not np.isfinite(row[k]) for k in METRICS):
            raise ValueError('Metric/cohort differs')
        if row['mode'] != MODE:
            arm = row['ablation']
            if row['mode'] != MODE+'__'+arm: raise ValueError('Ablation mode mismatch')
            validate_ablation_hashes(row, pairs[row['sample_id'], MODE], arm)
            if (row['time'], row['model_forward_calls'], row['gaussian_noise_used'], row['teacher_prefix'],
                row['sampling_steps'], row['cfg'], row['vae_dtype']) != (.5, 2, False, False, None, 1., 'float32'):
                raise ValueError('Residual inference contract differs')
            costs = [row[k] for k in ('generation_seconds', 'prior_encode_seconds', 'condition_seconds')]
            if any(not np.isfinite(x) or x < 0 for x in costs) or abs(sum(costs)-row['standalone_inference_seconds_including_prior_encode']) > 1e-9:
                raise ValueError('Every new arm requires full prior/condition costs')
    per_route = {m: {r: {k: float(np.mean([v[k] for v in rows if v['mode'] == m and v['route'] == r]))
        for k in METRICS} for r in routes} for m in modes}
    paired = {m: {k: {**route_bootstrap([per_route[m][r][k]-per_route[MODE][r][k] for r in routes], samples=10000, seed=17),
        'per_route': {r: per_route[m][r][k]-per_route[MODE][r][k] for r in routes}} for k in METRICS} for m in modes[1:]}
    timing = {m: {k: {'p50': float(np.median([r[k] for r in rows if r['mode'] == m])),
        'p95': float(np.percentile([r[k] for r in rows if r['mode'] == m], 95)),
        'max': float(max(r[k] for r in rows if r['mode'] == m))} for k in ('generation_seconds', 'model_seconds', 'decode_seconds',
            'prior_encode_seconds', 'condition_seconds', 'standalone_inference_seconds_including_prior_encode')} for m in modes[1:]}
    return {'summary': {m: {k: float(np.mean([per_route[m][r][k] for r in routes])) for k in METRICS} for m in modes},
        'per_route': per_route, 'ablation_minus_correct': paired, 'timing_seconds': timing,
        'bootstrap_draws': 10000, 'bootstrap_seed': 17, 'overall_passed': False, 'test_evaluated': False,
        'paired_noise_comparable': False, 'selection_is_final_test_authorization': False,
        'limitations': 'Condition sensitivity is not proof of a learned mechanism. Correct32 timing is historical; fixed new arm order. No all-baseline or final quality gate in this128-row ablation matrix. Same causal seed/current prior; Gaussian N/A. Full fresh measured prior+condition cost charged per arm; UVE and seed encoding, loading, CPU conversion/metrics/I/O excluded.'}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('reference', 'data-run', 'out'): p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--metadata-only', action='store_true'); return p


@torch.no_grad()
def main():
    args = parser().parse_args(); inv = inventory(args.data_run, partitions={'dev'})
    ids = newdev_ids(inv, json.loads(Path(inv['manifest_path']).read_text()))
    reference = read_reference(args.reference, inv, ids, allow_pending=args.metadata_only)
    donors = deterministic_donors([{**inv['data_rows'][sid], 'partition': 'dev'} for sid in ids], seed=17)
    if args.metadata_only:
        print(json.dumps({'status': reference['status'], 'ready_for_gpu': reference['ready_for_gpu'], 'missing': reference.get('missing', []),
            'windows': len(ids), 'correct_mode': MODE, 'arms': ARMS, 'reused_rows': 32, 'new_rows': 96,
            'donors': donors, 'cuda_initialized': torch.cuda.is_initialized(), 'test_evaluated': False}), flush=True); return
    if args.out.exists() and any(args.out.iterdir()): raise FileExistsError('Use an empty independent output directory')
    samples = [load_sample(args.data_run, inv, sid) for sid in ids]; by_id = {s['sample_id']: s for s in samples}
    provenance = [sample_provenance(s, inv) for s in samples]
    if provenance != reference['plan']['samples']: raise ValueError('Fixed recipient provenance differs')
    previews = reference['plan']['preview_ids']; copied = []
    for sid in ids:
        old = reference['lookup'][sid]
        copied.append({'file': old['raw_file'], 'sha256': old['raw_sha256']})
        name = f'raw/{sid}__truth.npz'; value = reference['audit']['raw_artifact_sha256'][name]
        if sha256(inside(reference['directory'], name)) != value: raise ValueError('Reference truth changed')
        copied.append({'file': name, 'sha256': value})
    plan = {'schema': 'miniworld-deterministic-residual-ablations-v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'command': shlex.join([sys.executable, *sys.argv]), 'cohort': 'newdev32', 'samples': provenance, 'donors': donors,
        'reference': reference['identity'], 'candidate': reference['candidate'], 'training_audit': reference['training_audit'],
        'correct_mode': MODE, 'arms': ARMS, 'reused_rows': 32, 'new_rows': 96, 'total_rows': 128,
        'time': .5, 'model_forward_calls': 2, 'gaussian_noise_used': False, 'teacher_prefix': False,
        'sampling_steps': None, 'cfg': 1., 'scale': .01, 'vae_dtype': 'float32', 'metric_frames': list(range(1, 9)),
        'preview_ids': previews, 'parity_windows': 4, 'bootstrap_draws': 10000, 'bootstrap_seed': 17,
        'manifest_sha256': inv['manifest_sha256'], 'cache_index_sha256': inv['cache_index_sha256'],
        'vae_sha256': sha256(VAE), 'reference_artifact_hashes': copied, 'code_sha256': {n: sha256(ROOT/n) for n in SOURCES},
        'donor_policy': 'Identity-only seed17 mapping, different route within fixed dev32; only donor observations through its own cutoff. Synthetic corruption, not recipient future.',
        'controls': 'Recipient seed/current RGB/current-only prior unchanged. UVE arms preserve pose; zero-UVE also disables validity; wrong-UVE retains validity; zero-motion scale0 preserves UVE and observed CAN metadata.',
        'parity_policy': 'Reconstruct correct CUDA condition and fresh current-only prior bitwise for every recipient; four correct RGB+latent parities all precede any ablation generation.',
        'timing_policy': 'Each arm receives full measured current-prior encode plus its own condition cost. Both full-prefix DiT calls precede original FP32 VAE2+1 decode including begin/end; historical correct32 timing separate.',
        'paired_noise_comparable': False, 'overall_passed': False, 'test_evaluated': False, 'selection_is_final_test_authorization': False}
    args.out.mkdir(parents=True, exist_ok=True); atomic_json(args.out/'plan.json', plan)
    for item in copied: copy_verified(inside(reference['directory'], item['file']), args.out/item['file'], item['sha256'])
    setup(); engine = MotionEngine(inv); engine.vae.dtype = torch.float32
    if engine.metric_identity != reference['metric'] or plan['vae_sha256'] != inv['cache_index']['identity']['vae_sha256']:
        raise ValueError('VAE/metric differs')
    if any(p.dtype != torch.float32 for p in engine.vae.model.parameters()) or any(v.dtype != torch.float32 for v in engine.vae.scale):
        raise ValueError('Original FP32 VAE weights/scale required')
    cfg = reference['candidate']['lora_configuration']; lora = inject_attention_lora(engine.model, rank=cfg['rank'], alpha=cfg['alpha'])
    if lora.configuration() != cfg: raise ValueError('LoRA configuration differs')
    lora.load_state_dict(reference['state']['lora'], strict=True); engine.states['motion'] = reference['state']['adapter']
    engine.active = None; engine.activate('motion'); engine.model.eval()
    prepared = {}; input_files = {}; prior_records = {}; parities = []

    def prepare(sid):
        if sid not in prepared:
            sample = by_id[sid]; donor = by_id[donors[sid]]; source, saved_condition, saved_prior = load_reference_inputs(reference, sample)
            conditions, metadata, seconds = build_ablation_conditions(source, observed_input(donor))
            if not torch.equal(conditions['correct'].cpu(), saved_condition): raise ValueError('Correct CUDA input differs from reference')
            frame = current_rgb(sample); seed = source['initial_latent'].to('cuda')
            torch.cuda.synchronize(); began = time.perf_counter()
            with torch.autocast('cuda', enabled=False): prior, prior_meta = encode_observed_static_prior(engine.vae, frame)
            torch.cuda.synchronize(); prior_seconds = time.perf_counter()-began
            if not torch.equal(prior.cpu(), saved_prior): raise ValueError('Fresh current prior differs from reference')
            prior_meta.update(prior_contract(prior, seed)); verify_observations(input_hashes(seed, conditions['correct'], prior), reference['lookup'][sid])
            with np.load(args.out/'raw'/f'{sid}__truth.npz', allow_pickle=False) as v:
                if not np.array_equal(v['truth'], sample['rgb'].numpy()): raise ValueError('Copied truth differs')
            path = args.out/'inputs'/f'{sid}.npz'
            atomic_npz(path, **{a+'_condition': c.cpu().numpy() for a, c in conditions.items()},
                initial_latent=seed.cpu().numpy(), observed_rgb=frame.numpy())
            donor_meta = sample_provenance(donor, inv)
            input_files[sid] = {'sample_id': sid, 'file': str(path.relative_to(args.out)), 'sha256': sha256(path),
                'reference_input_sha256': reference['inputs'][sid]['sha256'], 'donor': donor_meta,
                'condition_checks': check_condition_controls(conditions), 'condition_metadata': metadata,
                'condition_seconds': seconds, 'gaussian_noise_used': False}
            atomic_json(args.out/'input-files.json', [input_files[k] for k in sorted(input_files)])
            path = args.out/'priors'/f'{sid}.npz'; atomic_npz(path, static_prior=prior.cpu().numpy())
            prior_records[sid] = {'sample_id': sid, **prior_meta, 'prior_encode_seconds': prior_seconds,
                'file': str(path.relative_to(args.out)), 'sha256': sha256(path), 'reference_prior_sha256': reference['priors'][sid]['sha256']}
            atomic_json(args.out/'prior-encodings.json', [prior_records[k] for k in sorted(prior_records)])
            prepared[sid] = True
        # Reuse persisted actual tensors. This load is outside generation timing.
        record = input_files[sid]; p_record = prior_records[sid]
        if sha256(args.out/record['file']) != record['sha256'] or sha256(args.out/p_record['file']) != p_record['sha256']:
            raise ValueError('Prepared observation/P changed')
        with np.load(args.out/record['file'], allow_pickle=False) as v:
            conditions = {a: torch.from_numpy(v[a+'_condition'].copy()).to('cuda') for a in ('correct', *ARMS)}
        with np.load(args.out/p_record['file'], allow_pickle=False) as v: prior = torch.from_numpy(v['static_prior'].copy()).to('cuda')
        return observed_input(by_id[sid]), conditions, prior, record, p_record

    def verify(sid):
        source, conditions, prior, record, p_record = prepare(sid)
        pred, latent, timing = generate_arm(engine, source, conditions['correct'], prior)
        old = reference['lookup'][sid]; verify_observations(timing, old)
        with np.load(args.out/old['raw_file'], allow_pickle=False) as v: comparison = numerical_comparison(pred, latent, v['prediction'], v['latents'])
        path = args.out/'parity'/f'{sid}__correct.npz'; atomic_npz(path, prediction=pred, latents=latent)
        row = {'sample_id': sid, **comparison, 'timing': timing, 'raw_file': str(path.relative_to(args.out)),
            'raw_sha256': sha256(path), 'reference_raw_sha256': old['raw_sha256'],
            'input_file_sha256': record['sha256'], 'prior_file_sha256': p_record['sha256']}
        parities.append(row); atomic_json(args.out/'parity.json', {'status': 'passed' if len(parities) == 4 and all(r['rgb_exact'] and r['latent_exact'] for r in parities) else 'in_progress_or_failed', 'rows': parities})
        return row

    rows = [copy.deepcopy(reference['lookup'][sid]) for sid in ids]
    for row in rows: row.update(measurement_origin='copied_audited_residual_correct', generation_timing_is_current_run=False, reference_provenance=reference['identity'])

    def generate_all():
        with (args.out/'rows.jsonl').open('x') as log:
            for row in rows: log.write(json.dumps(row)+'\n')
            log.flush()
            for sid in ids:
                source, conditions, prior, record, p_record = prepare(sid); sample = by_id[sid]
                for arm in ARMS:
                    if sha256(reference['candidate']['path']) != reference['candidate']['sha256']: raise ValueError('Candidate changed')
                    pred, latent, timing = generate_arm(engine, source, conditions[arm], prior)
                    verify_observations(timing, input_hashes(source['initial_latent'].to('cuda'), conditions[arm], prior))
                    validate_ablation_hashes(timing, reference['lookup'][sid], arm)
                    mode = MODE+'__'+arm; path = args.out/'raw'/f'{sid}__{mode}.npz'; atomic_npz(path, prediction=pred, latents=latent)
                    cost = record['condition_seconds'][arm]; prior_cost = p_record['prior_encode_seconds']
                    row = {**{k: sample[k] for k in ('sample_id', 'route', 'recording_day', 'partition', 'split')},
                        'mode': mode, 'ablation': arm, **score_prediction(engine.metric, pred, sample['rgb'].numpy()), **timing,
                        'condition_metadata': record['condition_metadata'][arm], 'condition_seconds': cost, 'prior_encode_seconds': prior_cost,
                        'standalone_inference_seconds_including_prior_encode': timing['generation_seconds']+cost+prior_cost,
                        'donor': record['donor'] if arm == 'wrong_uve' else None, 'input_file_sha256': record['sha256'],
                        'prior_file_sha256': p_record['sha256'], 'candidate_sha256': reference['candidate']['sha256'],
                        'raw_file': str(path.relative_to(args.out)), 'raw_sha256': sha256(path),
                        'measurement_origin': 'new_deterministic_residual_ablation', 'generation_timing_is_current_run': True}
                    rows.append(row); log.write(json.dumps(row)+'\n'); log.flush()
                    progress = {'rows': len(rows), 'expected_rows': 128, 'reused_rows': 32, 'parity_windows': 4,
                        'last': {k: row[k] for k in ('sample_id', 'mode', 'lpips', 'ssim')}}
                    atomic_json(args.out/'progress.json', progress); print(json.dumps(progress), flush=True)
        return rows

    parity_before_ablations(previews, verify, generate_all)
    summary = summarize(rows, provenance)
    for sid in previews:
        with np.load(args.out/'raw'/f'{sid}__truth.npz', allow_pickle=False) as v: arrays = {'truth': v['truth'].copy()}
        for mode in (MODE, *(MODE+'__'+a for a in ARMS)):
            with np.load(args.out/'raw'/f'{sid}__{mode}.npz', allow_pickle=False) as v: arrays[mode] = v['prediction'].copy()
        contact(args.out/f'{sid}-contact.png', arrays)
    for name, value in plan['code_sha256'].items():
        if sha256(ROOT/name) != value: raise ValueError('Frozen ablation source changed: '+name)
    for name, value in reference['identity'].items():
        if name != 'directory':
            file = next(n for n in ('plan.json', 'results.json', 'rows.jsonl', 'progress.json', 'input-files.json', 'prior-encodings.json', 'audit.json') if n.replace('.', '_')+'_sha256' == name)
            if sha256(reference['directory']/file) != value: raise ValueError('Reference changed during evaluation')
    if sha256(reference['training_audit']['path']) != reference['training_audit']['sha256']: raise ValueError('Training audit changed')
    atomic_json(args.out/'results.json', {'status': 'complete', 'plan': plan, 'rows': rows, **summary, 'parity': parities,
        'input_files': [input_files[sid] for sid in ids], 'prior_encodings': [prior_records[sid] for sid in ids],
        'metric': engine.metric_identity, 'environment': environment()})
    atomic_json(args.out/'progress.json', {'stage': 'complete', 'rows': 128, 'reused_rows': 32, 'new_rows': 96, 'parity_windows': 4})
    print(json.dumps(summary['summary'], indent=2), flush=True)


if __name__ == '__main__': main()
