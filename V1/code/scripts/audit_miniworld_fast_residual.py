"""Independent CPU audit of four-dev deterministic residual decoder benchmarks.

Recompute 12 saved RGB outputs, four exact FP32 controls and all 46 timing
records. No GPU replay, test access, route quality gate or pipeline speed claim.
Only the first output of each three-repeat group was persisted; repeat/finite
decoder/model-restoration assertions remain explicitly source/runtime evidence.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import numpy as np
import torch

from audit_miniworld_lora_common import ROOT, Checks, digest, resolve, code_hashes
from audit_miniworld_prior_bridge_evaluation import read_npz
from audit_miniworld_deterministic_residual_evaluation import (
    MODE, OBSERVED_KEYS, compare_tree, input_hashes, validate_timing, bind_residual_training,
)
from audit_miniworld_image_strong_evaluation import bind_training_audits
from audit_miniworld_fast_warm import comparison, validate_runtime
from audit_miniworld_image_strong_steps import validate_parity
from measure_miniworld_perceptual import load_metric, save_json
from evaluate_miniworld_expanded import score_prediction

ARMS = ('original_fp32', 'fused_bf16', 'merged_fused_bf16')
METRICS = ('lpips', 'ssim', 'psnr_db')
COMPILE_SETTINGS = {'recompile_limit': 64, 'accumulated_recompile_limit': 256, 'suppress_errors': False}
REFERENCE_FILES = {'plan': 'plan.json', 'results': 'results.json', 'rows': 'rows.jsonl',
    'inputs': 'input-files.json', 'prior_encodings': 'prior-encodings.json', 'progress': 'progress.json'}
ORIGINAL_SCHEDULE = 'Both full-prefix DiT forwards finish before streaming VAE2+1 decode; first-ready includes both forwards'
FAST_SCHEDULE = 'Both full-prefix DiT calls finish before checked streaming VAE2+1 decode'


def observed_hashes(actual, prior, sample, check):
    check(set(actual) == OBSERVED_KEYS, 'Residual observations must not include Gaussian or labels')
    c, seed, rgb = (actual[k] for k in ('condition', 'initial_latent', 'observed_rgb'))
    check(c.dtype == seed.dtype == prior.dtype == np.float32
        and c.shape == (1, 3, 1105, 16, 28) and seed.shape == (1, 48, 1, 16, 28)
        and prior.shape == (1, 48, 3, 16, 28)
        and all(np.isfinite(v).all() for v in (c, seed, prior)), 'Observation/P shape, precision or finite differs')
    check(rgb.dtype == np.uint8 and rgb.shape == (256, 448, 3)
        and np.array_equal(rgb, sample['rgb'][0].numpy())
        and np.array_equal(seed, sample['initial_latent'].numpy()), 'Current RGB or independent seed changed')
    latest = sample['uve_features'][-1:].numpy()[None]
    check(np.array_equal(c[:, :, 720:1104], np.repeat(latest, 3, axis=1))
        and np.all(c[:, :, 1104:] == 1), 'Latest observed UVE/validity differs')
    return input_hashes(actual, prior)


def validate_run_timing(row, arm, hashes, scale, check):
    check(arm in ARMS and (row['prediction_kind'], row['time'], row['current_slot'],
        row['model_forward_calls'], row['generated_prefix_latents'])
        == ('deterministic_static_prior_residual', .5, 2, 2, 1), 'Deterministic algorithm differs')
    check(row['generated_prefix_detached'] is True and row['teacher_prefix'] is False
        and row['gaussian_noise_used'] is False and row['sampling_steps'] is None and row['cfg'] == 1.
        and row['seed_source'] == 'independent observed latent; static-prior slot0 ignored', 'Prefix/seed/noise differs')
    check(not any(k in row for k in ('noise_seed', 'noise_sha256',
        'mixed_initialization_sha256_before_seed_clamp', 'mixed_initialization_sha256_after_seed_clamp')),
        'A deterministic prediction must not claim Gaussian pairing')
    check(all(row[k] == v for k, v in hashes.items()), 'Actual causal input hash differs')
    check(row['vae_dtype'] == ('float32' if arm == 'original_fp32' else 'bfloat16'), 'Decoder precision differs')
    check(row['timing_schedule'] == (ORIGINAL_SCHEDULE if arm == 'original_fp32' else FAST_SCHEDULE), 'Timing schedule differs')
    # The benchmark excludes these encoders. Zero here adapts the arithmetic
    # validator only, not a claim that encoder costs are actually zero.
    validate_timing({**row, 'condition_seconds': 0., 'prior_encode_seconds': 0.,
        'standalone_inference_seconds_including_prior_encode': row['generation_seconds'],
        'timing_schedule': ORIGINAL_SCHEDULE}, check)
    if arm != 'original_fp32':
        p = row['decoder_precision']
        check(p['weights'] == 'all_bf16' and p['autocast_dtype'] == 'torch.bfloat16'
            and p['channels_last_3d'] is True and p['conv3d_modules'] > 0 and p['scale'] == scale,
            'Separate BF16 decoder/FP32 scale differs')
        check(all(row[k] is True for k in ('decode_begin_reset_included', 'decode_end_included',
            'finite_check_gpu_reduction_included')), 'Decode begin/end/finite reduction cost missing')
        check(all(row[k] is False for k in ('finite_check_cpu_read_included', 'rgb_conversion_and_cpu_transfer_included',
            'causal_encoders_included', 'input_hash_and_precision_validation_included',
            'compiled_by_helper', 'attention_merged_by_helper')), 'Fast timing/transform scope differs')
        check(row['nonfinite_raw_elements_per_chunk'] == [0, 0], 'Nonfinite raw decode counter')


def validate_raw(raw, seed, check):
    check(set(raw) == {'prediction', 'latents'} and raw['prediction'].dtype == np.uint8
        and raw['prediction'].shape == (9, 256, 448, 3) and raw['latents'].dtype == np.float32
        and raw['latents'].shape == (1, 48, 3, 16, 28) and np.isfinite(raw['latents']).all()
        and np.array_equal(raw['latents'][:, :, :1], seed), 'Raw output shape/finite/independent seed differs')


def bind_reference(reference, plan, check):
    ref = json.loads((reference/'results.json').read_text())
    old = json.loads((reference/'audit.json').read_text())
    check((old['schema'], old['status'], old['windows'], old['rows'], old['new_metric_rows_recomputed'],
        old['copied_rows_exact'], old['historical_weak_rows_copied'])
        == ('miniworld-deterministic-residual-development-audit-v1', 'passed', 32, 352, 32, 320, 0),
        'Independent completed residual32 evaluation audit required')
    for key, name in REFERENCE_FILES.items():
        check(digest(reference/name) == old['source_sha256'][key]
            == plan['reference'][name.replace('.', '_')+'_sha256'], 'Reference audit/source binding changed')
    check(digest(reference/'audit.json') == plan['reference']['audit_json_sha256'], 'Reference audit changed')
    check(ref['plan'] == json.loads((reference/'plan.json').read_text())
        and ref['rows'] == [json.loads(x) for x in (reference/'rows.jsonl').read_text().splitlines() if x.strip()]
        and json.loads((reference/'progress.json').read_text()) == {'stage': 'complete', 'rows': 352, 'reused_rows': 320, 'new_rows': 32},
        'Reference completion/matrix changed')
    check(ref['plan']['schema'] == 'miniworld-deterministic-residual-development-v1'
        and ref['plan']['mode'] == MODE and ref['plan']['cohort'] == 'newdev32'
        and ref['overall_passed'] is False and ref['test_evaluated'] is False
        and ref['selection_is_final_test_authorization'] is False
        and old['overall_passed'] is False and old['gpu_used'] is False
        and old['test_images_or_predictions_read'] is False
        and old['gaussian_and_future_fields_absent_from_actual_inputs'] is True
        and old['recipient_seed_prior_condition_unchanged'] is True, 'Reference scope overclaims')
    for key, name in (('audit_code', 'audit_miniworld_deterministic_residual_evaluation.py'),
        ('audit_common', 'audit_miniworld_lora_common.py'), ('raw_reader', 'audit_miniworld_prior_bridge_evaluation.py'),
        ('reference_training_helper', 'audit_miniworld_image_strong_evaluation.py')):
        check(old['source_sha256'][key] == digest(ROOT/'scripts'/name), 'Reference audit dependency changed')
    code_hashes(ref['plan']['code_sha256'], check)
    strong = resolve(ref['plan']['reference']['directory'])
    check(strong == reference.parent/'image-strong-evaluation-2048', 'Wrong strong ancestry')
    for name in (*REFERENCE_FILES.values(), 'audit.json'):
        check(digest(strong/name) == ref['plan']['reference'][name.replace('.', '_')+'_sha256'], 'Strong ancestry changed')
    strong_plan = json.loads((strong/'plan.json').read_text())
    strong_audit = json.loads((strong/'audit.json').read_text())
    check(strong_audit['status'] == 'passed' and strong_audit['schema'] == 'miniworld-image-strong-development-audit-v1', 'Strong audit absent')
    training = bind_residual_training(ref['plan'], strong_plan, reference.parent, check)
    check(training == old['training_audit_binding'] and plan['candidate'] == ref['plan']['candidate']
        and plan['training_audit'] == ref['plan']['training_audit'], 'Candidate/training binding differs')
    check(bind_training_audits(strong_plan, check) == old['reference_training_audit_bindings']
        == strong_audit['training_audit_bindings'], 'Ancestor training evidence changed')
    for actual, expected in (('summary_recomputed', 'summary'), ('comparisons_recomputed', 'candidate_minus_comparisons'),
        ('development_quality_gate_recomputed', 'development_quality_gate')):
        compare_tree(old[actual], ref[expected], check)
    return ref, old, training


def audit(out, *, metadata_only=False):
    began = time.monotonic(); out = resolve(out); check = Checks()
    required = ('plan.json', 'results.json', 'progress.json', 'parity.json')
    missing = [n for n in required if not (out/n).is_file()]
    check(not torch.cuda.is_initialized(), 'CPU auditor must not initialize CUDA')
    if metadata_only:
        status = {'status': 'pending_benchmark' if missing else 'ready_for_cpu_audit',
            'missing': missing, 'cuda_initialized': False, 'audit_written': False}
        print(json.dumps(status), flush=True); return status
    if missing: raise FileNotFoundError('Completed benchmark required: '+str(missing))
    if (out/'audit.json').exists(): raise FileExistsError('Preserve existing audit')
    plan = json.loads((out/'plan.json').read_text()); result = json.loads((out/'results.json').read_text())
    check(result['plan'] == plan and result['status'] == 'complete' and result['original_model_restored'] is True
        and result['separate_decoder_restored'] is True, 'Incomplete benchmark/restoration evidence')
    for record in (plan, result):
        check(all(record[k] is False for k in ('overall_passed', 'test_evaluated',
            'selection_is_final_test_authorization', 'paired_noise_comparable')), 'Benchmark must not authorize test or fabricate noise pairing')
    check((plan['schema'], plan['arms'], plan['repetitions'], plan['time'], plan['model_forward_calls'],
        plan['gaussian_noise_used'], plan['teacher_prefix'], plan['cfg'], plan['metric_frames'], plan['compile_settings'])
        == ('miniworld-fast-residual-benchmark-v1', list(ARMS), 3, .5, 2, False, False, 1., list(range(1, 9)), COMPILE_SETTINGS),
        'Benchmark fixed algorithm/precision settings differ')
    check(json.loads((out/'progress.json').read_text()) == {'stage': 'complete', 'completed': 12, 'total': 12, 'parity_windows': 4}, 'Incomplete progress')
    from benchmark_miniworld_fast_residual import SOURCES
    check(set(plan['code_sha256']) == set(SOURCES), 'Benchmark source inventory differs'); code_hashes(plan['code_sha256'], check)
    reference = resolve(plan['reference']['directory']); data_run = out.parent
    check(reference == data_run/'deterministic-residual-evaluation-2048', 'Wrong independently audited reference')
    ref, ref_audit, training = bind_reference(reference, plan, check)
    mp = data_run/'data/manifest.json'; ip = data_run/'cache/index.json'
    manifest = json.loads(mp.read_text()); index = json.loads(ip.read_text())
    check(digest(mp) == plan['manifest_sha256'] == ref['plan']['manifest_sha256'] == ref_audit['source_sha256']['manifest']
        and digest(ip) == plan['cache_index_sha256'] == ref['plan']['cache_index_sha256'] == ref_audit['source_sha256']['cache_index'], 'Data identity changed')
    check(digest(ROOT/'weights/miniworld/Wan2.2_VAE.pth') == plan['vae_sha256'] == index['identity']['vae_sha256'], 'VAE changed')
    ids = plan['preview_ids']; data = {r['sample_id']: r for r in manifest['samples']}; cached = {r['sample_id']: r for r in index['samples']}
    dev = sorted(sid for sid, r in data.items() if r['eval_partition'] == 'dev'); routes = sorted({data[sid]['route'] for sid in dev})
    expected = [min(sid for sid in dev if data[sid]['route'] == r) for r in routes]
    check(len(dev) == 32 and len(ids) == 4 and ids == expected == ref['plan']['preview_ids'], 'Not fixed four first dev windows')
    rows = result['rows']; lookup = {(r['sample_id'], r['arm']): r for r in rows}
    check(len(rows) == len(lookup) == 12 and [(r['sample_id'], r['arm']) for r in rows]
        == [(sid, arm) for arm in ARMS for sid in ids], 'Wrong four-window three-arm matrix')
    origins = {r['sample_id']: r for r in ref['rows'] if r['mode'] == MODE}
    check(len(ref['rows']) == 352 and len(origins) == 32 and set(origins) == set(dev), 'Reference matrix differs')
    inp = {r['sample_id']: r for r in ref['input_files']}; pri = {r['sample_id']: r for r in ref['prior_encodings']}
    check(ref['input_files'] == json.loads((reference/'input-files.json').read_text())
        and ref['prior_encodings'] == json.loads((reference/'prior-encodings.json').read_text())
        and len(inp) == len(pri) == 32 and set(inp) == set(pri) == set(dev), 'Reference input indices differ')
    parity = json.loads((out/'parity.json').read_text())
    check(parity == {'status': 'passed', 'rows': result['parity']}
        and [r['sample_id'] for r in parity['rows']] == ids, 'Four FP32 controls incomplete')
    decoder_run = data_run/'decoder-rms-compile'; decoder_audit = json.loads((decoder_run/'audit.json').read_text())
    decoder_result = json.loads((decoder_run/'results.json').read_text())
    check(decoder_audit['status'] == 'passed'
        and decoder_audit['source_sha256']['results.json'] == digest(decoder_run/'results.json'), 'Decoder evidence changed')
    precision = decoder_result['runtime']['eager']['precision']
    check(result['fresh_decoder'] == precision, 'Fresh BF16 decoder state/original FP32 scale signature differs')
    validate_runtime(result['runtime'], plan['candidate']['lora_configuration']['targets'], check)
    torch.set_num_threads(4); metric, identity = load_metric(ROOT/'.deps/miniworld')
    check(identity == result['metric'] == ref['metric'], 'Metric implementation/weight changed')
    errors = {k: 0. for k in METRICS}; rescored = []; raw_hashes = {}; reference_hashes = {}; paired = {}
    for sid, p in zip(ids, parity['rows']):
        d, c = data[sid], cached[sid]
        check(d['eval_partition'] == c['partition'] == 'dev' and d['split'] == 'val', 'Only fixed dev payloads permitted')
        check(digest(mp.parent/d['file']) == d['sha256'] and digest(ip.parent/c['file']) == c['sha256'], 'Source/cache changed')
        sample = torch.load(ip.parent/c['file'], map_location='cpu', weights_only=True)
        for record, key in ((inp[sid], 'input_artifact_sha256'), (pri[sid], 'prior_artifact_sha256')):
            check(digest(reference/record['file']) == record['sha256'] == ref_audit[key][record['file']], 'Actual reference input/P changed')
            reference_hashes[record['file']] = record['sha256']
        actual = read_npz(reference/inp[sid]['file']); p_raw = read_npz(reference/pri[sid]['file'])
        check(set(p_raw) == {'static_prior'}, 'Unexpected prior fields'); hashes = observed_hashes(actual, p_raw['static_prior'], sample, check)
        old = origins[sid]; check(all(old[k] == v for k, v in hashes.items()), 'Actual inputs differ from audited residual')
        times = sample['history_timestamp_s'].numpy(); can = sample['history_speed_timestamp_s'].numpy(); cutoff = float(sample['cutoff_timestamp_s'])
        check(times.shape == can.shape == (4,) and np.isfinite(times).all() and np.isfinite(can).all()
            and np.all(np.diff(times) > 0) and np.all(np.diff(can) >= 0) and np.all(times <= cutoff+1e-6)
            and abs(times[-1]-cutoff) <= 1e-6 and np.all(times-can >= -1e-6) and np.all(times-can <= .1+1e-6), 'Future/stale history')
        truth_file = f'raw/{sid}__truth.npz'; check(digest(reference/truth_file) == ref_audit['raw_artifact_sha256'][truth_file], 'Truth bytes changed')
        truth = read_npz(reference/truth_file)['truth']; check(np.array_equal(truth, sample['rgb'].numpy()), 'Truth differs from cache')
        reference_hashes[truth_file] = digest(reference/truth_file)
        check(p['reference_raw_sha256'] == old['raw_sha256'] == digest(reference/old['raw_file'])
            == ref_audit['raw_artifact_sha256'][old['raw_file']] and p['reference_input'] == inp[sid]
            and p['reference_prior'] == pri[sid] and digest(out/p['raw_file']) == p['raw_sha256'], 'FP32 parity evidence changed')
        original_reference = read_npz(reference/old['raw_file']); parity_raw = read_npz(out/p['raw_file'])
        validate_parity(p, parity_raw, original_reference, check)
        validate_run_timing(p['timing'], 'original_fp32', hashes, precision['scale'], check)
        raw_hashes[p['raw_file']] = p['raw_sha256']; reference_hashes[old['raw_file']] = old['raw_sha256']
        original = None
        for arm in ARMS:
            row = lookup[sid, arm]
            check(row['route'] == d['route'] and row['time'] == .5 and row['gaussian_noise_used'] is False
                and row['same_arm_repeats_exact'] is True and len(row['timings']) == 3, 'Repetition or metadata differs')
            for t in row['timings']: validate_run_timing(t, arm, hashes, precision['scale'], check)
            check(digest(out/row['raw_file']) == row['raw_sha256'], 'Saved prediction changed')
            raw = read_npz(out/row['raw_file']); validate_raw(raw, actual['initial_latent'], check)
            if arm == 'original_fp32':
                original = raw
                check(all(np.array_equal(raw[k], original_reference[k]) for k in raw), 'Steady original differs from audited FP32 parity')
            comp = comparison(raw, original); compare_tree(comp, row['vs_original'], check)
            if arm == 'fused_bf16': check(comp['latent_exact'] is True, 'Decoder-only change altered deterministic latents')
            scores = score_prediction(metric, raw['prediction'], truth)
            check(scores['evaluated_frame_indices'] == row['quality']['evaluated_frame_indices'] == list(range(1, 9)), 'Observed frame entered metric')
            for key in METRICS:
                error = max(abs(scores[key]-row['quality'][key]), float(np.max(np.abs(np.asarray(scores[key+'_per_frame'])-row['quality'][key+'_per_frame']))))
                errors[key] = max(errors[key], error); check(error <= (2e-6 if key == 'lpips' else 1e-10), 'CPU metric differs')
            rescored.append({'sample_id': sid, 'route': d['route'], 'arm': arm, **scores})
            paired[sid, arm] = comp; raw_hashes[row['raw_file']] = row['raw_sha256']
        if sid == ids[0]:
            for arm in ARMS:
                for t in result['runtime'][arm]['warmup_timings']: validate_run_timing(t, arm, hashes, precision['scale'], check)
    summary = {}
    for arm in ARMS:
        times = [t['generation_seconds'] for r in rows if r['arm'] == arm for t in r['timings']]
        summary[arm] = {'p50_generation_s': float(np.median(times)), 'p95_generation_s': float(np.percentile(times, 95)),
            'max_generation_s': max(times), 'quality': {k: float(np.mean([r[k] for r in rescored if r['arm'] == arm])) for k in METRICS},
            'max_rgb_abs_vs_original': max(paired[sid, arm]['rgb_max_abs_0_255'] for sid in ids)}
    compare_tree(summary, result['summary'], check)
    check(not torch.cuda.is_initialized(), 'CPU audit initialized CUDA')
    report = {'schema': 'miniworld-fast-residual-benchmark-audit-v1', 'status': 'passed', 'checks': check.count,
        'completed_utc': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': time.monotonic()-began,
        'windows': 4, 'rows': 12, 'future_frames_recomputed': 96, 'timing_records_checked': 46, 'parity_windows_bitexact': 4,
        'metric_max_absolute_error': errors, 'summary_recomputed': summary, 'new_recomputed_rows': rescored,
        'deterministic_latents_decoder_only_exact': True, 'actual_input_windows_verified': 4,
        'compiler_graph_counts': {a: {k: result['runtime'][a][k] for k in ('graphs_before', 'graphs_after_warmup', 'graphs_after_steady')} for a in ARMS},
        'repeat_evidence': 'Frozen source checks three exact in-memory outputs, with three timing/input records; only first RGB/latent persisted per group. No three-output replay.',
        'restoration_evidence': 'Frozen source/runtime assertions compare original DiT and separate decoder parameter object IDs/versions and module/forward identities after each context. No state snapshots or GPU replay by auditor.',
        'precision_evidence': 'Fresh separate decoder runtime signature equals independently audited decoder-rms-compile state/scale. All-BF16 weights, BF16 autocast, channels_last3d; scale remains original FP32. Separate attention merge is not BF16 rounding-equivalent.',
        'finite_evidence': 'Saved latents finite; all fast timing records show two zero pre-clamp finite GPU counters. Unclamped float RGB not persisted.',
        'training_audit_binding': training, 'reference_audit_sha256': digest(reference/'audit.json'),
        'decoder_audit_sha256': digest(decoder_run/'audit.json'),
        'source_sha256': {**{n: digest(out/n) for n in required}, 'manifest': digest(mp), 'cache_index': digest(ip),
            'audit_code': digest(Path(__file__)), 'audit_common': digest(Path(__file__).with_name('audit_miniworld_lora_common.py')),
            **{name: digest(Path(__file__).with_name(name)) for name in ('audit_miniworld_fast_warm.py',
                'audit_miniworld_deterministic_residual_evaluation.py', 'audit_miniworld_prior_bridge_evaluation.py',
                'audit_miniworld_image_strong_steps.py', 'audit_miniworld_image_strong_evaluation.py')}},
        'raw_artifact_sha256': raw_hashes, 'reference_artifact_sha256': reference_hashes,
        'gpu_used': False, 'cuda_initialized': False, 'test_images_or_predictions_read': False,
        'overall_passed': False, 'test_authorized': False, 'paired_noise_comparable': False,
        'limitations': 'Only four dev previews, not dev32/test/route quality or pipeline speed acceptance. Two DiT calls precede decode; begin/reset/end included. UVE/seed/P/condition construction and CPU conversion excluded. Fast arms additionally include finite GPU reductions. Configuration-first calls follow four FP32 parity runs, not process-cold. Setup separate and fixed arm order. Recorded module/parameter/repeat assertions are not GPU state replay. Gaussian is N/A; no fabricated noise hashes.'}
    save_json(out/'audit.json', report)
    print(json.dumps({k: report[k] for k in ('status', 'checks', 'elapsed_seconds', 'metric_max_absolute_error')}), flush=True)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--metadata-only', action='store_true'); args = p.parse_args()
    audit(args.out, metadata_only=args.metadata_only)
