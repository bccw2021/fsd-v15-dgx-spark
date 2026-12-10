"""CPU-only audit of four-preview DiT compilation: 32 saved latent outputs.

Recompute latent differences, all within-arm repeats and synchronized-wall
summaries. Compilation/restoration/finite-call timing are source/runtime-bound
evidence, not independently replayed GPU traces. No RGB metric or speed gate.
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
from audit_miniworld_deterministic_residual_evaluation import compare_tree, input_hashes
from evaluate_miniworld_prior_bridge import inside
from measure_miniworld_perceptual import save_json

ARMS = ('eager', 'compiled')
REQUIRED = ('plan.json', 'results.json', 'progress.json', 'parity.json', 'runtime.json',
            'input-bindings.json', 'rows.jsonl')
CONFIG = {'backend': 'inductor', 'fullgraph': True, 'dynamic': False,
    'suppress_errors': False, 'recompile_limit': 64, 'accumulated_recompile_limit': 256}
NO_CLAIMS = ('overall_passed', 'test_evaluated', 'quality_gate_passed', 'whole_pipeline_speed_verified')


def expected_schedule(ids):
    if len(ids) != 4 or len(set(ids)) != 4: raise ValueError('Four distinct fixed previews required')
    result = []
    for window, sid in enumerate(ids):
        for rep in range(3):
            arms = ARMS if (window + rep) % 2 == 0 else ARMS[::-1]
            result.extend(dict(sample_id=sid, window_index=window, repetition=rep,
                arm=arm, order_in_pair=order) for order, arm in enumerate(arms))
    return result


def latent_statistics(actual, expected, seed, check):
    check(actual.dtype == expected.dtype == np.float32 and actual.shape == expected.shape
        == (1, 48, 3, 16, 28) and all(np.isfinite(a).all() for a in (actual, expected)),
        'FP32 finite latent shape differs')
    check(seed.dtype == np.float32 and seed.shape == (1, 48, 1, 16, 28)
        and np.array_equal(actual[:, :, :1], seed) and np.array_equal(expected[:, :, :1], seed),
        'Independent observed seed changed')
    error = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    return {'latent_exact': bool(np.array_equal(actual, expected)),
        'latent_max_abs': float(np.max(error)), 'latent_mean_abs': float(np.mean(error)),
        'latent_max_abs_per_frame': [float(np.max(error[:, :, i])) for i in range(3)]}


def summary(rows, ids, check):
    wanted = expected_schedule(ids)
    check(len(rows) == 24 and [{k: r[k] for k in wanted[0]} for r in rows] == wanted,
        'Measured matrix/order differs')
    check(all(np.isfinite(r['model_wall_seconds']) and r['model_wall_seconds'] > 0 for r in rows),
        'Synchronized wall times must be finite and positive')
    result = {}
    lookup = {(r['sample_id'], r['repetition'], r['arm']): r['model_wall_seconds'] for r in rows}
    for arm in ARMS:
        times = np.asarray([r['model_wall_seconds'] for r in rows if r['arm'] == arm])
        result[arm] = {'p50_model_s': float(np.median(times)), 'p95_model_s': float(np.quantile(times, .95)),
            'max_model_s': float(np.max(times))}
    differences = [lookup[sid, rep, 'compiled'] - lookup[sid, rep, 'eager']
        for sid in ids for rep in range(3)]
    result['paired_compiled_minus_eager_s'] = {'median': float(np.median(differences)),
        'min': float(min(differences)), 'max': float(max(differences)), 'count': 12}
    return result


def validate_runtime(runtime, rows, check):
    check(runtime['forward_binding_restored'] is True and runtime['model_parameters_unchanged'] is True,
        'Original alias/parameter restoration missing')
    info = runtime['compiled']
    check(info['schema'] == 'miniworld-compiled-residual-forward-v1' and info['backend'] == 'inductor'
        and info['compile_configuration'] == {k: v for k, v in CONFIG.items() if k != 'backend'},
        'Pure-forward compiler settings differ')
    check(info['restored'] is True and info['model_tensors_unchanged'] is True
        and info['gpu_numerical_or_latency_verified'] is False and info['future_labels_accepted'] is False,
        'Helper restoration or scope overclaim')
    check(np.isfinite(info['setup_seconds']) and info['setup_seconds'] >= 0, 'Invalid lazy setup time')
    context = info['precision_context']
    check(context['autocast_enabled'] is True and context['autocast_dtype'] == 'torch.bfloat16'
        and context['inference_mode'] is True and context['grad_enabled'] is False,
        'Actual compiled precision/inference context differs')
    check(context['float32_matmul_precision'] in ('highest', 'high', 'medium')
        and all(isinstance(context[k], bool) for k in ('cuda_matmul_allow_tf32',
            'cuda_matmul_allow_fp16_reduced_precision_reduction',
            'cuda_matmul_allow_bf16_reduced_precision_reduction')), 'Math context incomplete')
    calls = info['calls']; start = runtime['graphs_before_warmup']; warmed = runtime['graphs_after_warmup']
    check(isinstance(start, int) and warmed == start + 2 and runtime['graphs_after_steady'] == warmed,
        'Expected exactly two first-shape graphs and no steady compilation')
    check(len(calls) == 28, 'Need 2 compiled warmups and 12 measured rollouts, each two forwards')
    previous = start
    for i, call in enumerate(calls):
        check((call['index'], call['frames'], call['first_shape_call'], call['status'])
            == (i, 2 + i % 2, i < 2, 'complete'), 'Compiled call order or status differs')
        added = 1 if i < 2 else 0
        check(call['unique_graphs_before'] == previous and call['unique_graphs_after'] == previous + added
            and call['new_graphs'] == added, 'Graph accounting differs')
        check(np.isfinite(call['host_dispatch_seconds']) and call['host_dispatch_seconds'] >= 0,
            'Invalid host dispatch time')
        previous += added
    compiled_rows = [r for r in runtime['warmups'] if r['arm'] == 'compiled']
    compiled_rows += [r for r in rows if r['arm'] == 'compiled']
    for i, row in enumerate(compiled_rows):
        check(sum(c['host_dispatch_seconds'] for c in calls[2*i:2*i+2]) <= row['model_wall_seconds'] + 1e-6,
            'Host dispatch cannot exceed enclosing synchronized rollout time')
    for name in ('compiler_counters_after_warmup', 'compiler_counters_after_steady'):
        check(runtime[name]['stats']['unique_graphs'] == warmed, 'Independent compiler counter differs')
    check(all(r['graphs_before'] == r['graphs_after'] == warmed for r in rows), 'Steady timing includes compilation')
    return {'first_shape_graphs': 2, 'compiled_forward_calls': 28, 'steady_new_graphs': 0,
        'setup_host_seconds': info['setup_seconds'], 'first_shape_host_dispatch_seconds':
        {str(c['frames']): c['host_dispatch_seconds'] for c in calls[:2]},
        'timing_interpretation': 'Host dispatch values are not synchronized GPU latency; complete rollout uses separately saved synchronized wall'}


def validate_row(row, hashes, check):
    check((row['prediction_kind'], row['time'], row['current_slot'], row['model_forward_calls'],
        row['generated_prefix_latents']) == ('deterministic_static_prior_residual', .5, 2, 2, 1),
        'Original two-forward algorithm changed')
    check(row['generated_prefix_detached'] is True and row['teacher_prefix'] is False
        and row['gaussian_noise_used'] is False
        and row['seed_source'] == 'independent observed latent; static-prior slot0 ignored',
        'Generated prefix/independent seed contract changed')
    check(not any(k in row for k in ('noise_sha256', 'noise_seed', 'lpips', 'ssim', 'psnr_db')),
        'Model-only deterministic diagnostic must not claim Gaussian or RGB metrics')
    check(all(row[k] == v for k, v in hashes.items()), 'Actual observations/P hashes differ')
    check(np.isfinite(row['model_wall_seconds']) and row['model_wall_seconds'] > 0,
        'Invalid synchronized rollout time')


def audit(out, *, metadata_only=False):
    began = time.monotonic(); out = resolve(out); check = Checks()
    check(not torch.cuda.is_initialized(), 'CPU audit cannot initialize CUDA')
    missing = [n for n in REQUIRED if not (out/n).is_file()]
    if metadata_only:
        report = {'status': 'pending_benchmark' if missing else 'ready_for_cpu_audit',
            'missing': missing, 'audit_written': False, 'cuda_initialized': False}
        print(json.dumps(report), flush=True); return report
    if missing: raise FileNotFoundError(str(missing))
    if (out/'audit.json').exists(): raise FileExistsError('Preserve existing independent audit')
    plan = json.loads((out/'plan.json').read_text()); result = json.loads((out/'results.json').read_text())
    check(plan == result['plan'] and result['status'] == 'complete' and result['failure'] is None,
        'Completed successful benchmark required; failed output is not a passed audit')
    check(plan['schema'] == 'miniworld-compiled-residual-forward-benchmark-v1' and plan['compiler'] == CONFIG,
        'Wrong model-only compiler contract')
    check(plan['fixed_recipe'] == {'time': .5, 'model_forward_calls': 2, 'gaussian_noise_used': False,
        'teacher_prefix': False, 'LoRA_merged': False, 'rope_cache': False} and plan['warmups_per_arm'] == 2,
        'Fixed algorithm/transform/warmup differs')
    check(all(record[k] is False for record in (plan, result) for k in NO_CLAIMS), 'Diagnostic overclaims quality/test/speed')
    check(json.loads((out/'progress.json').read_text()) == {'stage': 'complete', 'completed': 24, 'total': 24},
        'Completed steady schedule missing')
    from benchmark_miniworld_compiled_residual_forward import SOURCES
    check(set(plan['code_sha256']) == set(SOURCES), 'Source inventory differs'); code_hashes(plan['code_sha256'], check)
    from prepare_miniworld_optimize_cache import inventory
    from evaluate_miniworld_lora_ablations import newdev_ids
    from evaluate_miniworld_perceptual4_fast import read_fast_reference
    data_run = out.parent; inv = inventory(data_run, partitions={'dev'})
    manifest = json.loads(Path(inv['manifest_path']).read_text()); all_ids = newdev_ids(inv, manifest)
    check(plan['manifest_sha256'] == inv['manifest_sha256'] and plan['cache_index_sha256'] == inv['cache_index_sha256'],
        'Original dev inventory changed')
    reference = read_fast_reference(resolve(plan['reference']['directory']), inv, all_ids)
    check(plan['reference'] == reference['identity'] and plan['candidate'] == reference['candidate']
        and plan['training_audit'] == reference['training_audit'], 'Audited selected2304 reference/training changed')
    ids = plan['preview_ids']; data = {r['sample_id']: r for r in manifest['samples'] if r['eval_partition'] == 'dev'}
    routes = sorted({r['route'] for r in data.values()})
    check(len(data) == 32 and len(routes) == 4 and ids == reference['plan']['preview_ids']
        == [min(s for s in data if data[s]['route'] == route) for route in routes], 'Not fixed four dev previews')
    check(plan['schedule'] == expected_schedule(ids), 'Plan schedule differs')
    bindings = json.loads((out/'input-bindings.json').read_text()); check(set(bindings) == set(ids), 'Input binding coverage differs')
    inputs = {}; originals = {}; hashes = {}; input_artifacts = {}; reference_artifacts = {}
    for sid in ids:
        wanted = {'input': reference['inputs'][sid], 'prior': reference['priors'][sid],
            'reference_raw': reference['lookup'][sid]['raw_file'],
            'reference_raw_sha256': reference['lookup'][sid]['raw_sha256']}
        check(bindings[sid] == wanted, 'Input/prior/reference provenance differs')
        for key in ('input', 'prior'):
            entry = wanted[key]; name = entry['file']
            check(digest(inside(out, name)) == digest(inside(reference['directory'], name)) == entry['sha256'],
                'Actual input/prior copied bytes differ')
            input_artifacts[name] = entry['sha256']; reference_artifacts[name] = entry['sha256']
        actual = read_npz(inside(out, wanted['input']['file'])); prior_file = read_npz(inside(out, wanted['prior']['file']))
        check(set(actual) == {'condition', 'initial_latent', 'observed_rgb'} and set(prior_file) == {'static_prior'},
            'Observation files contain unexpected Gaussian/future fields')
        prior = prior_file['static_prior']; condition = actual['condition']; seed = actual['initial_latent']
        check(condition.shape == (1, 3, 1105, 16, 28) and prior.shape == (1, 48, 3, 16, 28)
            and seed.shape == (1, 48, 1, 16, 28) and all(a.dtype == np.float32 and np.isfinite(a).all()
                for a in (condition, seed, prior)) and actual['observed_rgb'].dtype == np.uint8
            and actual['observed_rgb'].shape == (256, 448, 3), 'Invalid saved causal input tensor')
        hashes[sid] = input_hashes(actual, prior)
        check(all(reference['lookup'][sid][k] == v for k, v in hashes[sid].items()), 'Actual input hashes differ from audited candidate')
        name = wanted['reference_raw']; checksum = wanted['reference_raw_sha256']
        check(digest(inside(reference['directory'], name)) == checksum
            == reference['audit']['raw_artifact_sha256'][name], 'Original FP32 candidate raw changed')
        originals[sid] = read_npz(inside(reference['directory'], name))['latents']
        reference_artifacts[name] = checksum; inputs[sid] = actual
    rows = result['rows']; parities = result['parity']; runtime = result['runtime']; raw_hashes = {}; arrays = {}
    check(rows == [json.loads(line) for line in (out/'rows.jsonl').read_text().splitlines() if line.strip()],
        'Measured JSONL differs')
    check(parities == json.loads((out/'parity.json').read_text()) and runtime == json.loads((out/'runtime.json').read_text()),
        'Saved runtime/parity differ')
    def output(row, name, exact):
        sid = row['sample_id']; check(sid in ids, 'Unexpected window')
        check(row['raw_file'] == name and name not in arrays and digest(inside(out, name)) == row['raw_sha256'],
            'Output bytes/path/uniqueness changed')
        raw = read_npz(inside(out, name)); check(set(raw) == {'latents'}, 'Model-only output must contain latents alone')
        stats = latent_statistics(raw['latents'], originals[sid], inputs[sid]['initial_latent'], check)
        compare_tree({k: row[k] for k in stats}, stats, check)
        if exact: check(stats['latent_exact'], 'Eager must exactly reproduce audited FP32 candidate')
        validate_row(row, hashes[sid], check)
        arrays[name] = raw['latents']; raw_hashes[name] = row['raw_sha256']
    check([r['sample_id'] for r in parities] == ids, 'All four eager prerequisites required')
    for row in parities: output(row, 'parity/'+row['sample_id']+'.npz', True)
    warmups = runtime['warmups']
    check([(r['arm'], r['index'], r['sample_id']) for r in warmups]
        == [(arm, i, ids[0]) for arm in ARMS for i in range(2)], 'Warmup order or sample differs')
    for row in warmups: output(row, f"warmup/{row['arm']}__{row['index']}.npz", row['arm'] == 'eager')
    recomputed = summary(rows, ids, check)
    for row in rows: output(row, f"raw/{row['sample_id']}__{row['arm']}__{row['repetition']}.npz", row['arm'] == 'eager')
    compare_tree(recomputed, result['summary'], check)
    repeated = []
    for sid in ids:
        for arm in ARMS:
            values = [arrays[f'raw/{sid}__{arm}__{rep}.npz'] for rep in range(3)]
            exact = all(np.array_equal(values[0], a) for a in values[1:])
            check(exact, 'Saved within-arm repetitions differ')
            repeated.append({'sample_id': sid, 'arm': arm, 'all_three_exact': exact})
    check(result['repeatability'] == repeated, 'Repeatability summary differs')
    graphs = validate_runtime(runtime, rows, check)
    check(len(raw_hashes) == 32 and len(input_artifacts) == 8 and len(reference_artifacts) == 12,
        'Artifact coverage differs')
    check(not torch.cuda.is_initialized(), 'CPU audit initialized CUDA')
    report = {'schema': 'miniworld-compiled-residual-forward-benchmark-audit-v1', 'status': 'passed',
        'checks': check.count, 'completed_utc': datetime.now(timezone.utc).isoformat(),
        'elapsed_seconds': time.monotonic()-began, 'windows': 4, 'measured_rows': 24,
        'saved_latent_outputs_verified': 32, 'eager_reference_parities_bitexact': 4,
        'saved_warmups_verified': 4, 'within_arm_three_repeat_groups_exact': 8,
        'actual_input_files_verified': 4, 'actual_prior_files_verified': 4,
        'summary_recomputed': recomputed, 'graph_accounting': graphs,
        'compiled_minus_eager_max_abs': max(r['latent_max_abs'] for r in rows if r['arm'] == 'compiled'),
        'candidate_binding': reference['candidate'], 'training_audit_binding': reference['training_audit'],
        'reference_binding': reference['identity'],
        'source_sha256': {**{name: digest(out/name) for name in REQUIRED},
            'manifest': inv['manifest_sha256'], 'cache_index': inv['cache_index_sha256'],
            'audit_code': digest(Path(__file__)), 'audit_common': digest(ROOT/'scripts/audit_miniworld_lora_common.py'),
            'reference_reader': digest(ROOT/'scripts/evaluate_miniworld_perceptual4_fast.py'),
            'raw_reader': digest(ROOT/'scripts/audit_miniworld_prior_bridge_evaluation.py'),
            'input_hash_helper': digest(ROOT/'scripts/audit_miniworld_deterministic_residual_evaluation.py')},
        'raw_artifact_sha256': raw_hashes, 'input_artifact_sha256': input_artifacts,
        'reference_artifact_sha256': reference_artifacts,
        'limits': ['No GPU replay or independent wall-clock trace: synchronize/finite timing, call order and restoration rely on frozen source plus runtime records.',
            'Pure tensor compilation may change numerical rounding; latent differences are diagnostics, not RGB quality equivalence.',
            'Four dev previews, model-only wall time with cached observations: no decoder, encoder, full-pipeline or test result.',
            'Existing independent training/reference provenance readers reused; no repeat of historical model training or pixel scoring.'],
        'gpu_used': False, 'cuda_initialized': False, 'test_images_or_predictions_read': False,
        **{k: False for k in NO_CLAIMS}}
    save_json(out/'audit.json', report)
    print(json.dumps({'status': 'passed', 'checks': check.count, 'summary': recomputed}, indent=2), flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--metadata-only', action='store_true'); args = p.parse_args()
    audit(args.out, metadata_only=args.metadata_only)


if __name__ == '__main__': main()
