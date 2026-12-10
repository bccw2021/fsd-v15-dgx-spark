"""Independent CPU pixel/metric/route audit of residual-current RGB blending.

Fixed dev32, 128 historical rows plus96 blends. Reconstruct pixels from actual
observed RGB and audited residual output, then rescore all96x8 future frames.
No GPU, model generation, test access, tuning or final authorization.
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
from audit_miniworld_prior_bridge_evaluation import read_npz, MARKERS
from audit_miniworld_deterministic_residual_evaluation import MODE, compare_tree
from audit_miniworld_fast_residual import bind_reference
from measure_miniworld_perceptual import load_metric, save_json
from evaluate_miniworld_expanded import score_prediction

ALPHAS = (.25, .5, .75)
BASELINES = ('repeat_current', 'frozen_base', 'incumbent', MODE)
METRICS = ('lpips', 'ssim', 'psnr_db')
FILES = {'plan': 'plan.json', 'results': 'results.json', 'rows': 'rows.jsonl', 'progress': 'progress.json'}


def exact_blend(generated, observed, alpha):
    """Independent quarter-weight arithmetic with ties-to-even; no labels."""
    if (generated.dtype != np.uint8 or generated.ndim != 4 or generated.shape[-1] != 3
            or observed.dtype != np.uint8 or observed.shape != generated.shape[1:]):
        raise ValueError('Require uint8 video and one observed image')
    if alpha not in (0., *ALPHAS, 1.): raise ValueError('Only declared quarter-weight grid and endpoints')
    numerator = int(alpha*4)*generated.astype(np.int16)+(4-int(alpha*4))*observed[None].astype(np.int16)
    return np.rint(numerator.astype(np.float64)/4).astype(np.uint8)


def recompute_summary(rows, samples, check):
    ids = {s['sample_id'] for s in samples}; routes = sorted({s['route'] for s in samples})
    modes = (*BASELINES, *(f'residual2048_alpha{a:g}' for a in ALPHAS))
    check(len(ids) == len(samples) == 32 and len(routes) == 4
        and all(sum(s['route'] == route for s in samples) == 8 for route in routes), 'Fixed dev routes differ')
    check(len(rows) == 224 and len({(r['sample_id'], r['mode']) for r in rows}) == 224
        and {(r['sample_id'], r['mode']) for r in rows} == {(sid, mode) for sid in ids for mode in modes}, 'Require historical128 plus blend96')
    per_route = {m: {route: {k: float(np.mean([r[k] for r in rows if r['mode'] == m and r['route'] == route]))
        for k in METRICS} for route in routes} for m in modes}
    means = {m: {k: float(np.mean([per_route[m][route][k] for route in routes])) for k in METRICS} for m in modes}
    comparisons = {}
    for mode in modes[4:]:
        comparisons[mode] = {}
        for baseline in BASELINES:
            comparisons[mode][baseline] = {}
            for key in METRICS:
                delta = np.array([per_route[mode][r][key]-per_route[baseline][r][key] for r in routes])
                draws = np.random.default_rng(17).integers(0, 4, size=(10000, 4))
                comparisons[mode][baseline][key] = {'route_equal_mean': float(delta.mean()),
                    'route_bootstrap_95pct': np.quantile(delta[draws].mean(1), [.025, .975], method='linear').tolist(),
                    'routes': 4, 'bootstrap_replicates': 10000, 'bootstrap_seed': 17,
                    'resampling_unit': 'complete route mean', 'estimator': 'equal weight per route',
                    'positive_routes': int((delta > 0).sum()), 'negative_routes': int((delta < 0).sum()), 'zero_routes': int((delta == 0).sum())}
    passes = {m: all(v[b]['lpips']['route_bootstrap_95pct'][1] < 0 and v[b]['ssim']['route_bootstrap_95pct'][0] > 0
        for b in BASELINES[:3]) for m, v in comparisons.items()}
    return {'summary': means, 'per_route': per_route, 'paired_differences': comparisons,
        'development_gate': passes, 'any_development_gate_pass': any(passes.values())}


def audit(out, *, metadata_only=False):
    began = time.monotonic(); out = resolve(out); check = Checks()
    check(not torch.cuda.is_initialized(), 'CPU audit must not initialize CUDA')
    missing = [name for name in FILES.values() if not (out/name).is_file()]
    if metadata_only:
        result = {'status': 'pending_evaluation' if missing else 'ready_for_cpu_audit', 'missing': missing,
            'cuda_initialized': False, 'audit_written': False}
        print(json.dumps(result), flush=True); return result
    if missing: raise FileNotFoundError('Completed blend result required: '+str(missing))
    if (out/'audit.json').exists(): raise FileExistsError('Preserve completed audit')
    plan = json.loads((out/'plan.json').read_text()); result = json.loads((out/'results.json').read_text())
    rows = [json.loads(line) for line in (out/'rows.jsonl').read_text().splitlines() if line.strip()]
    check(result['status'] == 'complete' and result['plan'] == plan and result['rows'] == rows
        and json.loads((out/'progress.json').read_text()) == {'stage': 'complete', 'windows': 32, 'rows': 224}, 'Incomplete/mismatched result')
    check((plan['schema'], plan['source_mode'], plan['alphas'], plan['stationary_gate'], plan['baselines'],
        plan['metric_frames'], plan['bootstrap_draws'], plan['bootstrap_seed'], plan['gaussian_noise_used'])
        == ('miniworld-residual-blend-dev-v1', MODE, list(ALPHAS), False, list(BASELINES), list(range(1, 9)), 10000, 17, False), 'Fixed blend contract differs')
    check(plan['formula'] == 'round_to_even(alpha*generated+(1-alpha)*observed_frame0), uint8'
        and plan['development_tuning'] == 'Declared after inspecting residual2048 development results; no independent claim', 'Formula or development selection disclosure changed')
    check(plan['selection_is_final_test_authorization'] is False and result['device'] == 'cpu'
        and all(result[k] is False for k in ('cuda_initialized', 'overall_passed', 'test_evaluated', 'selection_is_final_test_authorization')), 'CPU/development scope overclaims')
    from benchmark_miniworld_fast_residual import SOURCES as REFERENCE_SOURCES
    expected = set(REFERENCE_SOURCES) | {'scripts/evaluate_miniworld_residual_blend.py', 'scripts/evaluate_miniworld_postprocess.py',
        'scripts/evaluate_miniworld_expanded.py', 'scripts/measure_miniworld_perceptual.py', 'scripts/summarize_miniworld_expanded.py'}
    check(set(plan['source_sha256']) == expected, 'Source inventory differs'); code_hashes(plan['source_sha256'], check)
    reference = resolve(plan['reference']['directory']); data_run = out.parent
    check(reference == resolve(plan['source']) == data_run/'deterministic-residual-evaluation-2048'
        and result['source_reference'] == plan['reference'], 'Reference source directory differs')
    ref, ref_audit, training = bind_reference(reference, plan, check)
    check(plan['results_sha256'] == digest(reference/'results.json') and plan['audit_sha256'] == digest(reference/'audit.json'), 'Source result/audit changed')
    mp = data_run/'data/manifest.json'; ip = data_run/'cache/index.json'
    check(digest(mp) == ref['plan']['manifest_sha256'] == ref_audit['source_sha256']['manifest']
        and digest(ip) == ref['plan']['cache_index_sha256'] == ref_audit['source_sha256']['cache_index'], 'Data source identity changed')
    data = {r['sample_id']: r for r in json.loads(mp.read_text())['samples']}
    ids = sorted(sid for sid, r in data.items() if r['eval_partition'] == 'dev')
    check(len(ids) == 32 and plan['samples'] == ref['plan']['samples'] and [s['sample_id'] for s in plan['samples']] == ids, 'Not fixed dev32')
    modes = (*BASELINES, *(f'residual2048_alpha{a:g}' for a in ALPHAS))
    lookup = {(r['sample_id'], r['mode']): r for r in rows}; origins = {(r['sample_id'], r['mode']): r for r in ref['rows']}
    check(len(rows) == len(lookup) == 224 and [(r['sample_id'], r['mode']) for r in rows] == [(sid, m) for sid in ids for m in modes], 'Wrong224 matrix/order')
    inputs = {r['sample_id']: r for r in ref['input_files']}
    check(ref['input_files'] == json.loads((reference/'input-files.json').read_text()) and len(inputs) == 32 and set(inputs) == set(ids), 'Reference input index differs')
    expected_raw = {f'raw/{sid}__truth.npz' for sid in ids} | {origins[sid, m]['raw_file'] for sid in ids for m in BASELINES}
    check(result['source_raw_sha256'] == {name: ref_audit['raw_artifact_sha256'][name] for name in expected_raw}
        and len(expected_raw) == 160, 'Historical raw source inventory differs')
    check(result['source_input_sha256'] == {inputs[sid]['file']: inputs[sid]['sha256'] for sid in ids}, 'Observed RGB source inventory differs')
    raw_hashes = {}; source_hashes = {}; input_hashes = {}; source_sample_hashes = {}; rescored = []; errors = {k: 0. for k in METRICS}
    torch.set_num_threads(4); metric, identity = load_metric(ROOT/'.deps/miniworld')
    check(identity == result['metric'] == ref['metric'], 'Metric backbone/weight changed')

    def read_source(name, field):
        check(digest(reference/name) == result['source_raw_sha256'][name] == ref_audit['raw_artifact_sha256'][name], 'Historical raw bytes changed')
        values = read_npz(reference/name); value = values[field]
        check(value.dtype == np.uint8 and value.shape == (9, 256, 448, 3), 'Historical RGB shape/type differs')
        source_hashes[name] = digest(reference/name); return value

    for number, sid in enumerate(ids, 1):
        d = data[sid]; check(d['eval_partition'] == 'dev' and d['split'] == 'val', 'Only dev payload allowed')
        source = mp.parent/d['file']; check(digest(source) == d['sha256'], 'Actual recorded dev NPZ changed')
        raw = read_npz(source); source_sample_hashes[d['file']] = d['sha256']
        record = inputs[sid]; input_path = reference/record['file']
        check(digest(input_path) == record['sha256'] == ref_audit['input_artifact_sha256'][record['file']], 'Saved current observation changed')
        observed = read_npz(input_path)
        check(set(observed) == {'condition', 'initial_latent', 'observed_rgb'}, 'No Gaussian/labels in saved current observations')
        current = observed['observed_rgb']; input_hashes[record['file']] = record['sha256']
        check(current.dtype == np.uint8 and current.shape == (256, 448, 3) and raw['history_rgb'].shape == (4, 256, 448, 3)
            and np.array_equal(current, raw['history_rgb'][-1]), 'Blend current image is not last actual history observation')
        stamps = raw['history_timestamp_s']; cutoff = float(raw['cutoff_timestamp_s'])
        check(stamps.shape == (4,) and np.isfinite(stamps).all() and np.all(np.diff(stamps) > 0)
            and np.all(stamps <= cutoff+1e-6) and abs(stamps[-1]-cutoff) <= 1e-6, 'Future history exposure')
        truth = read_source(f'raw/{sid}__truth.npz', 'truth')
        generated = read_source(origins[sid, MODE]['raw_file'], 'prediction')
        repeat = read_source(origins[sid, 'repeat_current']['raw_file'], 'prediction')
        check(np.array_equal(truth, raw['rgb']) and np.array_equal(truth[0], current), 'Actual scoring truth/current identity differs')
        check(np.array_equal(exact_blend(generated, current, 0.), repeat)
            and np.array_equal(exact_blend(generated, current, 1.), generated), 'Declared endpoints fail exact copy controls')
        for baseline in BASELINES:
            row = lookup[sid, baseline]; original = origins[sid, baseline]
            ignored = MARKERS | {'raw_directory'}
            check({k: v for k, v in row.items() if k not in ignored} == {k: v for k, v in original.items() if k not in ignored}, 'Copied historical score/metadata differs')
            check(row['measurement_origin'] == 'audited_reference' and row['generation_timing_is_current_run'] is False
                and resolve(row['raw_directory']) == reference, 'Historical path/timing provenance differs')
            check(row['raw_sha256'] == ref_audit['raw_artifact_sha256'][row['raw_file']], 'Historical raw row hash differs')
            read_source(row['raw_file'], 'prediction')
        for alpha in ALPHAS:
            mode = f'residual2048_alpha{alpha:g}'; row = lookup[sid, mode]
            check((row['sample_id'], row['route'], row['recording_day'], row['partition'], row['alpha'], row['stationary_gate'])
                == (sid, d['route'], d['recording_day'], 'dev', alpha, False), 'Blend sample/arm metadata differs')
            check(row['measurement_origin'] == 'current_cpu_blend' and row['generation_timing_is_current_run'] is False
                and resolve(row['raw_directory']) == out and row['raw_file'] == f'raw/{sid}__{mode}.npz', 'New raw path/timing provenance differs')
            check(np.isfinite(row['postprocess_seconds']) and row['postprocess_seconds'] >= 0
                and not any(k in row for k in ('generation_seconds', 'noise_seed', 'noise_sha256', 'mixed_initialization_sha256_after_seed_clamp')),
                'CPU blend must report only blend cost and no fabricated generation/noise')
            path = out/row['raw_file']; check(digest(path) == row['raw_sha256'], 'New blend bytes changed')
            saved = read_npz(path); check(set(saved) == {'prediction'}, 'Blend raw must contain prediction only')
            prediction = saved['prediction']
            check(prediction.dtype == np.uint8 and prediction.shape == (9, 256, 448, 3)
                and np.array_equal(prediction, exact_blend(generated, current, alpha)), 'Independent blend formula differs bitwise')
            scores = score_prediction(metric, prediction, truth)
            check(scores['evaluated_frame_indices'] == row['evaluated_frame_indices'] == list(range(1, 9)), 'Observed frame entered score')
            for key in METRICS:
                difference = max(abs(scores[key]-row[key]), float(np.max(np.abs(np.asarray(scores[key+'_per_frame'])-row[key+'_per_frame']))))
                errors[key] = max(errors[key], difference); check(difference <= (2e-6 if key == 'lpips' else 1e-10), 'Independent future-frame score differs')
            rescored.append({**row, **scores}); raw_hashes[row['raw_file']] = row['raw_sha256']
        if number % 4 == 0: print(json.dumps({'audited_windows': number, 'new_rows': number*3, 'metric_max_error': errors}), flush=True)
    all_rows = [lookup[sid, m] for sid in ids for m in BASELINES]+rescored
    recomputed = recompute_summary(all_rows, plan['samples'], check)
    for key, value in recomputed.items(): compare_tree(value, result[key], check)
    check(not torch.cuda.is_initialized(), 'CPU audit initialized CUDA')
    report = {'schema': 'miniworld-residual-blend-development-audit-v1', 'status': 'passed', 'checks': check.count,
        'completed_utc': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': time.monotonic()-began,
        'windows': 32, 'rows': 224, 'copied_rows_exact': 128, 'new_metric_rows_recomputed': 96, 'future_frames_recomputed': 768,
        'blend_pixels_bitexact': 96, 'endpoint_controls_bitexact': 64, 'current_observed_history_frames_verified': 32,
        'metric_max_absolute_error': errors, 'summary_recomputed': recomputed['summary'],
        'per_route_recomputed': recomputed['per_route'], 'paired_differences_recomputed': recomputed['paired_differences'],
        'development_gate_recomputed': recomputed['development_gate'], 'any_development_gate_pass_recomputed': recomputed['any_development_gate_pass'],
        'reference_audit': {'path': str(reference/'audit.json'), 'sha256': digest(reference/'audit.json')}, 'training_audit_binding': training,
        'source_sha256': {**{k: digest(out/n) for k, n in FILES.items()}, 'manifest': digest(mp), 'cache_index': digest(ip),
            'audit_code': digest(Path(__file__)), 'audit_common': digest(Path(__file__).with_name('audit_miniworld_lora_common.py')),
            **{n: digest(Path(__file__).with_name(n)) for n in ('audit_miniworld_fast_residual.py',
                'audit_miniworld_deterministic_residual_evaluation.py', 'audit_miniworld_prior_bridge_evaluation.py')}},
        'raw_artifact_sha256': raw_hashes, 'source_raw_artifact_sha256': source_hashes,
        'source_input_artifact_sha256': input_hashes, 'source_recorded_npz_sha256': source_sample_hashes,
        'gpu_used': False, 'cuda_initialized': False, 'test_images_or_predictions_read': False, 'overall_passed': False,
        'test_authorized': False, 'gaussian_noise_used': False,
        'limitations': 'Development-dependent output tuning after viewing residual metrics, not independent confirmation or weight improvement. Three alphas and repeated development comparisons are preserved. Original strict all-three-baseline route CI gate unchanged; no test authorization. Historical raw paths are relative to source, new raw paths to this output, all with explicit directories. Only CPU blending cost measured; model generation/encoding cost remains additional. Gaussian N/A; no CUDA or model replay.'}
    save_json(out/'audit.json', report)
    print(json.dumps({k: report[k] for k in ('status', 'checks', 'elapsed_seconds', 'metric_max_absolute_error', 'development_gate_recomputed')}), flush=True)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--metadata-only', action='store_true'); args = p.parse_args(); audit(args.out, metadata_only=args.metadata_only)
