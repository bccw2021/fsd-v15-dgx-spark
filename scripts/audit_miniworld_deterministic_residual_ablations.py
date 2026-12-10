"""Independent CPU numerical audit of residual UVE/motion ablations.

Correct32 is copied exactly; recompute96x8 future image metrics, four FP32
controls, actual32multiarm inputs/current priors and four-route paired CIs.
No model inference, CUDA, sealed-test payload or final quality authorization.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time
import numpy as np
import torch

from audit_miniworld_lora_common import ROOT, Checks, digest, resolve, code_hashes
from audit_miniworld_prior_bridge_evaluation import arrsha, read_npz, MARKERS
from audit_miniworld_deterministic_residual_evaluation import MODE, compare_tree, input_hashes, validate_timing
from audit_miniworld_fast_residual import bind_reference, observed_hashes, validate_raw, validate_run_timing
from audit_miniworld_image_strong_steps import validate_parity
from evaluate_miniworld_lora_ablations import sample_provenance
from measure_miniworld_perceptual import load_metric, save_json
from evaluate_miniworld_expanded import score_prediction

ARMS = ('zero_uve', 'wrong_uve', 'zero_motion')
METRICS = ('lpips', 'ssim', 'psnr_db')
INPUT_KEYS = {'correct_condition', 'zero_uve_condition', 'wrong_uve_condition', 'zero_motion_condition', 'initial_latent', 'observed_rgb'}
FILES = {'plan': 'plan.json', 'results': 'results.json', 'rows': 'rows.jsonl', 'progress': 'progress.json',
    'inputs': 'input-files.json', 'prior_encodings': 'prior-encodings.json', 'parity': 'parity.json'}


def donors_from_identity(ids, data, check):
    def day(sid):
        match = re.search(r'\|(\d{4}-\d{2}-\d{2})--', data[sid]['route'])
        return match.group(1) if match else None
    result = {}
    for sid in sorted(ids):
        check(data[sid]['eval_partition'] == 'dev' and data[sid]['split'] == 'val', 'Donor pool must be dev only')
        eligible = sorted(other for other in ids if data[other]['route'] != data[sid]['route'])
        different_day = [other for other in eligible if day(sid) is not None and day(other) is not None and day(sid) != day(other)]
        if different_day: eligible = different_day
        check(bool(eligible), 'No different-route donor')
        result[sid] = eligible[int.from_bytes(hashlib.sha256(f'17\0{sid}'.encode()).digest()[:8], 'big') % len(eligible)]
    return result


def validate_interventions(actual, old, prior, old_prior, recipient, donor, check):
    check(set(actual) == INPUT_KEYS and set(old) == {'condition', 'initial_latent', 'observed_rgb'}, 'No Gaussian or labels in actual inputs')
    check(np.array_equal(actual['initial_latent'], old['initial_latent'])
        and np.array_equal(actual['observed_rgb'], old['observed_rgb']) and np.array_equal(prior, old_prior),
        'Recipient independent seed/current RGB/current prior changed')
    conditions = {arm: actual[arm+'_condition'] for arm in ('correct', *ARMS)}
    c, z, w, m = (conditions[arm] for arm in ('correct', *ARMS))
    check(all(v.dtype == np.float32 and v.shape == (1, 3, 1105, 16, 28) and np.isfinite(v).all() for v in conditions.values()), 'Condition shape/finite/precision differs')
    check(np.array_equal(c, old['condition']), 'Correct CUDA condition differs from independently audited actual input')
    own = {'condition': c, 'initial_latent': actual['initial_latent'], 'observed_rgb': actual['observed_rgb']}
    hashes = observed_hashes(own, prior, recipient, check)
    check(np.array_equal(c[:, :, :720], z[:, :, :720]) and np.array_equal(c[:, :, :720], w[:, :, :720]), 'UVE ablation changed recipient pose')
    check(np.count_nonzero(z[:, :, 720:]) == 0 and np.array_equal(c[:, :, 1104:], w[:, :, 1104:]), 'Zero/wrong validity differs')
    check(np.array_equal(w[:, :, 720:1104], np.repeat(donor['uve_features'][-1:].numpy()[None], 3, axis=1)), 'Wrong UVE is not donor last observed feature')
    check(np.array_equal(c[:, :, 720:], m[:, :, 720:]) and np.array_equal(c[:, :1, :720], m[:, :1, :720])
        and np.array_equal(m[:, :, :720], np.repeat(m[:, :1, :720], 3, axis=1)), 'Zero motion changed UVE or failed to repeat actual current pose')
    changes = {'wrong_uve_feature_max_abs_difference': float(np.max(np.abs(c[:, :, 720:1104]-w[:, :, 720:1104]))),
        'zero_motion_pose_max_abs_difference': float(np.max(np.abs(c[:, :, :720]-m[:, :, :720]))), 'other_controlled_channels_exact': True}
    return conditions, hashes, changes


def recompute_summary(rows, samples, check):
    ids = {s['sample_id'] for s in samples}; routes = sorted({s['route'] for s in samples}); modes = (MODE, *(MODE+'__'+a for a in ARMS))
    check(len(ids) == len(samples) == 32 and len(routes) == 4
        and all(sum(s['route'] == r for s in samples) == 8 for r in routes), 'Require four eight-window dev routes')
    check(len(rows) == 128 and len({(r['sample_id'], r['mode']) for r in rows}) == 128
        and {(r['sample_id'], r['mode']) for r in rows} == {(sid, m) for sid in ids for m in modes}, 'Main128 coverage differs')
    means = {m: {route: {k: float(np.mean([r[k] for r in rows if r['mode'] == m and r['route'] == route]))
        for k in METRICS} for route in routes} for m in modes}
    summary = {m: {k: float(np.mean([means[m][r][k] for r in routes])) for k in METRICS} for m in modes}
    paired = {}
    for mode in modes[1:]:
        paired[mode] = {}
        for key in METRICS:
            delta = np.array([means[mode][r][key]-means[MODE][r][key] for r in routes])
            draws = np.random.default_rng(17).integers(0, 4, (10000, 4))
            paired[mode][key] = {'route_equal_mean': float(delta.mean()),
                'route_bootstrap_95pct': np.quantile(delta[draws].mean(1), [.025, .975]).tolist(),
                'routes': 4, 'bootstrap_replicates': 10000, 'bootstrap_seed': 17, 'resampling_unit': 'complete route mean',
                'estimator': 'equal weight per route', 'positive_routes': int((delta > 0).sum()),
                'negative_routes': int((delta < 0).sum()), 'zero_routes': int((delta == 0).sum()), 'per_route': dict(zip(routes, delta.tolist()))}
    timing = {m: {k: {'p50': float(np.median([r[k] for r in rows if r['mode'] == m])),
        'p95': float(np.percentile([r[k] for r in rows if r['mode'] == m], 95)),
        'max': float(max(r[k] for r in rows if r['mode'] == m))} for k in ('generation_seconds', 'model_seconds',
            'decode_seconds', 'prior_encode_seconds', 'condition_seconds', 'standalone_inference_seconds_including_prior_encode')} for m in modes[1:]}
    return {'summary': summary, 'per_route': means, 'ablation_minus_correct': paired, 'timing_seconds': timing}


def audit(out, *, metadata_only=False):
    began = time.monotonic(); check = Checks(); out = resolve(out)
    check(not torch.cuda.is_initialized(), 'CPU audit must not initialize CUDA')
    missing = [name for name in FILES.values() if not (out/name).is_file()]
    if metadata_only:
        result = {'status': 'pending_evaluation' if missing else 'ready_for_cpu_audit', 'missing': missing,
            'cuda_initialized': False, 'audit_written': False}
        print(json.dumps(result), flush=True); return result
    if missing: raise FileNotFoundError('Completed residual ablation evaluation required: '+str(missing))
    if (out/'audit.json').exists(): raise FileExistsError('Preserve existing audit evidence')
    plan = json.loads((out/'plan.json').read_text()); result = json.loads((out/'results.json').read_text())
    rows = [json.loads(x) for x in (out/'rows.jsonl').read_text().splitlines() if x.strip()]
    check(result['status'] == 'complete' and result['plan'] == plan and result['rows'] == rows, 'Results/plan/log differ')
    check(json.loads((out/'progress.json').read_text()) == {'stage': 'complete', 'rows': 128, 'reused_rows': 32, 'new_rows': 96, 'parity_windows': 4}, 'Incomplete evaluation')
    check((plan['schema'], plan['cohort'], plan['correct_mode'], plan['arms'], plan['reused_rows'], plan['new_rows'], plan['total_rows'], plan['metric_frames'])
        == ('miniworld-deterministic-residual-ablations-v1', 'newdev32', MODE, list(ARMS), 32, 96, 128, list(range(1, 9))), 'Wrong fixed matrix')
    check((plan['time'], plan['model_forward_calls'], plan['gaussian_noise_used'], plan['teacher_prefix'], plan['sampling_steps'],
        plan['cfg'], plan['scale'], plan['vae_dtype'], plan['bootstrap_draws'], plan['bootstrap_seed'], plan['parity_windows'])
        == (.5, 2, False, False, None, 1., .01, 'float32', 10000, 17, 4), 'Inference/bootstrap contract differs')
    for value in (plan, result):
        check(all(value[k] is False for k in ('overall_passed', 'test_evaluated', 'selection_is_final_test_authorization', 'paired_noise_comparable')),
            'Ablation must not authorize final/test or fabricate paired noise')
    check('development_quality_gate' not in result, 'Conditional128 matrix has no all-baseline gate')
    from evaluate_miniworld_deterministic_residual_ablations import SOURCES
    check(set(plan['code_sha256']) == set(SOURCES), 'Source inventory differs'); code_hashes(plan['code_sha256'], check)
    data_run = out.parent; reference = resolve(plan['reference']['directory'])
    check(reference == data_run/'deterministic-residual-evaluation-2048', 'Wrong fixed audited reference')
    ref, ref_audit, training = bind_reference(reference, plan, check)
    mp = data_run/'data/manifest.json'; ip = data_run/'cache/index.json'
    manifest = json.loads(mp.read_text()); cache_index = json.loads(ip.read_text())
    check(digest(mp) == plan['manifest_sha256'] == ref['plan']['manifest_sha256'] == ref_audit['source_sha256']['manifest']
        and digest(ip) == plan['cache_index_sha256'] == ref['plan']['cache_index_sha256'] == ref_audit['source_sha256']['cache_index'], 'Data identity changed')
    check(digest(ROOT/'weights/miniworld/Wan2.2_VAE.pth') == plan['vae_sha256'] == cache_index['identity']['vae_sha256'], 'FP32 VAE source changed')
    data = {r['sample_id']: r for r in manifest['samples']}; cached = {r['sample_id']: r for r in cache_index['samples']}
    ids = sorted(sid for sid, r in data.items() if r['eval_partition'] == 'dev')
    check(len(ids) == 32 and plan['samples'] == ref['plan']['samples'] and [r['sample_id'] for r in plan['samples']] == ids, 'Not fixed newdev32')
    previews = [min(sid for sid in ids if data[sid]['route'] == route) for route in sorted({data[sid]['route'] for sid in ids})]
    check(len(previews) == 4 and plan['preview_ids'] == ref['plan']['preview_ids'] == previews, 'Fixed preview identity differs')
    origins = {r['sample_id']: r for r in ref['rows'] if r['mode'] == MODE}; lookup = {(r['sample_id'], r['mode']): r for r in rows}
    check(len(origins) == 32 and len(lookup) == len(rows) == 128
        and [(r['sample_id'], r['mode']) for r in rows] == [(sid, MODE) for sid in ids]+[(sid, MODE+'__'+arm) for sid in ids for arm in ARMS], 'Declared128 order/coverage differs')
    for sid, original in origins.items():
        row = lookup[sid, MODE]
        check({k: v for k, v in row.items() if k not in MARKERS} == {k: v for k, v in original.items() if k not in MARKERS}, 'Copied correct row changed')
        check(row['measurement_origin'] == 'copied_audited_residual_correct' and row['generation_timing_is_current_run'] is False
            and row['reference_provenance'] == plan['reference'], 'Correct timing must be historical')
    copied = {r['raw_file'] for r in origins.values()} | {f'raw/{sid}__truth.npz' for sid in ids}
    check(len(plan['reference_artifact_hashes']) == 64
        and {r['file']: r['sha256'] for r in plan['reference_artifact_hashes']} == {name: ref_audit['raw_artifact_sha256'][name] for name in copied}, 'Copy inventory differs')
    raw_hashes = {}; input_hashes_out = {}; prior_hashes = {}; reference_hashes = {}
    for name in copied:
        value = ref_audit['raw_artifact_sha256'][name]
        check(digest(out/name) == digest(reference/name) == value, 'Correct/truth copied bytes differ'); raw_hashes[name] = value
    inputs = json.loads((out/'input-files.json').read_text()); priors = json.loads((out/'prior-encodings.json').read_text())
    check(inputs == result['input_files'] and priors == result['prior_encodings'], 'Actual input indices disagree')
    inp = {r['sample_id']: r for r in inputs}; enc = {r['sample_id']: r for r in priors}
    old_inp = {r['sample_id']: r for r in ref['input_files']}; old_enc = {r['sample_id']: r for r in ref['prior_encodings']}
    check(len(inputs) == len(priors) == 32 and [r['sample_id'] for r in inputs] == [r['sample_id'] for r in priors] == ids, 'Actual input32/P32 coverage differs')
    samples = {}; provenance = {}; inv = {'data_rows': data, 'cache_rows': cached}
    for sid in ids:
        d, c = data[sid], cached[sid]
        check(d['eval_partition'] == c['partition'] == 'dev' and d['split'] == 'val', 'Nondev payload forbidden')
        check(digest(mp.parent/d['file']) == d['sha256'] and digest(ip.parent/c['file']) == c['sha256'], 'Source/cache changed')
        sample = torch.load(ip.parent/c['file'], map_location='cpu', weights_only=True); samples[sid] = sample
        t = sample['history_timestamp_s'].numpy(); can = sample['history_speed_timestamp_s'].numpy(); speed = sample['history_speed_mps'].numpy(); cutoff = float(sample['cutoff_timestamp_s'])
        check(t.shape == can.shape == speed.shape == (4,) and all(np.isfinite(v).all() for v in (t, can, speed))
            and np.all(np.diff(t) > 0) and np.all(np.diff(can) >= 0) and np.all(t <= cutoff+1e-6)
            and abs(t[-1]-cutoff) <= 1e-6 and np.all(t-can >= -1e-6) and np.all(t-can <= .1+1e-6), 'Future/stale observation')
        check(tuple(sample['uve_features'].shape) == (4, 384, 16, 28) and torch.isfinite(sample['uve_features']).all().item(), 'Invalid observed UVE')
        provenance[sid] = sample_provenance(sample, inv); check(provenance[sid] == plan['samples'][ids.index(sid)], 'Sample provenance changed')
    donors = donors_from_identity(ids, data, check); check(donors == plan['donors'], 'Predeclared donor mapping differs')
    parity = json.loads((out/'parity.json').read_text()); check(parity == {'status': 'passed', 'rows': result['parity']}
        and [r['sample_id'] for r in parity['rows']] == previews, 'Four correct controls incomplete')
    parity_by_id = {r['sample_id']: r for r in parity['rows']}
    torch.set_num_threads(4); metric, identity = load_metric(ROOT/'.deps/miniworld')
    check(identity == result['metric'] == ref['metric'], 'Metric/weight identity differs')
    errors = {k: 0. for k in METRICS}; rescored = []; interventions = []
    for number, sid in enumerate(ids, 1):
        sample = samples[sid]; donor = donors[sid]; record = inp[sid]; p_record = enc[sid]
        check(record['donor'] == provenance[donor] and donor != sid and data[donor]['route'] != data[sid]['route']
            and record['gaussian_noise_used'] is False, 'Donor or no-Gaussian metadata differs')
        for own, old, group in ((record, old_inp[sid], 'input_artifact_sha256'), (p_record, old_enc[sid], 'prior_artifact_sha256')):
            check(digest(out/own['file']) == own['sha256'], 'Actual observation/P file changed')
            check(digest(reference/old['file']) == old['sha256'] == ref_audit[group][old['file']], 'Audited reference input/P changed')
            reference_hashes[old['file']] = old['sha256']
        check(record['reference_input_sha256'] == old_inp[sid]['sha256'] and p_record['reference_prior_sha256'] == old_enc[sid]['sha256'], 'Reference input/P index differs')
        actual = read_npz(out/record['file']); old = read_npz(reference/old_inp[sid]['file'])
        prior_data = read_npz(out/p_record['file']); old_prior = read_npz(reference/old_enc[sid]['file'])
        check(set(prior_data) == set(old_prior) == {'static_prior'}, 'Unexpected prior fields')
        prior = prior_data['static_prior']
        cond, correct_hashes, changes = validate_interventions(actual, old, prior, old_prior['static_prior'], sample, samples[donor], check)
        check(changes == record['condition_checks'] and all(origins[sid][k] == v for k, v in correct_hashes.items()), 'Logged controls or correct input hashes changed')
        seed = actual['initial_latent']; rgb = actual['observed_rgb']; error = float(np.max(np.abs(prior[:, :, :1]-seed)))
        check(error == p_record['prior_seed_max_abs_error'] and error <= .02 and p_record['seed_causality_tolerance'] == .02
            and p_record['repeated_raw_frames'] == 9 and p_record['observed_rgb_sha256'] == arrsha(rgb)
            and p_record['prior_sha256'] == arrsha(prior) and p_record['observed_seed_sha256'] == arrsha(seed), 'Prior/current RGB/seed provenance differs')
        check(set(record['condition_metadata']) == set(record['condition_seconds']) == {'correct', *ARMS}
            and all(np.isfinite(v) and v >= 0 for v in record['condition_seconds'].values())
            and np.isfinite(p_record['prior_encode_seconds']) and p_record['prior_encode_seconds'] >= 0, 'Condition/prior cost records invalid')
        for arm in ('correct', *ARMS):
            meta = record['condition_metadata'][arm]
            check(all(meta[k] == v for k, v in provenance[sid]['causal_speed'].items())
                and meta['units_per_meter'] == (0. if arm == 'zero_motion' else .01)
                and meta['query_offsets_s'] == [i/10 for i in range(9)]
                and meta['feature_mode'] == {'correct': 'correct', 'zero_uve': 'zero', 'wrong_uve': 'wrong', 'zero_motion': 'correct'}[arm], 'Recipient speed/condition semantics changed')
        if sid in parity_by_id:
            p = parity_by_id[sid]
            check(p['input_file_sha256'] == record['sha256'] and p['prior_file_sha256'] == p_record['sha256']
                and p['reference_raw_sha256'] == origins[sid]['raw_sha256'] and digest(out/p['raw_file']) == p['raw_sha256'], 'Parity source/hash changed')
            validate_parity(p, read_npz(out/p['raw_file']), read_npz(out/origins[sid]['raw_file']), check)
            validate_run_timing(p['timing'], 'original_fp32', correct_hashes, None, check); raw_hashes[p['raw_file']] = p['raw_sha256']
        truth = read_npz(out/f'raw/{sid}__truth.npz')['truth']; check(np.array_equal(truth, sample['rgb'].numpy()), 'Scoring truth differs')
        for arm in ARMS:
            mode = MODE+'__'+arm; row = lookup[sid, mode]
            hashes = input_hashes({'condition': cond[arm], 'initial_latent': seed}, prior)
            check(row['ablation'] == arm and row['route'] == data[sid]['route'] and row['recording_day'] == data[sid]['recording_day']
                and row['partition'] == 'dev' and row['split'] == 'val' and row['candidate_sha256'] == plan['candidate']['sha256'], 'Output candidate/cohort differs')
            check(row['donor'] == (provenance[donor] if arm == 'wrong_uve' else None)
                and row['condition_metadata'] == record['condition_metadata'][arm]
                and row['input_file_sha256'] == record['sha256'] and row['prior_file_sha256'] == p_record['sha256'], 'Arm actual input binding differs')
            check(row['condition_seconds'] == record['condition_seconds'][arm] and row['prior_encode_seconds'] == p_record['prior_encode_seconds']
                and row['measurement_origin'] == 'new_deterministic_residual_ablation' and row['generation_timing_is_current_run'] is True, 'Full arm cost or measurement origin differs')
            validate_run_timing(row, 'original_fp32', hashes, None, check); validate_timing(row, check)
            check(digest(out/row['raw_file']) == row['raw_sha256'], 'Prediction bytes changed')
            raw = read_npz(out/row['raw_file']); validate_raw(raw, seed, check)
            scores = score_prediction(metric, raw['prediction'], truth)
            check(scores['evaluated_frame_indices'] == row['evaluated_frame_indices'] == list(range(1, 9)), 'Observed frame entered metric')
            for key in METRICS:
                difference = max(abs(scores[key]-row[key]), float(np.max(np.abs(np.asarray(scores[key+'_per_frame'])-row[key+'_per_frame']))))
                errors[key] = max(errors[key], difference); check(difference <= (2e-6 if key == 'lpips' else 1e-10), 'Independent future RGB metric differs')
            rescored.append({**row, **scores}); raw_hashes[row['raw_file']] = row['raw_sha256']
        input_hashes_out[record['file']] = record['sha256']; prior_hashes[p_record['file']] = p_record['sha256']
        interventions.append({'sample_id': sid, 'donor_id': donor, **changes})
        if number % 4 == 0: print(json.dumps({'audited_windows': number, 'new_rows': 3*number, 'metric_max_error': errors}), flush=True)
    recomputed = recompute_summary([lookup[sid, MODE] for sid in ids]+rescored, plan['samples'], check)
    for key, value in recomputed.items(): compare_tree(value, result[key], check)
    check(result['bootstrap_draws'] == 10000 and result['bootstrap_seed'] == 17 and not torch.cuda.is_initialized(), 'Bootstrap scope or CPU constraint differs')
    report = {'schema': 'miniworld-deterministic-residual-ablations-audit-v1', 'status': 'passed', 'checks': check.count,
        'completed_utc': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': time.monotonic()-began,
        'windows': 32, 'rows': 128, 'new_metric_rows_recomputed': 96, 'future_frames_recomputed': 768,
        'copied_rows_exact': 32, 'byte_identical_copied_rgb_files': 64, 'parity_windows_bitexact': 4,
        'actual_input_files_verified': 32, 'timing_records_checked': 100, 'metric_max_absolute_error': errors,
        'reference_audit': {'path': str(reference/'audit.json'), 'sha256': digest(reference/'audit.json')},
        'training_audit_binding': training, 'recipient_seed_current_prior_unchanged': True,
        'gaussian_and_future_fields_absent_from_actual_inputs': True, 'interventions_verified': interventions,
        'summary_recomputed': recomputed['summary'], 'per_route_recomputed': recomputed['per_route'],
        'ablation_minus_correct_recomputed': recomputed['ablation_minus_correct'], 'timing_seconds_recomputed': recomputed['timing_seconds'],
        'source_sha256': {**{key: digest(out/name) for key, name in FILES.items()}, 'manifest': digest(mp), 'cache_index': digest(ip),
            'audit_code': digest(Path(__file__)), 'audit_common': digest(Path(__file__).with_name('audit_miniworld_lora_common.py')),
            **{name: digest(Path(__file__).with_name(name)) for name in ('audit_miniworld_fast_residual.py',
                'audit_miniworld_deterministic_residual_evaluation.py', 'audit_miniworld_prior_bridge_evaluation.py',
                'audit_miniworld_image_strong_steps.py')}},
        'raw_artifact_sha256': raw_hashes, 'input_artifact_sha256': input_hashes_out, 'prior_artifact_sha256': prior_hashes,
        'reference_observation_artifact_sha256': reference_hashes, 'gpu_used': False, 'cuda_initialized': False,
        'test_images_or_predictions_read': False, 'overall_passed': False, 'test_authorized': False, 'paired_noise_comparable': False,
        'limitations': 'Only fixed development32 and condition sensitivity; no all-baseline/final gate. Four saved parity outputs independently exact; source control flow enforces they precede96 generation, not a GPU event trace. Saved CUDA conditions checked directly; zero-motion repeats actual current pose, no CPU/CUDA Fourier equivalence claim. Donor corruption is causal relative to donor cutoff. No Gaussian/VAE/DiT regeneration. Correct32 timing historical; full measured prior+condition cost per new arm, excluded UVE/seed/CPU conversion/metric/I/O costs remain excluded.'}
    save_json(out/'audit.json', report)
    print(json.dumps({k: report[k] for k in ('status', 'checks', 'elapsed_seconds', 'metric_max_absolute_error')}), flush=True)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--metadata-only', action='store_true'); args = p.parse_args(); audit(args.out, metadata_only=args.metadata_only)
