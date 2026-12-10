"""CPU audit of saved serial/RoPE-table-cached residual schedules on four dev previews.

Reopen every saved parity, warmup and measured output. No model generation,
perceptual rescoring, GPU replay, test access or full-development quality claim.
Failed runs receive a failure-evidence record, never a passed parity audit.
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
from audit_miniworld_deterministic_residual_evaluation import MODE, compare_tree
from audit_miniworld_fast_residual import (
    bind_reference, observed_hashes, validate_raw, validate_run_timing, COMPILE_SETTINGS,
)
from audit_miniworld_fast_warm import comparison
from measure_miniworld_perceptual import save_json

ARMS = ('serial_bf16', 'rope_cache_bf16')
RESTORATION = ('original_DiT_parameters_unchanged', 'original_DiT_modules_restored',
    'BF16_decoder_parameters_unchanged', 'BF16_decoder_module_forwards_restored', 'BF16_decoder_cache_cleared',
    'original_rope_method_restored')


def schedule(ids):
    if len(ids) != 4 or len(set(ids)) != 4: raise ValueError('Exactly four distinct previews')
    return [dict(sample_id=sid, window_index=i, repetition=r, arm=arm, order_in_pair=j)
        for i, sid in enumerate(ids) for r in range(3)
        for j, arm in enumerate(ARMS if (i+r) % 2 == 0 else ARMS[::-1])]


def recompute_pairs(rows, arrays, ids, check):
    check([{k: row[k] for k in schedule(ids)[0]} for row in rows] == schedule(ids), 'Wrong24 interleaved order')
    lookup = {(r['sample_id'], r['repetition'], r['arm']): arrays[r['raw_file']] for r in rows}
    check(len(lookup) == 24, 'Missing independent measured outputs')
    pairs = []; repeats = []
    for sid in ids:
        for rep in range(3):
            pairs.append({'sample_id': sid, 'repetition': rep,
                **comparison(lookup[sid, rep, ARMS[1]], lookup[sid, rep, ARMS[0]])})
        for arm in ARMS:
            for rep in (1, 2):
                repeats.append({'sample_id': sid, 'arm': arm, 'repetition': rep, 'reference_repetition': 0,
                    **comparison(lookup[sid, rep, arm], lookup[sid, 0, arm])})
    return {'pairs': pairs, 'repetitions': repeats,
        'all_pairs_exact': all(r['rgb_exact'] and r['latent_exact'] for r in pairs),
        'all_repetitions_exact': all(r['rgb_exact'] and r['latent_exact'] for r in repeats)}


def recompute_summary(rows, check):
    result = {}; lookup = {(r['sample_id'], r['repetition'], r['arm']): r for r in rows}
    check(len(rows) == len(lookup) == 24, 'Require all24 measured wall records')
    for arm in ARMS:
        times = np.asarray([r['timing']['generation_seconds'] for r in rows if r['arm'] == arm])
        check(times.shape == (12,) and np.isfinite(times).all() and np.all(times >= 0), 'Wall samples invalid')
        result[arm] = {'p50_generation_s': float(np.median(times)), 'p95_generation_s': float(np.quantile(times, .95)),
            'max_generation_s': float(times.max())}
    deltas = [lookup[sid, rep, ARMS[1]]['timing']['generation_seconds']-r['timing']['generation_seconds']
        for (sid, rep, arm), r in lookup.items() if arm == ARMS[0]]
    result['paired_rope_cache_minus_serial_wall_s'] = {'median': float(np.median(deltas)),
        'min': float(min(deltas)), 'max': float(max(deltas)), 'count': len(deltas)}
    return result


def validate_rope_timing(t, arm, hashes, scale, check, *, expected_misses=0):
    check(arm in ('original_fp32', *ARMS), 'Unknown cache arm')
    validate_run_timing(t, 'original_fp32' if arm == 'original_fp32' else 'fused_bf16', hashes, scale, check)
    if arm != 'original_fp32':
        expected = 56 if arm == ARMS[1] else 0
        check(expected_misses in (0,1) and (expected_misses==0 or arm==ARMS[1]), 'Invalid lazy miss expectation')
        check(t['rope_cache_used'] is (arm == ARMS[1]) and t['rope_cache_hits'] == expected-expected_misses
            and t['rope_cache_requests'] == expected and t['rope_cache_misses'] == expected_misses
            and t['rope_cache_original_build_calls'] == expected_misses
            and t['rope_cache_delegated_calls'] == expected, 'Wrong per-call lazy miss/hit/seq3 delegation count')


def validate_cache_metadata(info, check, complete=True):
    check(info['schema'] == 'miniworld-two-frame-rope-cache-v2' and info['device'].startswith('cuda:')
        and info['setup_build_calls'] == 0, 'Wrong lazy table schema/device or eager prefill')
    check(info['construction'] == 'Lazy first real original call, with unchanged autocast/inference/math context and arguments'
        and info['table_source'] == 'Actual original _get_freqs(2,same device,start_frame=0) first return; never a three-frame slice'
        and info['three_frame_table_replaced'] is False and info['parameters_or_buffers_replaced'] is False
        and info['gpu_parity_or_speed_verified'] is False, 'Table provenance/scope differs')
    tables = info['tables']
    check(isinstance(tables,list) and len(tables) in (0,1), 'Expected at most one actual rollout precision context')
    total_bytes = 0
    for table in tables:
        key = table['key']
        check(set(key) == {'rotary_object_id','num_frames','device','start_frame','autocast_enabled','autocast_dtype',
            'inference_mode','grad_enabled','float32_matmul_precision','cuda_matmul_allow_tf32',
            'cuda_matmul_allow_fp16_reduced_precision_reduction','cuda_matmul_allow_bf16_reduced_precision_reduction'},
            'Incomplete actual precision-context key')
        check(isinstance(key['rotary_object_id'],int) and key['rotary_object_id']>0
            and (key['num_frames'],key['device'],key['start_frame']) == (2,info['device'],0)
            and key['autocast_enabled'] is True and key['autocast_dtype']=='torch.bfloat16'
            and key['inference_mode'] is True and key['grad_enabled'] is False, 'Not real BF16 inference context')
        check(key['float32_matmul_precision'] in ('highest','high','medium')
            and all(isinstance(key[k],bool) for k in ('cuda_matmul_allow_tf32',
                'cuda_matmul_allow_fp16_reduced_precision_reduction','cuda_matmul_allow_bf16_reduced_precision_reduction')),
            'Math precision setting omitted')
        check(table['shape']==[896,72] and table['dtype'] in ('torch.float32','torch.bfloat16')
            and table['returned_inference_tensors']==[True,True] and table['first_request_index']==1,
            'Lazy original return metadata differs')
        size = 4 if table['dtype']=='torch.float32' else 2
        check(table['cache_bytes']==2*896*72*size, 'Actual table bytes differ')
        total_bytes += table['cache_bytes']
    check(info['cache_bytes']==info['guard_copy_bytes']==total_bytes
        and info['original_two_frame_build_calls']==info['cache_misses']==len(tables)
        and info['cache_requests']==info['cache_hits']+info['cache_misses'], 'Lazy totals/guard-copy bytes differ')
    if complete:
        check(len(tables)==1 and all(info[k] is True for k in ('restored','model_tensors_unchanged','cached_tables_unchanged'))
            and info['cache_requests']==info['delegated_calls']==18*56
            and info['cache_hits']==18*56-1 and info['cache_misses']==1, 'Context restore or lazy total calls differ')


def outcome(result, evidence, check):
    complete = result['status'] == 'complete'
    check(result['schedule_output_equivalent_on_fixed_previews'] is complete, 'Failed run claims parity success')
    if complete:
        check(result['failure'] is None and evidence['all_pairs_exact'] and evidence['all_repetitions_exact']
            and evidence['all_prerequisites_exact'] and evidence['all_measured_latents_exact'], 'Complete run has failed parity')
        return 'passed'
    check(result['status'] in ('failed_parity', 'failed_compilation', 'failed_execution', 'failed_restoration')
        and isinstance(result['failure'], dict) and result['failure']['status'] == result['status'], 'Missing failure record')
    check(isinstance(result['failure'].get('stage'), str), 'Failure stage absent')
    return 'failure_evidence_recorded'


def audit(out, *, metadata_only=False):
    began = time.monotonic(); out = resolve(out); check = Checks()
    check(not torch.cuda.is_initialized(), 'CPU audit must not initialize CUDA')
    required = ('plan.json', 'results.json', 'progress.json')
    missing = [n for n in required if not (out/n).is_file()]
    if metadata_only:
        value = {'status': 'pending_benchmark' if missing else 'ready_for_cpu_audit', 'missing': missing,
            'cuda_initialized': False, 'audit_written': False}
        print(json.dumps(value), flush=True); return value
    if missing: raise FileNotFoundError('Finished benchmark record required: '+str(missing))
    if (out/'audit.json').exists(): raise FileExistsError('Preserve existing audit')
    plan = json.loads((out/'plan.json').read_text()); result = json.loads((out/'results.json').read_text())
    complete = result['status'] == 'complete'; rows = result['rows']; ids = plan['preview_ids']
    check(result['plan'] == plan and plan['schema'] == 'miniworld-rope-cache-residual-benchmark-v2', 'Wrong plan/schema')
    for record in (plan, result):
        check(all(record[k] is False for k in ('overall_passed', 'test_evaluated',
            'selection_is_final_test_authorization', 'paired_noise_comparable')), 'Diagnostic scope overclaims')
    check(result['quality_gate_passed'] is False and result['whole_pipeline_speed_verified'] is False, 'Four previews cannot establish quality/full speed')
    check((plan['arms'], plan['repetitions'], plan['warmups_per_arm'], plan['original_FP32_exact_prerequisites'],
        plan['serial_BF16_latent_exact_prerequisites'], plan['rope_cache_BF16_RGB_latent_exact_prerequisites'], plan['time'], plan['model_forward_calls'], plan['gaussian_noise_used'],
        plan['teacher_prefix'], plan['RMS_pairs'], plan['compile_settings'])
        == (list(ARMS), 3, 2, 4, 4, 4, .5, 2, False, False, 29, COMPILE_SETTINGS), 'Fixed benchmark contract differs')
    check(plan['one_fusion_context_and_one_decoder_shared_across_arms'] is True and plan['LoRA_merged'] is False
        and plan['schedule'] == schedule(ids) and plan['warmup_sample'] == ids[0]
        and plan['rope_cache_policy']=='Lazy original first-call return, complete autocast/inference/matmul context key; no eager prefill', 'Shared precision/order differs')
    check(json.loads((out/'progress.json').read_text()) == {'stage': result['status'], 'completed': len(rows), 'total': 24}, 'Progress disagrees')
    from benchmark_miniworld_rope_cached_residual_v2 import SOURCES
    check(set(plan['code_sha256']) == set(SOURCES), 'Source inventory differs'); code_hashes(plan['code_sha256'], check)
    reference = resolve(plan['reference']['directory']); data_run = out.parent
    check(reference == data_run/'deterministic-residual-evaluation-2048', 'Wrong reference')
    ref, ref_audit, training = bind_reference(reference, plan, check)
    mp = data_run/'data/manifest.json'; ip = data_run/'cache/index.json'
    manifest = json.loads(mp.read_text()); index = json.loads(ip.read_text())
    check(digest(mp) == plan['manifest_sha256'] == ref['plan']['manifest_sha256'] == ref_audit['source_sha256']['manifest']
        and digest(ip) == plan['cache_index_sha256'] == ref['plan']['cache_index_sha256'] == ref_audit['source_sha256']['cache_index'], 'Data changed')
    check(digest(ROOT/'weights/miniworld/Wan2.2_VAE.pth') == plan['vae_sha256'] == index['identity']['vae_sha256'], 'Original codec changed')
    data = {r['sample_id']: r for r in manifest['samples']}; cached = {r['sample_id']: r for r in index['samples']}
    dev = sorted(sid for sid, d in data.items() if d['eval_partition'] == 'dev')
    routes = sorted({data[sid]['route'] for sid in dev})
    check(len(dev) == 32 and len(routes) == 4 and ids == ref['plan']['preview_ids']
        == [min(sid for sid in dev if data[sid]['route'] == route) for route in routes], 'Not fixed four dev previews')
    origins = {r['sample_id']: r for r in ref['rows'] if r['mode'] == MODE}
    inp = {r['sample_id']: r for r in ref['input_files']}; pri = {r['sample_id']: r for r in ref['prior_encodings']}
    decoder_dir = data_run/'decoder-rms-compile'; da = json.loads((decoder_dir/'audit.json').read_text())
    check(da['status'] == 'passed' and da['source_sha256']['results.json'] == digest(decoder_dir/'results.json'), 'Decoder precision evidence changed')
    precision = json.loads((decoder_dir/'results.json').read_text())['runtime']['eager']['precision']
    check(plan['decoder_case'] == {k: precision[k] for k in ('name', 'weights', 'channels_last_3d')}, 'Different decoder case')
    if result['fresh_decoder'] is not None: check(result['fresh_decoder'] == precision, 'Fresh decoder/FP32 scale differs')
    elif complete: check(False, 'No fresh decoder record')
    reference_hashes = {}; original = {}; actual = {}; hashes = {}; raw_hashes = {}; arrays = {}; files = set(required)
    for sid in ids:
        d, c = data[sid], cached[sid]
        check(d['eval_partition'] == c['partition'] == 'dev' and d['split'] == 'val', 'Only dev payload allowed')
        check(digest(mp.parent/d['file']) == d['sha256'] and digest(ip.parent/c['file']) == c['sha256'], 'Actual data/cache changed')
        sample = torch.load(ip.parent/c['file'], map_location='cpu', weights_only=True)
        for record, key in ((inp[sid], 'input_artifact_sha256'), (pri[sid], 'prior_artifact_sha256')):
            check(digest(reference/record['file']) == record['sha256'] == ref_audit[key][record['file']], 'Actual observation/P changed')
            reference_hashes[record['file']] = record['sha256']
        actual[sid] = read_npz(reference/inp[sid]['file']); p = read_npz(reference/pri[sid]['file'])
        check(set(p) == {'static_prior'}, 'Unexpected prior fields')
        hashes[sid] = observed_hashes(actual[sid], p['static_prior'], sample, check)
        check(all(origins[sid][k] == v for k, v in hashes[sid].items()), 'Reference actual input hashes differ')
        old = origins[sid]; check(digest(reference/old['raw_file']) == old['raw_sha256']
            == ref_audit['raw_artifact_sha256'][old['raw_file']], 'Original raw changed')
        original[sid] = read_npz(reference/old['raw_file']); validate_raw(original[sid], actual[sid]['initial_latent'], check)
        reference_hashes[old['raw_file']] = old['raw_sha256']

    timing_count = 0; totals = {k:0 for k in ('cache_hits','cache_requests','cache_misses','delegated_calls','original_two_frame_build_calls')}
    def read_output(row, expected):
        check(row['raw_file'] == expected and expected not in arrays and digest(out/expected) == row['raw_sha256'], 'Output path/bytes/uniqueness differs')
        raw = read_npz(out/expected); validate_raw(raw, actual[row['sample_id']]['initial_latent'], check)
        raw_hashes[expected] = row['raw_sha256']; arrays[expected] = raw
        return raw
    def timing(row, arm, *, expected_misses=0):
        nonlocal timing_count
        sid = row['sample_id']; t = row['timing']
        validate_rope_timing(t, arm, hashes[sid], precision['scale'], check,expected_misses=expected_misses)
        timing_count += 1
        for context_key,timing_key in (('cache_hits','rope_cache_hits'),('cache_requests','rope_cache_requests'),
                ('cache_misses','rope_cache_misses'),('delegated_calls','rope_cache_delegated_calls'),
                ('original_two_frame_build_calls','rope_cache_original_build_calls')):
            totals[context_key]+=t.get(timing_key,0)
    def stored(filename, value, needed):
        if (out/filename).is_file():
            saved = json.loads((out/filename).read_text())
            # The exception handler preserves the latest in-memory runtime;
            # a failed call can interrupt the next runtime.json checkpoint.
            if filename == 'runtime.json' and not complete:
                check(all(k in value and value[k] == v for k, v in saved.items()), 'Saved partial runtime differs')
            else: check(saved == value, 'Saved index/runtime differs')
            files.add(filename)
        else: check(not needed, 'Missing completed index/runtime')

    prerequisites = []; fp32 = result['FP32_parity']; bf16 = result['serial_BF16_parity']; rope_parity = result['rope_cache_BF16_parity']
    for records, name, arm, suffix, need_rgb in ((fp32, 'fp32-parity.json', 'original_fp32', 'original_fp32', True),
            (bf16, 'serial-bf16-parity.json', ARMS[0], 'serial_bf16', False),
            (rope_parity, 'rope-cache-bf16-parity.json', ARMS[1], 'rope_cache_bf16', True)):
        check([r['sample_id'] for r in records] == ids[:len(records)] and len(records) <= 4, 'Prerequisite order differs')
        stored(name, records, complete or bool(records))
        for row in records:
            sid = row['sample_id']; raw = read_output(row, f'parity/{sid}__{suffix}.npz')
            control = arrays[f'parity/{sid}__serial_bf16.npz'] if arm == ARMS[1] else original[sid]
            comp = comparison(raw, control); compare_tree(comp, {k: row[k] for k in comp}, check); timing(row, arm)
            if arm == 'original_fp32': check(row['reference_raw_sha256'] == origins[sid]['raw_sha256'], 'FP32 comparison source differs')
            prerequisites.append(comp['latent_exact'] and (comp['rgb_exact'] if need_rgb else True))

    runtime = result['runtime']; stored('runtime.json', runtime, complete)
    if 'rope_cache' in runtime: validate_cache_metadata(runtime['rope_cache'], check, complete)
    elif complete: check(False, 'Missing cache context evidence')
    fusion = runtime.get('fusion'); warmups = runtime.get('warmups', [])
    if fusion is not None:
        check(fusion['count'] == len(fusion['pairs']) == 29 and len({p[k] for p in fusion['pairs'] for k in ('norm', 'silu')}) == 58
            and fusion['fullgraph'] is True and fusion['dynamic'] is False and fusion['options'] == {'triton.cudagraphs': False}, 'Fusion configuration differs')
    if complete: check(fusion is not None and len(warmups) == 4, 'Shared compilation/warmups missing')
    for key in ('fresh_decoder_load_seconds', 'fusion_setup_seconds', 'rope_cache_setup_seconds'):
        if key in runtime: check(np.isfinite(runtime[key]) and runtime[key] >= 0, 'Negative/nonfinite setup time')
        elif complete: check(False, 'Setup timing omitted')
    warm_graphs = runtime.get('graphs_after_warmup'); previous_graphs = runtime.get('graphs_before_warmup')
    for i, row in enumerate(warmups):
        check((row['sample_id'], row['arm'], row['warmup_index'], row['cold_configuration_call'])
            == (ids[0], ARMS[i//2], i%2, i%2 == 0), 'Warmup identity/order differs')
        read_output(row, f'warmup/{row["arm"]}__{i%2}.npz')
        timing(row, row['arm'],expected_misses=int(row['arm']==ARMS[1] and i%2==0))
        check(row['graphs_before'] == previous_graphs and isinstance(row['graphs_after'], int)
            and row['graphs_after'] >= previous_graphs, 'Warmup compiler chronology differs')
        previous_graphs = row['graphs_after']
        check(np.isfinite(row['outer_wall_including_validation_conversion_seconds'])
            and row['outer_wall_including_validation_conversion_seconds'] >= row['timing']['generation_seconds'], 'Outer warmup wall omits inner generation')
    if complete:
        check(warm_graphs == previous_graphs == runtime['graphs_after_steady'] and warm_graphs > runtime['graphs_before_warmup'], 'Missing/new steady compilation')
        for key in ('compiler_counters_after_warmup', 'compiler_counters_after_steady'):
            check(runtime[key]['stats']['unique_graphs'] == warm_graphs, 'Compiler aggregate differs')
        check(isinstance(runtime['compiler_phase_times_after_warmup'], str) and bool(runtime['compiler_phase_times_after_warmup']), 'No compile phase evidence')
    expected_schedule = schedule(ids)
    check([{k: row[k] for k in expected_schedule[0]} for row in rows] == expected_schedule[:len(rows)] and len(rows) <= 24, 'Measured interleaving differs')
    if (out/'rows.jsonl').is_file():
        check([json.loads(x) for x in (out/'rows.jsonl').read_text().splitlines() if x.strip()] == rows, 'Measured log differs'); files.add('rows.jsonl')
    else: check(not rows and not complete, 'Missing measured log')
    measured_latents = []
    for row in rows:
        sid = row['sample_id']; check(row['route'] == data[sid]['route'], 'Wrong route')
        raw = read_output(row, f'raw/{sid}__{row["arm"]}__repeat{row["repetition"]}.npz'); timing(row, row['arm'])
        comp = comparison(raw, original[sid]); compare_tree(comp, row['vs_original_FP32'], check)
        measured_latents.append(comp['latent_exact'])
        if complete: check(row['graphs_before'] == row['graphs_after'] == warm_graphs, 'Measured call compiled new graph')
    repeats = {}; summary = {}
    if len(rows) == 24:
        repeats = recompute_pairs(rows, arrays, ids, check)
        summary = recompute_summary(rows, check)
        if result['repeat_parity']: compare_tree(repeats, result['repeat_parity'], check)
        if result['summary']: compare_tree(summary, result['summary'], check)
    stored('repeat-parity.json', result['repeat_parity'], complete)
    restoration = result['restoration']
    if complete: check(set(restoration) == set(RESTORATION) and all(v is True for v in restoration.values()), 'Restoration failed')
    for name, key in (('dit-parameter-versions.json', RESTORATION[0]), ('decoder-parameter-versions.json', RESTORATION[2])):
        if (out/name).is_file():
            versions = json.loads((out/name).read_text()); files.add(name)
            check(set(versions) == {'before', 'after'} and bool(versions['before']) and restoration[key] is (versions['before'] == versions['after']), 'Parameter restoration log disagrees')
            check(all(len(v) == 3 and isinstance(v[0], str) and isinstance(v[1], int) and isinstance(v[2], int)
                for values in versions.values() for v in values), 'Invalid parameter version record')
        else: check(not complete, 'Missing completed parameter evidence')
    evidence = {**repeats, 'all_pairs_exact': repeats.get('all_pairs_exact', False),
        'all_repetitions_exact': repeats.get('all_repetitions_exact', False),
        'all_prerequisites_exact': len(fp32) == len(bf16) == len(rope_parity) == 4 and all(prerequisites),
        'all_measured_latents_exact': len(measured_latents) == 24 and all(measured_latents)}
    status = outcome(result, evidence, check)
    if complete:
        check(len(raw_hashes) == timing_count == 40 and len(reference_hashes) == 12, 'Missing full output/timing evidence')
        check(all(value==runtime['rope_cache'][key] for key,value in totals.items()), 'Context counters do not match all40 call records')
    check(not torch.cuda.is_initialized(), 'CPU audit initialized CUDA')
    report = {'schema': 'miniworld-rope-cache-residual-benchmark-audit-v2', 'status': status,
        'completed_utc': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': time.monotonic()-began, 'checks': check.count,
        'benchmark_status': result['status'], 'windows': 4, 'measured_outputs': len(rows), 'timing_records_checked': timing_count,
        'fp32_parity_outputs': len(fp32), 'bf16_latent_parity_outputs': len(bf16), 'rope_cache_exact_parity_outputs': len(rope_parity), 'saved_warmup_outputs': len(warmups),
        'pairs_recomputed': repeats.get('pairs', []), 'repetitions_recomputed': repeats.get('repetitions', []),
        'parity_passed': complete, 'evidence': evidence, 'summary_recomputed': summary, 'failure': result['failure'],
        'restoration_runtime_record': restoration, 'rope_cache_runtime_record': runtime.get('rope_cache'), 'compiler_runtime_record': {k: v for k, v in runtime.items() if k.startswith('graphs_')},
        'training_audit_binding': training, 'reference_audit_sha256': digest(reference/'audit.json'),
        'decoder_audit_sha256': digest(decoder_dir/'audit.json'),
        'source_sha256': {**{n: digest(out/n) for n in files}, 'manifest': digest(mp), 'cache_index': digest(ip),
            'audit_code': digest(Path(__file__)), 'audit_common': digest(ROOT/'scripts/audit_miniworld_lora_common.py'),
            **{n: digest(ROOT/'scripts'/n) for n in ('audit_miniworld_fast_residual.py', 'audit_miniworld_fast_warm.py',
                'audit_miniworld_deterministic_residual_evaluation.py', 'audit_miniworld_prior_bridge_evaluation.py')}},
        'raw_artifact_sha256': raw_hashes, 'reference_artifact_sha256': reference_hashes,
        'gpu_used': False, 'cuda_initialized': False, 'test_images_or_predictions_read': False,
        'overall_passed': False, 'test_authorized': False, 'quality_gate_passed': False, 'whole_pipeline_speed_verified': False,
        'paired_noise_comparable': False,
        'limitations': 'Only four fixed development previews. Exactness is independently checked from every saved output for serial versus actual-device RoPE-table caching, not BF16 versus FP32 RGB. No LPIPS rescoring or full-data quality gate. Synchronized serial generation wall is recomputed; no event sum substitutes wall time. Context installation does not prefill. Original first real BF16/inference call constructs the table and guard copies inside the first cached warmup; subsequent calls reuse only that exact precision context. Causal encoders, conversion/transfer and setup remain excluded. Parameter object/version snapshots and module/cache/compile/finite flags are runtime/source evidence, not independent GPU replay; unclamped RGB is not saved. A failure record verifies retained artifacts and reported exception, not independently observed GPU failure; failed runs never receive parity_passed or passed status.'}
    save_json(out/'audit.json', report)
    print(json.dumps({k: report[k] for k in ('status', 'checks', 'elapsed_seconds', 'measured_outputs', 'parity_passed', 'summary_recomputed')}), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--metadata-only', action='store_true'); args = parser.parse_args()
    audit(args.out, metadata_only=args.metadata_only)
