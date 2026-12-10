"""CPU-only exact comparison of the two fixed four-DEV compiler launches.

No test directory or payload is read. This is reproducibility evidence, not a
quality or speed gate and not permission to retry a sealed-test evaluation.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'runs/miniworld-optimize-20261207'
SCHEMA = 'miniworld-deterministic-compiler-reproducibility-audit-v1'
ENTRY = 'scripts/diagnose_miniworld_partition_parity.py'
WRAPPER = 'scripts/run_miniworld_deterministic_compile.py'
MODE = 'residual2304_perceptual4_compiled_fused_bf16'
FP32 = 'residual2304_perceptual4'
RUNS = ('partition-parity-deterministic-a', 'partition-parity-deterministic-b')
HASH_FIELDS = ('condition_sha256', 'pose_sha256', 'uve_sha256', 'validity_sha256',
               'observed_seed_sha256', 'prior_sha256')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def exact(a, b):
    return (set(a) == set(b) and all(a[k].dtype == b[k].dtype and
            a[k].shape == b[k].shape and np.array_equal(a[k], b[k]) for k in a))


def validate_launch(value, run):
    expected = {'PYTHONHASHSEED': '17', 'TORCHINDUCTOR_DETERMINISTIC': '1',
        'TORCHINDUCTOR_CACHE_DIR': str(BASE / 'deterministic-compiler-cache/inductor'),
        'TRITON_CACHE_DIR': str(BASE / 'deterministic-compiler-cache/triton')}
    if not (value['schema'] == 'miniworld-deterministic-compiler-launch-v1' and
            value['status'] == 'complete' and value['environment'] == expected and
            value['inductor_deterministic'] is True and
            value['inductor_deterministic_after_entry'] is True and
            value['cuda_initialized_before_entry'] is False and
            value['entry'] == ENTRY and value['output'] == str((BASE / run).relative_to(ROOT))):
        raise AssertionError('Launch environment, actual compiler mode or output differs')
    command = shlex.split(value['command'])
    if command[1:] != [WRAPPER, Path(ENTRY).name, '--out', str((BASE / run).relative_to(ROOT))]:
        raise AssertionError('Unexpected launch command')
    if datetime.fromisoformat(value['finished_utc']) <= datetime.fromisoformat(value['created_utc']):
        raise AssertionError('Invalid launch times')


def audit(out):
    began = time.monotonic()
    out = Path(out).resolve()
    if out != BASE / 'deterministic-compiler-reproducibility':
        raise ValueError('Fixed independent DEV audit output required')
    target = out / 'audit.json'
    if target.exists():
        raise FileExistsError('Preserve completed audit')
    checks = 0
    sources = {}
    raws = {}

    def check(ok, message):
        nonlocal checks
        if not ok:
            raise AssertionError(message)
        checks += 1

    def bind(path):
        path = Path(path)
        digest = sha(path)
        key = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
        sources[key] = digest
        return digest

    def load_raw(directory, name, sid, digest):
        check(sid in ids and Path(name).name.startswith(sid + '__'), 'Non-DEV filename')
        path = (directory / name).resolve()
        check(path.is_relative_to(directory.resolve()), 'Raw path escape')
        check(sha(path) == digest, 'Raw bytes changed')
        with np.load(path, allow_pickle=False) as z:
            value = {k: z[k].copy() for k in z.files}
        check(set(value) == {'prediction', 'latents'}, 'Raw fields differ')
        check(value['prediction'].dtype == np.uint8 and value['prediction'].shape == (9, 256, 448, 3), 'RGB shape/dtype')
        check(value['latents'].dtype == np.float32 and value['latents'].shape == (1, 48, 3, 16, 28)
              and np.isfinite(value['latents']).all(), 'Latent shape/dtype/finite')
        raws[str(path.relative_to(ROOT))] = digest
        return value

    manifest = read(BASE / 'data/manifest.json')
    dev = {r['sample_id']: r for r in manifest['samples'] if r['eval_partition'] == 'dev'}
    routes = sorted({r['route'] for r in dev.values()})
    ids = [min(s for s in dev if dev[s]['route'] == r) for r in routes]
    check(len(dev) == 32 and len(ids) == 4, 'Expected four fixed DEV routes')
    bind(BASE / 'data/manifest.json')
    history = BASE / 'perceptual4-compiled-dev32'
    pilot = BASE / 'residual-perceptual-pilot-evaluation-2304'
    hp = read(history / 'plan.json')
    historical_rows = {(r['sample_id'], r['mode']): r for r in read(history / 'results.json')['rows']}
    pilot_rows = {(r['sample_id'], r['mode']): r for r in read(pilot / 'results.json')['rows']}
    audits = {}
    for directory in (history, pilot):
        prior = read(directory / 'audit.json')
        check(prior['status'] == 'passed', 'Reference audit not passed')
        for name in ('plan.json', 'results.json', 'rows.jsonl'):
            check(bind(directory / name) == prior['source_sha256'][name], 'Audited reference source changed')
        bind(directory / 'audit.json')
        audits[directory.name] = prior
    candidate = hp['candidate']
    check(candidate['step'] == 2304 and candidate['lora_configuration']['merged'] is False,
          'Candidate step or LoRA policy differs')
    checkpoint = Path(candidate['path'])
    check(bind(checkpoint) == candidate['sha256'], 'Candidate weights changed')
    eager = {}
    for sid in ids:
        row = pilot_rows[sid, FP32]
        check(audits[pilot.name]['raw_artifact_sha256'][row['raw_file']] == row['raw_sha256'], 'FP32 raw reference binding')
        eager[sid] = load_raw(pilot, row['raw_file'], sid, row['raw_sha256'])
    recipe = read(BASE / 'sealed-final-recipe.json')
    bind(BASE / 'sealed-final-recipe.json')
    for name, digest in recipe['source_sha256'].items():
        check(bind(ROOT / name) == digest, 'Original frozen source changed')
    bind(Path(__file__))
    diagnosis = BASE / 'partition-parity-diagnostic/independent-dev-audit.json'
    check(read(diagnosis)['status'] == 'passed_diagnostic_only', 'Original technical failure diagnosis absent')
    bind(diagnosis)
    launches = {}
    actual = {}
    graph_records = {}
    schedule = [(s, 'eager', 0) for s in ids] + [(s, arm, n) for s in ids for n in range(2) for arm in ('original', 'partitioned')]
    previous_launch = None
    for run in RUNS:
        directory = BASE / run
        launch_path = BASE / (run + '.launch.json')
        launch = read(launch_path)
        validate_launch(launch, run)
        check(bind(ROOT / ENTRY) == launch['entry_sha256'] and bind(ROOT / WRAPPER) == launch['wrapper_sha256'], 'Launcher or entry changed')
        for path, digest in launch['compiler_source_sha256'].items():
            check(bind(Path(path)) == digest, 'Installed compiler source changed')
        if previous_launch is not None:
            for field in ('environment', 'entry_sha256', 'wrapper_sha256', 'compiler_source_sha256', 'torch_version'):
                check(previous_launch[field] == launch[field], 'Processes differ in frozen compiler configuration')
            check(datetime.fromisoformat(previous_launch['finished_utc']) < datetime.fromisoformat(launch['created_utc']), 'Launches not separate sequential processes')
        previous_launch = launch
        launches[run] = {'path': str(launch_path.relative_to(ROOT)), 'sha256': bind(launch_path), **launch}
        plan = read(directory / 'plan.json')
        rows = read(directory / 'rows.json')
        result = read(directory / 'results.json')
        runtime = read(directory / 'runtime.json')
        for name in ('plan.json', 'rows.json', 'results.json', 'runtime.json'):
            bind(directory / name)
        check(plan['code_sha256'] == launch['entry_sha256'] and plan['preview_ids'] == ids and plan['candidate'] == candidate,
              'Plan source, fixed DEV IDs or candidate differs')
        check(plan['test_payload_opened'] is False and result['test_payload_opened'] is False
              and result['status'] == 'complete' and result['rows'] == rows, 'Incomplete or wrong-scope result')
        check([(r['sample_id'], r['arm'], r['index']) for r in rows] == schedule, 'Wrong 20-output schedule')
        values = {}
        for row in rows:
            sid, arm, index = row['sample_id'], row['arm'], row['index']
            check(row['file'] == f'{sid}__{arm}_{index}.npz', 'Raw name differs')
            value = load_raw(directory, row['file'], sid, row['sha256'])
            values[sid, arm, index] = value
            t = row['timing']
            reference = historical_rows[sid, MODE]
            for field in HASH_FIELDS:
                check(t[field] == reference[field], 'Causal condition/seed/prior identity differs')
            check(hashlib.sha256(np.ascontiguousarray(value['latents'][:, :, :1]).tobytes()).hexdigest()
                  == t['observed_seed_sha256'], 'Actual observed seed differs')
            check(t['model_forward_calls'] == 2 and t['gaussian_noise_used'] is False and t['teacher_prefix'] is False
                  and t['generated_prefix_detached'] is True and t['time'] == .5, 'Residual causal execution contract differs')
            if arm == 'eager':
                check(exact(value, eager[sid]) and row['rgb_exact'] is True and row['latent_exact'] is True, 'Eager reference parity differs')
            else:
                check(t['nonfinite_raw_elements_per_chunk'] == [0, 0] and t['vae_dtype'] == 'bfloat16'
                      and t['decoder_precision']['scale'] == reference['decoder_precision']['scale'], 'Decoder finite/precision/scale differs')
        for sid in ids:
            for n in range(2):
                check(exact(values[sid, 'original', n], values[sid, 'partitioned', n]), 'Original/partitioned helper differs')
            for arm in ('original', 'partitioned'):
                check(exact(values[sid, arm, 0], values[sid, arm, 1]), 'Within-process repeat differs')
        c = runtime['compiled']; calls = c['calls']
        check(c['backend'] == 'inductor' and c['restored'] is True and c['model_tensors_unchanged'] is True, 'Compilation/restoration differs')
        check(c['compile_configuration'] == {'fullgraph': True, 'dynamic': False, 'suppress_errors': False,
              'recompile_limit': 64, 'accumulated_recompile_limit': 256}, 'Compiler capture configuration differs')
        check(len(calls) == 32, 'Expected 32 actual compiled prefix calls')
        for i, call in enumerate(calls):
            check(call['index'] == i and call['frames'] == 2 + i % 2 and call['status'] == 'complete'
                  and call['first_shape_call'] == (i < 2), 'Compiled call schedule differs')
            check(call['new_graphs'] == call['unique_graphs_after'] - call['unique_graphs_before']
                  and (call['new_graphs'] > 0 if i < 2 else call['new_graphs'] == 0), 'Graph accounting differs')
        check(runtime['fusion']['count'] == 29 and runtime['fusion']['fullgraph'] is True
              and runtime['decoder']['fresh_reload'] is True and runtime['decoder']['weights'] == 'all_bf16', 'Decoder compile scope differs')
        if graph_records:
            check(runtime['decoder'] == graph_records[RUNS[0]]['decoder'], 'Effective decoder state changed across processes')
        graph_records[run] = {'compiled_calls': 32, 'model_cold_graphs': sum(x['new_graphs'] for x in calls[:2]),
            'subsequent_model_new_graphs': sum(x['new_graphs'] for x in calls[2:]),
            'restored': True, 'model_tensors_unchanged': True, 'decoder': runtime['decoder']}
        actual[run] = values
    for key in schedule:
        check(exact(actual[RUNS[0]][key], actual[RUNS[1]][key]), 'Cross-process RGB/latent mismatch: ' + str(key))
    result = {'schema': SCHEMA, 'status': 'passed', 'completed_utc': datetime.now(timezone.utc).isoformat(),
        'elapsed_seconds': time.monotonic() - began, 'checks': checks, 'dev_windows': 4, 'dev_ids': ids,
        'outputs_per_run': 20, 'runs': list(RUNS), 'cross_process_all20_bitexact': True,
        'cross_process_bitexact_outputs': 20, 'cross_process_compiled_bitexact_outputs': 16,
        'original_partitioned_exact_pairs_per_run': 8, 'within_arm_repeat_exact_groups_per_run': 8,
        'eager_reference_exact_per_run': 4, 'all_observed_seeds_exact': True,
        'launch_bindings': launches, 'candidate_binding': candidate, 'compile_accounting': graph_records,
        'source_sha256': sources, 'raw_artifact_sha256': raws,
        'limits': ['Four fixed development windows, two separate sequential processes; shared private compiler cache, not two cold-cache environments.',
            'RGB/latent equality and actual input hashes are checked. Timing records are not accepted here as quality or full32 speed evidence.',
            'Compiler configuration is bound by launch records and installed source hashes; this does not prove every CUDA operator deterministic on all future inputs.',
            'Transitive frozen recipe sources are checked at audit time; launcher records its entry/wrapper and compiler sources at process start.',
            'This new evidence preserves the failed attempt and does not authorize a sealed-test retry or relabel prior baseline/test-label access.'],
        'gpu_used': False, 'test_payload_opened': False, 'test_metrics_read': False,
        'quality_or_latency_gate_recomputed': False, 'retry_authorized': False, 'overall_passed': False}
    out.mkdir(parents=True, exist_ok=True)
    with target.open('x') as f:
        json.dump(result, f, indent=2); f.write('\n')
    print(json.dumps({k: result[k] for k in ('status', 'checks', 'elapsed_seconds', 'cross_process_all20_bitexact')}) , flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=BASE / 'deterministic-compiler-reproducibility')
    audit(parser.parse_args().out)
