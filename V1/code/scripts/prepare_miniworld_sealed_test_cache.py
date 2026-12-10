"""Explicit frozen-recipe release for a separate original-identity test64 cache.

Default execution reads JSON metadata only. It never creates a release, alias,
cache, model or CUDA context. --execute requires an externally frozen release
and complete audited dev32 quality AND speed evidence. Released extraction uses
the original encoder unchanged; it opens test RGB/target labels to build cache,
so the test is no longer payload-unread afterward. It does not run inference.
See docs/miniworld-sealed-test-cache-release.md for the exact JSON contract.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from types import SimpleNamespace

from inspect_miniworld_sealed_test_metadata import inspect, sha

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ['repeat_current', 'frozen_base', 'incumbent']
BINDING_FILES = {
    'readiness': 'sealed-test-metadata-readiness.json',
    'metadata_disclosure': 'test-metadata-access-disclosure.json',
    'optimization_contract': 'optimization-contract.json',
    'manifest': 'data/manifest.json',
    'original_cache_index': 'cache/index.json',
    'reservation': 'data-reservation.json',
}
CODE_BINDINGS = {
    'cache_wrapper': 'scripts/prepare_miniworld_sealed_test_cache.py',
    'cache_prepare': 'scripts/prepare_miniworld_optimize_cache.py',
    'metadata_inspector': 'scripts/inspect_miniworld_sealed_test_metadata.py',
}
READINESS_FIELDS = ('schema', 'status', 'manifest_sha256', 'original_cache_index_sha256',
    'reservation_sha256', 'encoder_identity_sha256', 'original_cache_samples', 'test_windows',
    'test_routes', 'test_recording_days', 'complete_route_day_one_to_one', 'windows_per_group',
    'groups', 'sample_allowlist', 'samples', 'frozen_encoder_source_checks',
    'metadata_access_disclosure', 'script_sha256')


def resolve(value):
    """Map only this repository's known host/container roots; reject escapes."""
    path = Path(value)
    roots = (ROOT, Path('/work'), Path('/home/canpan_spark_1/fsd-v15-dgx-spark'))
    if path.is_absolute():
        for prefix in roots:
            if path.is_relative_to(prefix):
                path = ROOT / path.relative_to(prefix)
                break
        else: raise ValueError('Artifact is outside the project')
    else: path = ROOT / path
    path = path.resolve()
    if not path.is_relative_to(ROOT.resolve()): raise ValueError('Artifact escapes the project')
    return path


def read_json(path):
    return json.loads(Path(path).read_text())


def relative(path):
    return str(resolve(path).relative_to(ROOT.resolve()))


def validate_layout(data_run, test_run):
    data_run = resolve(data_run)
    expected = data_run / 'sealed-test-final'
    # Preserve the lexical output path as well as its resolved destination.
    raw_test = Path(test_run)
    if raw_test.is_absolute() and raw_test.name != 'sealed-test-final':
        raise ValueError('Only the sealed-test-final output is permitted')
    test_run = resolve(test_run)
    if test_run != expected or expected.is_symlink():
        raise ValueError('Test run must be the separate nonsymlink sealed-test-final child')
    alias = test_run / 'data'
    if alias.exists() or alias.is_symlink():
        if not alias.is_symlink() or alias.resolve() != (data_run/'data').resolve():
            raise ValueError('Only an exact original-data symlink is permitted')
    cache = test_run / 'cache'
    if cache.is_symlink() or not cache.resolve().is_relative_to(test_run):
        raise ValueError('Separate cache must not be a symlink or escape test run')
    if cache.exists() and any(p.is_symlink() for p in cache.rglob('*')):
        raise ValueError('Cache contains a symlink; refusing encoder writes')
    return data_run, test_run


def metadata(data_run, test_run):
    """Allowlisted metadata only: no NPZ/PT payload hashing, loading or extraction."""
    data_run, test_run = validate_layout(data_run, test_run)
    current = inspect(data_run, test_run)
    saved = read_json(data_run/'sealed-test-metadata-readiness.json')
    if any(saved[k] != current[k] for k in READINESS_FIELDS):
        raise ValueError('Saved readiness is stale or planned cohort changed')
    if resolve(saved['data_run']) != data_run or resolve(saved['proposed_test_run']) != test_run:
        raise ValueError('Readiness layout differs')
    disclosure = read_json(data_run/'test-metadata-access-disclosure.json')
    if (disclosure['schema'] != 'miniworld-test-metadata-access-disclosure-v1'
            or disclosure['status'] != 'disclosed_metadata_field_access'):
        raise ValueError('Missing metadata-access disclosure')
    return saved


def source_bindings(data_run):
    data_run = resolve(data_run)
    return {**{k: sha(data_run/v) for k, v in BINDING_FILES.items()},
        **{k: sha(ROOT/v) for k, v in CODE_BINDINGS.items()}}


def verify_artifact(path, expected):
    path = resolve(path)
    if not isinstance(expected, str) or len(expected) != 64 or sha(path) != expected:
        raise ValueError('Frozen artifact digest differs: '+relative(path))
    return path


def validate_recipe(recipe, data_run, bindings):
    """Validate audited full dev evidence, not merely an audit's passed label."""
    if recipe['schema'] != 'miniworld-sealed-final-recipe-v1' or recipe['status'] != 'frozen':
        raise ValueError('Final recipe must be explicitly frozen')
    algorithm = {'time': .5, 'forward_calls': 2, 'gaussian_noise': False,
        'compiled_forward': True, 'rope_cache': False, 'lora_merged': False}
    precision = {'vae': 'bfloat16', 'channels_last_3d': True,
        'fused_rms_silu_pairs': 29, 'vae_scale': 'float32'}
    if recipe['algorithm'] != algorithm or recipe['precision'] != precision:
        raise ValueError('Final candidate algorithm/precision is outside this release contract')
    if recipe['baselines'] != BASELINES or recipe['metrics'] != {'future_indices': list(range(1,9)),
            'bootstrap_draws': 10000, 'seed': 17, 'speed_threshold_s': .8}:
        raise ValueError('Frozen baseline/metric contract differs')
    candidate = recipe['candidate']; verify_artifact(candidate['path'], candidate['sha256'])
    if type(candidate['step']) is not int or candidate['step'] <= 0:
        raise ValueError('Invalid final checkpoint step')
    sources = recipe['source_sha256']
    if not sources: raise ValueError('Final recipe must bind executable sources')
    for name, digest in sources.items(): verify_artifact(name, digest)
    required = set(CODE_BINDINGS.values()) | {
        'scripts/evaluate_miniworld_sealed_test.py', 'scripts/miniworld_sealed_test_contract.py',
        'scripts/miniworld_partitioned_residual_inference.py'}
    if not required <= set(sources): raise ValueError('Final recipe misses cache/evaluator contract sources')
    evidence = recipe['development_evidence']; directory = resolve(evidence['directory'])
    results_path = verify_artifact(directory/'results.json', evidence['results_sha256'])
    audit_path = verify_artifact(directory/'audit.json', evidence['audit_sha256'])
    result = read_json(results_path); audit = read_json(audit_path); plan = read_json(directory/'plan.json')
    if (result['status'] != 'complete' or audit['status'] != 'passed' or audit['windows'] != 32
            or plan['schema'] != evidence['results_schema'] or audit['schema'] != evidence['audit_schema']
            or result['plan'] != plan):
        raise ValueError('Complete independently audited dev32 evidence is required')
    for name in ('results.json', 'plan.json'):
        if audit['source_sha256'][name] != sha(directory/name):
            raise ValueError('Development audit no longer binds its results/plan')
    for name, binding in (('manifest', 'manifest'), ('cache_index', 'original_cache_index'),
            ('optimization_contract', 'optimization_contract')):
        if audit['source_sha256'][name] != bindings[binding]:
            raise ValueError('Development audit used another original data/contract')
    for name, digest in plan['code_sha256'].items(): verify_artifact(name, digest)
    for key in ('path', 'sha256', 'step'):
        a, b = candidate[key], plan['candidate'][key]
        differs = resolve(a) != resolve(b) if key == 'path' else a != b
        if differs:
            raise ValueError('Recipe checkpoint differs from complete development evidence')
    index = read_json(data_run/'cache/index.json')
    dev_ids = sorted(r['sample_id'] for r in index['samples'] if r['partition'] == 'dev')
    samples = plan['samples']
    if (len(samples) != 32 or sorted(r['sample_id'] for r in samples) != dev_ids
            or any(r['partition'] != 'dev' for r in samples)):
        raise ValueError('Development evidence must cover the exact original32 dev windows')
    wanted = {'time': .5, 'model_forward_calls': 2, 'gaussian_noise_used': False,
        'RMS_pairs': 29, 'LoRA_merged': False, 'rope_cache_v2': False, 'compiled_forward': True}
    if any(plan.get(k) != v for k, v in wanted.items()):
        raise ValueError('Development evidence used a different inference recipe')
    if plan.get('clone_elision', False) is not False:
        raise ValueError('Unselected decoder clone elision is not in this recipe')
    if plan['decoder_case'] != {'name': 'bf16_weights_bf16_autocast_channels_last',
            'weights': 'all_bf16', 'channels_last_3d': True}:
        raise ValueError('Development precision differs')
    quality = result['development_quality_gate']; speed = result['development_speed_diagnostic']
    if (quality['all_three_baselines_passed_on_dev'] is not True
            or quality['baseline_passed'] != {key: True for key in BASELINES}):
        raise ValueError('All three original quality comparisons must pass on complete dev32')
    if (speed['threshold_s'] != .8 or speed['fresh_windows'] != 32
            or speed['windows_below_threshold'] != 32 or speed['all32_below_threshold'] is not True):
        raise ValueError('Complete dev32 sampler+decode speed gate has not passed')
    for key in ('development_quality_gate', 'development_speed_diagnostic'):
        if audit['recomputed'][key] != result[key]:
            raise ValueError('Independent audit did not reproduce the development gate')
    timing = result['timing_seconds']['generation_seconds']
    if not (0 < timing['p50'] <= timing['p95'] <= timing['max'] < .8):
        raise ValueError('Actual generation timing contradicts speed gate')
    return {'directory': relative(directory), 'results_sha256': sha(results_path),
        'audit_sha256': sha(audit_path), 'development_quality_and_speed_verified': True}


def validate_release(data_run, test_run, release):
    """Public reader: metadata + frozen recipe + explicit release, never payloads."""
    data_run, test_run = validate_layout(data_run, test_run)
    readiness = metadata(data_run, test_run)
    if release is None: raise FileNotFoundError('Explicit external frozen-recipe release required')
    path = resolve(release); value = read_json(path); bindings = source_bindings(data_run)
    if (value['schema'] != 'miniworld-sealed-test-cache-release-v1'
            or value['status'] != 'authorized' or value['test_cache_authorized'] is not True):
        raise ValueError('Release does not authorize test-cache extraction')
    ids = [r['sample_id'] for r in readiness['samples']]
    if value['sample_ids'] != ids or len(ids) != 64 or len(set(ids)) != 64:
        raise ValueError('Release must bind exactly the64 sorted planned test IDs')
    if value['source_sha256'] != bindings or value['encoder_identity_sha256'] != readiness['encoder_identity_sha256']:
        raise ValueError('Release source/data/encoder binding differs')
    if resolve(value['test_run']) != test_run: raise ValueError('Release output layout differs')
    recipe_ref = value['frozen_recipe']; recipe_path = verify_artifact(recipe_ref['file'], recipe_ref['sha256'])
    recipe = read_json(recipe_path); evidence = validate_recipe(recipe, data_run, bindings)
    return {'readiness': readiness, 'recipe': recipe, 'release_info': {
        'file': relative(path), 'sha256': sha(path), 'recipe_file': relative(recipe_path),
        'recipe_sha256': sha(recipe_path), 'source_sha256': bindings, 'sample_ids': ids,
        'test_run': relative(test_run), 'encoder_identity_sha256': readiness['encoder_identity_sha256'],
        'development_evidence': evidence, 'test_cache_authorized': True}}


def atomic_json(path, value):
    path = Path(path); temporary = path.with_name(path.name+'.tmp')
    with temporary.open('w') as f:
        json.dump(value, f, indent=2, ensure_ascii=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(temporary, path)


def _unchanged(data_run, bindings):
    for key, name in BINDING_FILES.items():
        if sha(data_run/name) != bindings[key]: raise ValueError('Original evidence changed: '+key)


def execute(data_run, test_run, release):
    """Only explicit caller action enters this GPU/payload-opening path."""
    checked = validate_release(data_run, test_run, release)
    data_run, test_run = validate_layout(data_run, test_run)
    info = checked['release_info']; bindings = info['source_sha256']
    import prepare_miniworld_optimize_cache as frozen
    # This metadata inventory reads JSON, not test NPZ/PT. Check exact encoder
    # identity before creating even the separate alias/cache directory.
    original_inv = frozen.inventory(data_run, partitions={'test'}, need_cache=False)
    index = read_json(data_run/'cache/index.json')
    actual_identity = frozen.encoder_identity(original_inv)
    if actual_identity != index['identity']:
        raise ValueError('Original frozen encoder weights/code/runtime identity differs')
    plan = {'schema': 'miniworld-sealed-test-cache-execution-v1', 'release_info': info,
        'partitions': ['test'], 'expected_samples': 64, 'reuse_run': None,
        'original_manifest_bytes_preserved': True, 'original_train_dev_index_preserved': True,
        'payload_access_after_release': 'Original encoder opens test observed and future RGB/target latent labels for cache only; no inference or scoring',
        'test_inference_run': False, 'test_metrics_computed': False, 'overall_passed': False}
    plan_path = test_run/'cache-release-plan.json'
    if plan_path.exists() and read_json(plan_path) != plan:
        raise ValueError('Existing cache execution belongs to another frozen release')
    if (test_run/'cache').exists() and not plan_path.is_file():
        raise ValueError('Existing cache without matching release plan cannot be adopted')
    if (test_run/'cache/index.json').exists():
        cached = read_json(test_run/'cache/index.json')
        if (cached['identity'] != actual_identity or cached['manifest_sha256'] != bindings['manifest']
                or any(r['partition'] != 'test' or r['sample_id'] not in info['sample_ids'] for r in cached['samples'])):
            raise ValueError('Partial separate cache identity/partition differs')
    _unchanged(data_run, bindings)
    test_run.mkdir(parents=True, exist_ok=True)
    if not plan_path.exists(): atomic_json(plan_path, plan)
    alias = test_run/'data'
    if not alias.is_symlink(): alias.symlink_to(Path('../data'), target_is_directory=True)
    try:
        frozen.setup()
        frozen.prepare(SimpleNamespace(run=test_run, partitions={'test'}, reuse_run=None))
        final = frozen.inventory(test_run, partitions={'test'})
        cache = final['cache_index']
        if (sorted(final['cache_rows']) != info['sample_ids'] or cache['complete_partitions'] != ['test']
                or cache['identity'] != actual_identity or cache['uve_signature'] != index['uve_signature']):
            raise ValueError('Final64 cache does not preserve exact original identity')
        # Final release/source checks catch edits made during the long extraction.
        if validate_release(data_run, test_run, release)['release_info'] != info:
            raise ValueError('Frozen release changed while extracting')
        report = {**plan, 'status': 'complete', 'completed_utc': datetime.now(timezone.utc).isoformat(),
            'cache_index_sha256': final['cache_index_sha256'], 'sample_ids': sorted(final['cache_rows']),
            'test_NPZ_or_images_opened': True, 'test_future_labels_encoded_for_cache': True,
            'test_payload_still_unread': False}
        atomic_json(test_run/'cache-release-result.json', report)
        return report
    finally:
        _unchanged(data_run, bindings)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-run', type=Path, default=ROOT/'runs/miniworld-optimize-20261207')
    p.add_argument('--test-run', type=Path)
    p.add_argument('--release', type=Path)
    action = p.add_mutually_exclusive_group()
    action.add_argument('--metadata-only', action='store_true', help='Default: never extract or create aliases')
    action.add_argument('--execute', action='store_true', help='Explicitly extract only after full release validation')
    args = p.parse_args(argv); target = args.test_run or args.data_run/'sealed-test-final'
    if args.execute: result = execute(args.data_run, target, args.release)
    else:
        ready = metadata(args.data_run, target)
        verified = validate_release(args.data_run, target, args.release) if args.release else None
        result = {'schema': 'miniworld-sealed-test-cache-preflight-v1',
            'status': 'metadata_ready_for_explicit_execute' if verified else 'pending_frozen_recipe_release',
            'metadata_layout_ready': True, 'test_windows': ready['test_windows'],
            'encoder_identity_sha256': ready['encoder_identity_sha256'],
            'encoder_weights_runtime_identity_recomputed': False,
            'release_info': verified['release_info'] if verified else None,
            'test_NPZ_or_images_opened': False, 'test_future_label_values_used_or_printed': False,
            'aliases_or_cache_created': False, 'test_inference_run': False,
            'test_metrics_computed': False, 'gpu_used': False, 'overall_passed': False}
    print(json.dumps(result, ensure_ascii=False, indent=2)); return result


if __name__ == '__main__': main()
