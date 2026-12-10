"""Synthetic CPU-only release guards; no real held-out payload is opened."""
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import prepare_miniworld_sealed_test_cache as module


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True))


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve(); self.run = self.root/'runs/toy'
        self.target = self.run/'sealed-test-final'; self.ids = [f'test-{i:03}' for i in range(64)]
        self.root_patch = patch.object(module, 'ROOT', self.root); self.root_patch.start()
        self.addCleanup(self.root_patch.stop)
        sources = set(module.CODE_BINDINGS.values()) | {'scripts/evaluate_miniworld_sealed_test.py',
            'scripts/miniworld_sealed_test_contract.py', 'scripts/miniworld_partitioned_residual_inference.py'}
        for name in sources:
            p = self.root/name; p.parent.mkdir(parents=True, exist_ok=True); p.write_text('synthetic source '+name)
        write(self.run/'data/manifest.json', {'status': 'complete', 'samples': 'synthetic metadata only'})
        self.identity = {'schema': 'synthetic-original-encoder'}
        write(self.run/'cache/index.json', {'identity': self.identity, 'uve_signature': {'frozen': True},
            'samples': [{'sample_id': f'dev-{i:02}', 'partition': 'dev'} for i in range(32)]})
        write(self.run/'data-reservation.json', {'test': 'synthetic'})
        write(self.run/'optimization-contract.json', {'paired_noise': True})
        write(self.run/'test-metadata-access-disclosure.json', {
            'schema': 'miniworld-test-metadata-access-disclosure-v1', 'status': 'disclosed_metadata_field_access'})
        self.ready = {k: 'synthetic-'+k for k in module.READINESS_FIELDS}
        self.ready.update(data_run=str(self.run), proposed_test_run=str(self.target), test_windows=64,
            encoder_identity_sha256='1'*64, samples=[{'sample_id': s} for s in self.ids])
        write(self.run/'sealed-test-metadata-readiness.json', self.ready)
        self.inspect_patch = patch.object(module, 'inspect', side_effect=lambda a,b: copy.deepcopy(self.ready))
        self.inspect_patch.start(); self.addCleanup(self.inspect_patch.stop)
        self.dev = self.run/'dev-evidence'
        self.checkpoint = self.run/'candidate.pt'; self.checkpoint.write_bytes(b'synthetic-checkpoint-not-torch')
        self.candidate = {'path': module.relative(self.checkpoint), 'sha256': module.sha(self.checkpoint), 'step': 2304}
        bindings = module.source_bindings(self.run)
        self.plan = {'schema': 'synthetic-complete-development-v1', 'candidate': self.candidate,
            'samples': [{'sample_id': f'dev-{i:02}', 'partition': 'dev'} for i in range(32)],
            'code_sha256': {n: module.sha(self.root/n) for n in sources},
            'time': .5, 'model_forward_calls': 2, 'gaussian_noise_used': False, 'RMS_pairs': 29,
            'LoRA_merged': False, 'rope_cache_v2': False, 'compiled_forward': True, 'clone_elision': False,
            'decoder_case': {'name': 'bf16_weights_bf16_autocast_channels_last',
                'weights': 'all_bf16', 'channels_last_3d': True}}
        self.result = {'status': 'complete', 'plan': self.plan,
            'development_quality_gate': {'baseline_passed': {k: True for k in module.BASELINES},
                'all_three_baselines_passed_on_dev': True},
            'development_speed_diagnostic': {'threshold_s': .8, 'fresh_windows': 32,
                'windows_below_threshold': 32, 'all32_below_threshold': True},
            'timing_seconds': {'generation_seconds': {'p50': .6, 'p95': .7, 'max': .75}}}
        self.audit = {'schema': 'synthetic-independent-development-audit-v1', 'status': 'passed', 'windows': 32,
            'source_sha256': {'manifest': bindings['manifest'], 'cache_index': bindings['original_cache_index'],
                'optimization_contract': bindings['optimization_contract']}, 'recomputed': {}}
        self.recipe_path = self.run/'recipe.json'; self.release_path = self.run/'release.json'
        self.recipe = {'schema': 'miniworld-sealed-final-recipe-v1', 'status': 'frozen', 'candidate': self.candidate,
            'algorithm': {'time': .5, 'forward_calls': 2, 'gaussian_noise': False, 'compiled_forward': True,
                'rope_cache': False, 'lora_merged': False}, 'precision': {'vae': 'bfloat16',
                'channels_last_3d': True, 'fused_rms_silu_pairs': 29, 'vae_scale': 'float32'},
            'baselines': module.BASELINES, 'metrics': {'future_indices': list(range(1,9)),
                'bootstrap_draws': 10000, 'seed': 17, 'speed_threshold_s': .8},
            'source_sha256': self.plan['code_sha256'], 'development_evidence': {
                'directory': module.relative(self.dev), 'results_schema': self.plan['schema'],
                'audit_schema': self.audit['schema']}}
        self.release = {'schema': 'miniworld-sealed-test-cache-release-v1', 'status': 'authorized',
            'test_cache_authorized': True, 'sample_ids': self.ids, 'test_run': module.relative(self.target),
            'source_sha256': bindings, 'encoder_identity_sha256': '1'*64,
            'frozen_recipe': {'file': module.relative(self.recipe_path)}}
        self.refresh()

    def refresh(self):
        write(self.dev/'plan.json', self.plan); write(self.dev/'results.json', self.result)
        self.audit['source_sha256'].update({n: module.sha(self.dev/n) for n in ('plan.json','results.json')})
        self.audit['recomputed'] = {k: copy.deepcopy(self.result[k]) for k in
            ('development_quality_gate', 'development_speed_diagnostic')}
        write(self.dev/'audit.json', self.audit)
        self.recipe['development_evidence'].update(results_sha256=module.sha(self.dev/'results.json'),
            audit_sha256=module.sha(self.dev/'audit.json'))
        write(self.recipe_path, self.recipe)
        self.release['frozen_recipe']['sha256'] = module.sha(self.recipe_path)
        write(self.release_path, self.release)

    def validate(self):
        return module.validate_release(self.run, self.target, self.release_path)

    def fake_encoder(self, identity=None, mutate=False):
        calls = []
        def inventory(run, partitions, need_cache=True):
            self.assertEqual(partitions, {'test'}); calls.append(('inventory', str(run), need_cache))
            if need_cache:
                cache = module.read_json(self.target/'cache/index.json')
                return {'cache_index': cache, 'cache_rows': {r['sample_id']: r for r in cache['samples']},
                    'cache_index_sha256': module.sha(self.target/'cache/index.json')}
            return {'manifest_sha256': module.sha(self.run/'data/manifest.json')}
        def prepare(args):
            calls.append(('prepare', args.run, args.partitions, args.reuse_run))
            self.assertEqual(args.run, self.target); self.assertEqual(args.partitions, {'test'})
            self.assertIsNone(args.reuse_run)
            write(self.target/'cache/index.json', {'identity': self.identity,
                'manifest_sha256': module.sha(self.run/'data/manifest.json'), 'uve_signature': {'frozen': True},
                'complete_partitions': ['test'], 'samples': [{'sample_id': s, 'partition': 'test'} for s in self.ids]})
            if mutate: (self.run/'cache/index.json').write_text('changed original evidence')
        fake = SimpleNamespace(inventory=inventory, encoder_identity=lambda inv: self.identity if identity is None else identity,
            setup=lambda: calls.append(('setup',)), prepare=prepare)
        return fake, calls

    def test_default_is_readonly_and_pending_without_release(self):
        with patch.object(module, 'execute', side_effect=AssertionError('must not extract')):
            with contextlib.redirect_stdout(io.StringIO()):
                result = module.main(['--data-run', str(self.run)])
        self.assertEqual(result['status'], 'pending_frozen_recipe_release')
        self.assertFalse(result['test_NPZ_or_images_opened']); self.assertFalse(self.target.exists())

    def test_public_reader_and_missing_explicit_release(self):
        checked = self.validate(); self.assertEqual(checked['release_info']['sample_ids'], self.ids)
        self.assertEqual(checked['recipe'], self.recipe)
        with self.assertRaises(FileNotFoundError): module.execute(self.run, self.target, None)
        self.assertFalse(self.target.exists())

    def test_strict_ids_source_and_authorization(self):
        for key, changed in (('sample_ids', self.ids[:-1]), ('sample_ids', self.ids[::-1]),
                ('source_sha256', {}), ('test_cache_authorized', False), ('status', 'pending')):
            with self.subTest(key=key, changed=str(changed)[:30]):
                bad = copy.deepcopy(self.release); bad[key] = changed; write(self.release_path, bad)
                with self.assertRaises(ValueError): self.validate()
        self.assertFalse(self.target.exists())

    def test_audit_passed_alone_cannot_release_failed_quality_or_speed(self):
        self.result['development_quality_gate']['baseline_passed']['frozen_base'] = False
        self.refresh()
        with self.assertRaisesRegex(ValueError, 'quality'): self.validate()
        self.result['development_quality_gate']['baseline_passed']['frozen_base'] = True
        self.result['development_speed_diagnostic']['all32_below_threshold'] = False
        self.result['development_speed_diagnostic']['windows_below_threshold'] = 0
        self.refresh()
        with self.assertRaisesRegex(ValueError, 'speed'): self.validate()
        self.assertFalse(self.target.exists())

    def test_different_recipe_or_incomplete_dev_is_rejected(self):
        self.plan['compiled_forward'] = False; self.refresh()
        with self.assertRaisesRegex(ValueError, 'recipe'): self.validate()
        self.plan['compiled_forward'] = True; self.plan['samples'].pop(); self.refresh()
        with self.assertRaisesRegex(ValueError, 'dev windows'): self.validate()

    def test_encoder_identity_checked_before_any_creation(self):
        fake, calls = self.fake_encoder(identity={'wrong': True})
        with patch.dict(sys.modules, {'prepare_miniworld_optimize_cache': fake}):
            with self.assertRaisesRegex(ValueError, 'encoder'): module.execute(self.run, self.target, self.release_path)
        self.assertFalse(self.target.exists()); self.assertFalse(any(c[0]=='prepare' for c in calls))

    def test_only_separate_test64_cache_with_original_bytes_and_same_release_resume(self):
        before = {k: module.sha(self.run/v) for k,v in module.BINDING_FILES.items()}
        fake, calls = self.fake_encoder()
        with patch.dict(sys.modules, {'prepare_miniworld_optimize_cache': fake}):
            report = module.execute(self.run, self.target, self.release_path)
            module.execute(self.run, self.target, self.release_path)
        self.assertEqual(report['status'], 'complete'); self.assertTrue(report['test_NPZ_or_images_opened'])
        self.assertFalse(report['test_payload_still_unread']); self.assertFalse(report['test_inference_run'])
        self.assertEqual((self.target/'data').resolve(), self.run/'data')
        self.assertEqual(before, {k: module.sha(self.run/v) for k,v in module.BINDING_FILES.items()})
        self.assertEqual(len([c for c in calls if c[0]=='prepare']), 2)

    def test_original_mutation_detected_even_after_encoder_returns(self):
        fake, _ = self.fake_encoder(mutate=True)
        with patch.dict(sys.modules, {'prepare_miniworld_optimize_cache': fake}):
            with self.assertRaisesRegex((ValueError, json.JSONDecodeError), 'Original evidence|Expecting'):
                module.execute(self.run, self.target, self.release_path)
        self.assertFalse((self.target/'cache-release-result.json').exists())

    def test_target_or_cache_alias_escape_rejected(self):
        self.target.mkdir(); (self.target/'cache').symlink_to(self.run/'cache', target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'cache'): module.metadata(self.run, self.target)


if __name__ == '__main__': unittest.main()
