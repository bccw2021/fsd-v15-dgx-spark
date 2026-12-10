"""Small CPU contracts for observed-only deterministic residual ablations."""
from pathlib import Path
import copy
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'source/MiniWorld'), str(ROOT/'tests')]
import evaluate_miniworld_deterministic_residual_ablations as evaluate
from test_evaluate_miniworld_image_strong_ablations import observed, cohort


def rows_fixture():
    samples = cohort(); rows = []
    for sample in samples:
        hashes = {k: sample['sample_id']+'-'+k for k in ('condition_sha256', 'pose_sha256', 'uve_sha256',
            'validity_sha256', 'observed_seed_sha256', 'prior_sha256')}
        correct = {**sample, **hashes, 'mode': evaluate.MODE, 'evaluated_frame_indices': list(range(1, 9)),
            'lpips': .1, 'ssim': .9, 'psnr_db': 22.}
        rows.append(correct)
        for arm in evaluate.ARMS:
            row = {**correct, 'mode': evaluate.MODE+'__'+arm, 'ablation': arm, 'lpips': .3, 'ssim': .7,
                'time': .5, 'model_forward_calls': 2, 'gaussian_noise_used': False, 'teacher_prefix': False,
                'sampling_steps': None, 'cfg': 1., 'vae_dtype': 'float32', 'generation_seconds': 1.,
                'model_seconds': .3, 'decode_seconds': .6, 'prior_encode_seconds': .2, 'condition_seconds': .1,
                'standalone_inference_seconds_including_prior_encode': 1.3, 'condition_sha256': 'changed'}
            if arm == 'zero_motion': row['pose_sha256'] = 'static'
            else: row['uve_sha256'] = 'ablated'
            if arm == 'zero_uve': row['validity_sha256'] = 'disabled'
            rows.append(row)
    return samples, rows


class AblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_observation_only_conditions_donor_and_generation_allowlist(self):
        own = observed(); donor = observed('b', '2018-01-02', 60.); donor['uve_features'] *= 2
        conditions, metadata, seconds = evaluate.build_ablation_conditions(own, donor, device='cpu')
        checks = evaluate.check_condition_controls(conditions)
        self.assertGreater(checks['wrong_uve_feature_max_abs_difference'], 0)
        self.assertGreater(checks['zero_motion_pose_max_abs_difference'], 0)
        self.assertTrue(all(v['speed_mps'] == 20. for v in metadata.values()))
        self.assertTrue(all(x >= 0 for x in seconds.values()))
        def generate(engine, source, condition, prior):
            self.assertTrue({'rgb', 'target_latents', 'future_rgb', 'gaussian_noise'}.isdisjoint(source))
            self.assertIs(condition, conditions['wrong_uve']); self.assertEqual(prior, 'recipient P')
            self.assertTrue(torch.equal(source['initial_latent'], own['initial_latent']))
            return 'original two-call residual'
        with patch.object(evaluate, 'generate_residual', generate):
            self.assertEqual(evaluate.generate_arm(None, own, conditions['wrong_uve'], 'recipient P'), 'original two-call residual')
        for change in ('same_route', 'test', 'future_feature'):
            wrong = observed('c', '2018-01-03')
            if change == 'same_route': wrong['route'] = own['route']
            elif change == 'test': wrong['partition'] = 'test'
            else: wrong['history_timestamp_s'][-1] = 1.4
            with self.subTest(change=change), self.assertRaises(ValueError): evaluate.build_ablation_conditions(own, wrong, device='cpu')
        mapping = evaluate.deterministic_donors(cohort(), seed=17)
        self.assertEqual(mapping, evaluate.deterministic_donors(list(reversed(cohort())), seed=17))

    def test_all_four_bitexact_parities_precede_any_ablation(self):
        ids = ['a', 'b', 'c', 'd']; events = []
        def verify(sid): events.append(sid); return {'rgb_exact': True, 'latent_exact': True}
        def generate(): events.append('ablation'); return 96
        parity, result = evaluate.parity_before_ablations(ids, verify, generate)
        self.assertEqual(events, ids+['ablation']); self.assertEqual(len(parity), 4); self.assertEqual(result, 96)
        for failed in ('rgb_exact', 'latent_exact'):
            events.clear()
            def invalid(sid):
                events.append(sid); result = {'rgb_exact': True, 'latent_exact': True}
                if sid == 'c': result[failed] = False
                return result
            with self.assertRaises(ValueError): evaluate.parity_before_ablations(ids, invalid, generate)
            self.assertNotIn('ablation', events)

    def test_128_row_boundary_route_ci_and_controls(self):
        samples, rows = rows_fixture(); result = evaluate.summarize(rows, samples)
        self.assertEqual(len(result['summary']), 4); self.assertEqual(len(result['ablation_minus_correct']), 3)
        self.assertFalse(result['overall_passed']); self.assertFalse(result['selection_is_final_test_authorization'])
        self.assertFalse(result['paired_noise_comparable']); self.assertNotIn('development_quality_gate', result)
        for values in result['ablation_minus_correct'].values():
            self.assertAlmostEqual(values['lpips']['route_bootstrap_95pct'][0], .2)
            self.assertEqual(values['lpips']['bootstrap_seed'], 17); self.assertEqual(values['lpips']['bootstrap_replicates'], 10000)
        for change in ('noise', 'prior', 'pose', 'validity', 'test', 'cost', 'precision', 'extra_baseline'):
            changed = copy.deepcopy(rows)
            if change == 'noise': changed[1]['noise_sha256'] = 'fake'
            elif change == 'prior': changed[1]['prior_sha256'] = 'donor'
            elif change == 'pose': changed[1]['pose_sha256'] = 'donor'
            elif change == 'validity': changed[2]['validity_sha256'] = 'disabled'
            elif change == 'test': changed[1]['partition'] = 'test'
            elif change == 'cost': changed[1]['standalone_inference_seconds_including_prior_encode'] = 1.
            elif change == 'precision': changed[1]['vae_dtype'] = 'bfloat16'
            else: changed.append({**changed[0], 'mode': 'frozen_base'})
            with self.subTest(change=change), self.assertRaises(ValueError): evaluate.summarize(changed, samples)

    def test_metadata_missing_reference_never_loads_payload_or_gpu(self):
        with tempfile.TemporaryDirectory() as directory:
            data_run = Path(directory); manifest = data_run/'data/manifest.json'; manifest.parent.mkdir()
            manifest.write_text('{}')
            inv = {'manifest_path': str(manifest), 'data_rows': {r['sample_id']: r for r in cohort()}}
            args = type('Args', (), {'data_run': data_run, 'reference': data_run/'deterministic-residual-evaluation-2048',
                'out': data_run/'ablation', 'metadata_only': True})()
            with patch.object(evaluate, 'parser') as parser, patch.object(evaluate, 'inventory', return_value=inv), \
                    patch.object(evaluate, 'newdev_ids', return_value=sorted(inv['data_rows'])), \
                    patch.object(evaluate, 'load_sample', side_effect=AssertionError('No payload')), \
                    patch.object(evaluate, 'MotionEngine', side_effect=AssertionError('No model')):
                parser.return_value.parse_args.return_value = args; evaluate.main()
            self.assertFalse(args.out.exists()); self.assertFalse(torch.cuda.is_initialized())
            with self.assertRaises(FileNotFoundError): evaluate.read_reference(args.reference, inv, sorted(inv['data_rows']))


if __name__ == '__main__': unittest.main(verbosity=2)
