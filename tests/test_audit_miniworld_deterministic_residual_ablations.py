"""CPU input-intervention, route-bootstrap and pending-audit controls."""
from pathlib import Path
import copy
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'source/MiniWorld'), str(ROOT/'tests')]
import audit_miniworld_deterministic_residual_ablations as audit
from audit_miniworld_lora_common import Checks
from miniworld_experiment_condition import deterministic_donors
from test_evaluate_miniworld_deterministic_residual_ablations import rows_fixture
import evaluate_miniworld_deterministic_residual_ablations as evaluate


def inputs():
    sample = {'initial_latent': torch.zeros(1, 48, 1, 16, 28), 'rgb': torch.zeros(9, 256, 448, 3, dtype=torch.uint8),
        'uve_features': torch.ones(4, 384, 16, 28)}
    donor = {'uve_features': torch.full((4, 384, 16, 28), 3.)}
    c = np.zeros((1, 3, 1105, 16, 28), np.float32); c[:, :, 720:1105] = 1; c[:, 1:, :720] = 2
    z = c.copy(); z[:, :, 720:] = 0
    w = c.copy(); w[:, :, 720:1104] = 3
    m = c.copy(); m[:, :, :720] = m[:, :1, :720]
    actual = {name+'_condition': value for name, value in zip(('correct', *audit.ARMS), (c, z, w, m))}
    actual.update(initial_latent=sample['initial_latent'].numpy().copy(), observed_rgb=sample['rgb'][0].numpy().copy())
    old = {'condition': c.copy(), 'initial_latent': actual['initial_latent'].copy(), 'observed_rgb': actual['observed_rgb'].copy()}
    prior = np.zeros((1, 48, 3, 16, 28), np.float32)
    return actual, old, prior, sample, donor


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_actual_interventions_preserve_recipient_and_match_donor(self):
        actual, old, prior, sample, donor = inputs()
        _, hashes, changes = audit.validate_interventions(actual, old, prior, prior, sample, donor, Checks())
        self.assertEqual(changes['wrong_uve_feature_max_abs_difference'], 2.)
        self.assertEqual(changes['zero_motion_pose_max_abs_difference'], 2.)
        self.assertEqual(hashes['observed_seed_sha256'], audit.arrsha(old['initial_latent']))
        # Poisoned unused labels cannot enter the saved observed-input checks.
        sample['future_rgb'] = object(); donor['target_latents'] = object()
        audit.validate_interventions(actual, old, prior, prior, sample, donor, Checks())
        for change in ('noise', 'seed', 'rgb', 'prior', 'zero_pose', 'zero_validity', 'donor_feature', 'wrong_pose', 'motion_uve', 'motion_time'):
            a = copy.deepcopy(actual); p = prior.copy()
            if change == 'noise': a['gaussian_noise'] = np.ones(1)
            elif change == 'seed': a['initial_latent'][0, 0, 0, 0, 0] = 1
            elif change == 'rgb': a['observed_rgb'][0, 0, 0] = 1
            elif change == 'prior': p[0, 0, 1, 0, 0] = 1
            elif change == 'zero_pose': a['zero_uve_condition'][0, 1, 0, 0, 0] = 3
            elif change == 'zero_validity': a['zero_uve_condition'][:, :, 1104:] = 1
            elif change == 'donor_feature': a['wrong_uve_condition'][0, 1, 720, 0, 0] = 2
            elif change == 'wrong_pose': a['wrong_uve_condition'][0, 1, 0, 0, 0] = 3
            elif change == 'motion_uve': a['zero_motion_condition'][0, 1, 720, 0, 0] = 0
            else: a['zero_motion_condition'][0, 2, 0, 0, 0] = 2
            with self.subTest(change=change), self.assertRaises(AssertionError):
                audit.validate_interventions(a, old, p, prior, sample, donor, Checks())

    def test_independent_donor_mapping_same_dev_different_route(self):
        data = {f'r{r}-{w}': {'sample_id': f'r{r}-{w}', 'route': f'car|2018-01-0{r+1}--10-00-00',
            'recording_day': f'2018-01-0{r+1}', 'eval_partition': 'dev', 'split': 'val'} for r in range(4) for w in range(8)}
        ids = sorted(data)
        got = audit.donors_from_identity(ids, data, Checks())
        self.assertEqual(got, deterministic_donors(list(data.values()), 17))
        self.assertEqual(got, audit.donors_from_identity(list(reversed(ids)), data, Checks()))
        for sid, donor in got.items(): self.assertNotEqual(data[sid]['route'], data[donor]['route'])
        changed = copy.deepcopy(data); changed[ids[-1]]['eval_partition'] = 'test'
        with self.assertRaises(AssertionError): audit.donors_from_identity(ids, changed, Checks())

    def test_independent_128_row_route_ci_matches_frozen_evaluator(self):
        samples, rows = rows_fixture(); expected = evaluate.summarize(rows, samples)
        actual = audit.recompute_summary(rows, samples, Checks())
        for key, value in actual.items(): audit.compare_tree(value, expected[key], Checks())
        self.assertAlmostEqual(actual['ablation_minus_correct'][evaluate.MODE+'__zero_uve']['lpips']['route_bootstrap_95pct'][0], .2)
        self.assertNotIn('development_quality_gate', actual)
        for changed in (rows[:-1], rows+[rows[0]], rows[:-1]+[rows[0]]):
            with self.assertRaises(AssertionError): audit.recompute_summary(changed, samples, Checks())

    def test_pending_does_not_load_payload_metric_or_write_passed(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(audit, 'load_metric', side_effect=AssertionError('No metric')), \
                patch.object(audit.torch, 'load', side_effect=AssertionError('No payload')):
            out = Path(directory); result = audit.audit(out, metadata_only=True)
            self.assertEqual(result['status'], 'pending_evaluation'); self.assertFalse(result['audit_written'])
            self.assertFalse(result['cuda_initialized']); self.assertEqual(list(out.iterdir()), [])
            with self.assertRaises(FileNotFoundError): audit.audit(out)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__': unittest.main(verbosity=2)
