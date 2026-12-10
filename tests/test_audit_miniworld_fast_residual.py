"""CPU contracts for the bounded residual decoder benchmark auditor."""
from pathlib import Path
import copy
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'source/MiniWorld')]
import audit_miniworld_fast_residual as audit
from audit_miniworld_lora_common import Checks


def timing(arm):
    row = {'prediction_kind': 'deterministic_static_prior_residual', 'time': .5,
        'current_slot': 2, 'model_forward_calls': 2, 'generated_prefix_latents': 1,
        'generated_prefix_detached': True, 'teacher_prefix': False, 'gaussian_noise_used': False,
        'seed_source': 'independent observed latent; static-prior slot0 ignored', 'sampling_steps': None,
        'cfg': 1., 'vae_dtype': 'float32' if arm == 'original_fp32' else 'bfloat16',
        'generation_seconds': 1., 'model_seconds': .2, 'decode_seconds': .3,
        'decode_chunk_seconds': [.1, .2], 'first_four_future_ready_seconds': .4,
        'full_eight_future_ready_seconds': .8, 'second_four_future_interval_seconds': .4,
        'peak_cuda_allocated_bytes': 10, 'condition_sha256': 'condition',
        'timing_schedule': audit.ORIGINAL_SCHEDULE if arm == 'original_fp32' else audit.FAST_SCHEDULE}
    if arm != 'original_fp32':
        row.update(decoder_precision={'weights': 'all_bf16', 'autocast_dtype': 'torch.bfloat16',
            'channels_last_3d': True, 'conv3d_modules': 1, 'scale': ['originalfp32']},
            nonfinite_raw_elements_per_chunk=[0, 0])
        for k in ('decode_begin_reset_included', 'decode_end_included', 'finite_check_gpu_reduction_included'): row[k] = True
        for k in ('finite_check_cpu_read_included', 'rgb_conversion_and_cpu_transfer_included',
            'causal_encoders_included', 'input_hash_and_precision_validation_included',
            'compiled_by_helper', 'attention_merged_by_helper'): row[k] = False
    return row


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_deterministic_timing_no_noise_and_precision_guards(self):
        for arm in audit.ARMS:
            audit.validate_run_timing(timing(arm), arm, {'condition_sha256': 'condition'}, ['originalfp32'], Checks())
        for change in ('noise', 'fakehash', 'prefix', 'calls', 'time', 'hash', 'dtype', 'scale', 'finite', 'begin', 'cost'):
            row = timing('fused_bf16')
            if change == 'noise': row['gaussian_noise_used'] = True
            elif change == 'fakehash': row['noise_sha256'] = 'invented'
            elif change == 'prefix': row['teacher_prefix'] = True
            elif change == 'calls': row['model_forward_calls'] = 1
            elif change == 'time': row['time'] = .25
            elif change == 'hash': row['condition_sha256'] = 'changed'
            elif change == 'dtype': row['vae_dtype'] = 'float32'
            elif change == 'scale': row['decoder_precision']['scale'] = ['bf16-rounded']
            elif change == 'finite': row['nonfinite_raw_elements_per_chunk'] = [0, 1]
            elif change == 'begin': row['decode_begin_reset_included'] = False
            else: row['decode_seconds'] += .1
            with self.subTest(change=change), self.assertRaises(AssertionError):
                audit.validate_run_timing(row, 'fused_bf16', {'condition_sha256': 'condition'}, ['originalfp32'], Checks())

    def test_saved_observed_allowlist_prior_and_independent_seed(self):
        sample = {'rgb': torch.zeros((9, 256, 448, 3), dtype=torch.uint8),
            'initial_latent': torch.full((1, 48, 1, 16, 28), .3), 'uve_features': torch.zeros((4, 384, 16, 28))}
        actual = {'condition': np.zeros((1, 3, 1105, 16, 28), np.float32),
            'initial_latent': sample['initial_latent'].numpy().copy(), 'observed_rgb': sample['rgb'][0].numpy().copy()}
        actual['condition'][:, :, 1104:] = 1
        prior = np.full((1, 48, 3, 16, 28), -.1, np.float32)
        original = audit.observed_hashes(actual, prior, sample, Checks())
        # Prior slot0 deliberately differs from independently encoded seed.
        self.assertNotEqual(original['prior_sha256'], original['observed_seed_sha256'])
        poisoned = {**sample, 'future_rgb': torch.ones(1), 'gaussian_noise': torch.ones(1)}
        self.assertEqual(audit.observed_hashes(actual, prior, poisoned, Checks()), original)
        for change in ('gaussian_noise', 'future_rgb', 'validity', 'seed', 'latest_uve', 'prior_nan'):
            a = copy.deepcopy(actual); p = prior.copy()
            if change in ('gaussian_noise', 'future_rgb'): a[change] = np.ones(1)
            elif change == 'validity': a['condition'][:, :, 1104:] = 0
            elif change == 'seed': a['initial_latent'][0, 0, 0, 0, 0] += 1
            elif change == 'latest_uve': a['condition'][0, 1, 720, 0, 0] += 1
            else: p[0, 0, 1, 0, 0] = np.nan
            with self.subTest(change=change), self.assertRaises(AssertionError): audit.observed_hashes(a, p, sample, Checks())

    def test_raw_parity_and_decoder_only_difference_detected(self):
        seed = np.zeros((1, 48, 1, 16, 28), np.float32)
        raw = {'prediction': np.zeros((9, 256, 448, 3), np.uint8), 'latents': np.zeros((1, 48, 3, 16, 28), np.float32)}
        audit.validate_raw(raw, seed, Checks())
        control = audit.comparison(raw, raw); audit.validate_parity(control, raw, raw, Checks())
        changed = copy.deepcopy(raw); changed['prediction'][8, 0, 0, 0] = 1
        with self.assertRaises(AssertionError): audit.validate_parity(control, changed, raw, Checks())
        changed = copy.deepcopy(raw); changed['latents'][0, 0, 2, 0, 0] = .1
        self.assertFalse(audit.comparison(changed, raw)['latent_exact'])
        changed['latents'][0, 0, 0, 0, 0] = .1
        with self.assertRaises(AssertionError): audit.validate_raw(changed, seed, Checks())

    def test_pending_metadata_no_payload_model_metric_or_audit_write(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(audit, 'load_metric', side_effect=AssertionError('No metric')), \
                patch.object(audit.torch, 'load', side_effect=AssertionError('No payload')):
            result = audit.audit(Path(directory), metadata_only=True)
            self.assertEqual(result['status'], 'pending_benchmark')
            self.assertFalse(result['audit_written']); self.assertFalse(result['cuda_initialized'])
            self.assertEqual(list(Path(directory).iterdir()), [])
            with self.assertRaises(FileNotFoundError): audit.audit(Path(directory))
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__': unittest.main(verbosity=2)
