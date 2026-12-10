"""Tiny CPU contracts: persisted parity, wall accounting and failed-run scope."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import copy
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'source/MiniWorld')]
import audit_miniworld_overlapped_residual as audit
from audit_miniworld_lora_common import Checks
from benchmark_miniworld_overlapped_residual import interleaved_schedule, timing_summary


def fixtures():
    ids = ['a', 'b', 'c', 'd']; rows = []; arrays = {}
    for entry in audit.schedule(ids):
        key = str(len(rows)); t = .7+.01*entry['window_index']+.003*entry['repetition']
        t += .2 if entry['arm'] == 'overlap_bf16' else 0
        rows.append({**entry, 'raw_file': key, 'timing': {'generation_seconds': t}})
        arrays[key] = {'prediction': np.full((9, 2, 2, 3), entry['window_index'], np.uint8),
            'latents': np.full((1, 2, 3, 2, 2), entry['window_index'], np.float32)}
    return ids, rows, arrays


class OverlapAuditTests(unittest.TestCase):
    def test_schedule_all24_independent_outputs_and_pair_repeats(self):
        ids, rows, arrays = fixtures()
        self.assertEqual(audit.schedule(ids), interleaved_schedule(ids))
        result = audit.recompute_pairs(rows, arrays, ids, Checks())
        self.assertEqual(len(result['pairs']), 12); self.assertEqual(len(result['repetitions']), 16)
        self.assertTrue(result['all_pairs_exact']); self.assertTrue(result['all_repetitions_exact'])
        arrays[rows[-1]['raw_file']]['prediction'][1, 0, 0, 0] += 1
        changed = audit.recompute_pairs(rows, arrays, ids, Checks())
        self.assertFalse(changed['all_pairs_exact']); self.assertFalse(changed['all_repetitions_exact'])
        with self.assertRaises(AssertionError): audit.recompute_pairs(rows[:-1], arrays, ids, Checks())
        with self.assertRaises(ValueError): audit.schedule(ids[:3])

    def test_wall_summary_ignores_event_sums(self):
        ids, rows, arrays = fixtures()
        for r in rows: r['timing']['model_gpu_seconds'] = [100., 100.]
        summary = audit.recompute_summary(rows, Checks())
        self.assertEqual(summary, timing_summary(rows))
        self.assertAlmostEqual(summary['paired_overlap_minus_serial_wall_s']['median'], .2)
        self.assertLess(summary['overlap_bf16']['max_generation_s'], 1.)

    def test_overlap_events_are_bounds_not_additive_and_scope_is_strict(self):
        hashes = {'observed_seed_sha256': 'seed', 'prior_sha256': 'prior', 'condition_sha256': 'c'}
        row = {**hashes, 'prediction_kind': 'deterministic_static_prior_residual', 'time': .5,
            'model_forward_calls': 2, 'gaussian_noise_used': False, 'teacher_prefix': False, 'vae_dtype': 'bfloat16',
            'condition_shape': [1, 3, 1105, 16, 28], 'condition_dtype': 'torch.float32',
            'decoder_precision': {'weights': 'all_bf16', 'autocast_dtype': 'torch.bfloat16',
                'channels_last_3d': True, 'conv3d_modules': 62, 'scale': []},
            'timing_schedule': audit.OVERLAP_SCHEDULE, 'nonfinite_raw_elements_per_chunk': [0, 0],
            'event_interval_warning': 'GPU intervals can overlap; synchronized generation_seconds is the wall measurement',
            'generation_seconds': 1., 'gpu_span_seconds': .98, 'first_four_future_ready_gpu_seconds': .7,
            'full_eight_future_ready_gpu_seconds': .97, 'model_gpu_seconds': [.6, .6],
            'decode_gpu_seconds': [.6, .6], 'peak_cuda_allocated_bytes': 1000}
        for k in ('decode_begin_reset_included', 'decode_end_included', 'finite_check_gpu_reduction_included'): row[k] = True
        for k in ('finite_check_cpu_read_included', 'rgb_conversion_and_cpu_transfer_included', 'causal_encoders_included',
            'stream_creation_included', 'input_hash_and_precision_validation_included', 'compiled_by_helper',
            'attention_merged_by_helper', 'quality_and_speed_verified'): row[k] = False
        audit.validate_overlap_timing(row, hashes, [], Checks())
        for key, value in (('first_four_future_ready_gpu_seconds', 1.1), ('nonfinite_raw_elements_per_chunk', [1, 0]),
                ('prior_sha256', 'changed'), ('quality_and_speed_verified', True), ('noise_sha256', 'fake')):
            bad = copy.deepcopy(row); bad[key] = value
            with self.subTest(key=key), self.assertRaises(AssertionError): audit.validate_overlap_timing(bad, hashes, [], Checks())

    def test_failed_parity_never_passed_even_if_recorded_and_complete_requires_all(self):
        evidence = dict(all_pairs_exact=True, all_repetitions_exact=True,
            all_prerequisites_exact=True, all_measured_latents_exact=True)
        complete = dict(status='complete', failure=None, schedule_output_equivalent_on_fixed_previews=True)
        self.assertEqual(audit.outcome(complete, evidence, Checks()), 'passed')
        failed = dict(status='failed_parity', failure={'status': 'failed_parity', 'stage': 'saved_output_recheck'},
            schedule_output_equivalent_on_fixed_previews=False)
        self.assertEqual(audit.outcome(failed, {**evidence, 'all_pairs_exact': False}, Checks()), 'failure_evidence_recorded')
        with self.assertRaises(AssertionError): audit.outcome(complete, {**evidence, 'all_pairs_exact': False}, Checks())
        with self.assertRaises(AssertionError): audit.outcome({**failed, 'schedule_output_equivalent_on_fixed_previews': True}, evidence, Checks())

    def test_missing_metadata_does_not_load_payload_or_write_audit(self):
        with tempfile.TemporaryDirectory() as d, patch.object(audit.torch, 'load', side_effect=AssertionError('No payload')):
            out = Path(d); result = audit.audit(out, metadata_only=True)
            self.assertEqual(result['status'], 'pending_benchmark'); self.assertFalse(result['audit_written'])
            self.assertFalse(result['cuda_initialized']); self.assertEqual(list(out.iterdir()), [])
            with self.assertRaises(FileNotFoundError): audit.audit(out)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__': unittest.main(verbosity=2)
