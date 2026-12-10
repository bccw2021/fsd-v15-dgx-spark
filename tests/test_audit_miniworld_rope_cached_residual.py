"""CPU contracts for exact-table reuse evidence, never a GPU timing result."""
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
import audit_miniworld_rope_cached_residual as audit
from audit_miniworld_lora_common import Checks
from benchmark_miniworld_rope_cached_residual import interleaved_schedule, timing_summary
from test_audit_miniworld_fast_residual import timing


def metadata():
    return dict(schema='miniworld-two-frame-rope-cache-v1', device='cuda:0',
        cache_key=dict(num_frames=2, start_frame=0, device='cuda:0'), shape=[896, 72], dtype='torch.float32',
        cache_bytes=2*896*72*4, original_two_frame_build_calls=1,
        table_source='Actual original _get_freqs(2,same device,start_frame=0); never a three-frame slice',
        three_frame_table_replaced=False, parameters_or_buffers_replaced=False, gpu_parity_or_speed_verified=False,
        table_build_autocast_enabled=False, table_build_autocast_dtype='torch.float16',
        restored=True, model_tensors_unchanged=True, cached_tables_unchanged=True,
        cache_hits=1008, delegated_calls=1008)


class RopeAuditTests(unittest.TestCase):
    def test_per_prediction_original56hits_and56_seq3delegates_only_in_cached_arm(self):
        for arm in audit.ARMS:
            row = timing('fused_bf16'); count = 56 if arm == audit.ARMS[1] else 0
            row.update(rope_cache_used=bool(count), rope_cache_hits=count, rope_cache_delegated_calls=count)
            audit.validate_rope_timing(row, arm, {'condition_sha256': 'condition'}, ['originalfp32'], Checks())
            for key, value in (('rope_cache_hits', count+1), ('rope_cache_used', not bool(count)),
                    ('rope_cache_delegated_calls', count+1), ('noise_sha256', 'fake')):
                bad = {**row, key: value}
                with self.subTest(arm=arm, key=key), self.assertRaises(AssertionError):
                    audit.validate_rope_timing(bad, arm, {'condition_sha256': 'condition'}, ['originalfp32'], Checks())

    def test_actual_device_table_metadata_and_restoration_guards(self):
        audit.validate_cache_metadata(metadata(), Checks())
        for key, value in (('cache_key', dict(num_frames=3, start_frame=0, device='cuda:0')),
                ('dtype', 'torch.bfloat16'), ('device', 'cpu'), ('three_frame_table_replaced', True),
                ('restored', False), ('cache_hits', 56), ('delegated_calls', 0), ('original_two_frame_build_calls', 56)):
            bad = {**metadata(), key: value}
            with self.subTest(key=key), self.assertRaises(AssertionError): audit.validate_cache_metadata(bad, Checks())
        # Partial failed runs may have fewer calls and must not claim completion.
        audit.validate_cache_metadata({**metadata(), 'cache_hits': 0, 'delegated_calls': 0}, Checks(), complete=False)

    def test_all24_independent_pairs_repeats_and_wall_summary(self):
        ids = ['a', 'b', 'c', 'd']; self.assertEqual(audit.schedule(ids), interleaved_schedule(ids))
        rows = []; arrays = {}
        for i, entry in enumerate(audit.schedule(ids)):
            rows.append({**entry, 'raw_file': str(i), 'timing': {'generation_seconds': .8+.002*i}})
            arrays[str(i)] = dict(prediction=np.zeros((9, 1, 1, 3), np.uint8), latents=np.zeros((1, 2, 3, 1, 1), np.float32))
        out = audit.recompute_pairs(rows, arrays, ids, Checks())
        self.assertTrue(out['all_pairs_exact']); self.assertEqual(len(out['pairs']), 12); self.assertEqual(len(out['repetitions']), 16)
        self.assertEqual(audit.recompute_summary(rows, Checks()), timing_summary(rows))
        arrays['23']['latents'][0, 0, 2, 0, 0] += .1
        out = audit.recompute_pairs(rows, arrays, ids, Checks())
        self.assertFalse(out['all_pairs_exact']); self.assertFalse(out['all_repetitions_exact'])

    def test_failed_prerequisite_cannot_be_passed(self):
        evidence = dict(all_pairs_exact=True, all_repetitions_exact=True, all_prerequisites_exact=False, all_measured_latents_exact=True)
        result = dict(status='complete', failure=None, schedule_output_equivalent_on_fixed_previews=True)
        with self.assertRaises(AssertionError): audit.outcome(result, evidence, Checks())
        failed = dict(status='failed_parity', failure=dict(status='failed_parity', stage='rope_cache_BF16_exact_parity'),
            schedule_output_equivalent_on_fixed_previews=False)
        self.assertEqual(audit.outcome(failed, evidence, Checks()), 'failure_evidence_recorded')

    def test_pending_reads_no_payload_and_never_creates_audit(self):
        with tempfile.TemporaryDirectory() as d, patch.object(audit.torch, 'load', side_effect=AssertionError('No payload')):
            out = Path(d); value = audit.audit(out, metadata_only=True)
            self.assertEqual(value['status'], 'pending_benchmark'); self.assertFalse(value['audit_written'])
            self.assertFalse(value['cuda_initialized']); self.assertEqual(list(out.iterdir()), [])
            with self.assertRaises(FileNotFoundError): audit.audit(out)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__': unittest.main(verbosity=2)
