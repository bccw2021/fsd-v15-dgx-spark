"""CPU formula, original gate and pending-result checks for blend auditor."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'source/MiniWorld')]
import audit_miniworld_residual_blend as audit
from audit_miniworld_lora_common import Checks
from evaluate_miniworld_postprocess import postprocess


class BlendAuditTests(unittest.TestCase):
    def test_independent_exact_pixels_endpoints_and_round_even(self):
        generated = np.arange(9*2*3*3, dtype=np.uint8).reshape(9, 2, 3, 3)
        current = np.full((2, 3, 3), 129, np.uint8)
        for alpha in (0., *audit.ALPHAS, 1.):
            actual = audit.exact_blend(generated, current, alpha)
            expected, gate = postprocess(generated, current, alpha=alpha, speed_mps=0., stationary_gate=False)
            self.assertFalse(gate); self.assertTrue(np.array_equal(actual, expected))
        self.assertTrue(np.array_equal(audit.exact_blend(generated, current, 0.), np.repeat(current[None], 9, axis=0)))
        self.assertTrue(np.array_equal(audit.exact_blend(generated, current, 1.), generated))
        values = np.array([1, 3, 5], np.uint8).reshape(1, 1, 1, 3)
        self.assertEqual(audit.exact_blend(values, np.zeros((1, 1, 3), np.uint8), .5).flatten().tolist(), [0, 2, 2])
        with self.assertRaises(ValueError): audit.exact_blend(generated, current, .6)
        with self.assertRaises(ValueError): audit.exact_blend(generated.astype(np.float32), current, .5)

    def test_original_three_baseline_strict_gate_and_route_bootstrap(self):
        samples = [{'sample_id': f'{r}-{w}', 'route': f'r{r}'} for r in range(4) for w in range(8)]
        rows = []
        for s in samples:
            for mode in (*audit.BASELINES, *(f'residual2048_alpha{a:g}' for a in audit.ALPHAS)):
                row = {**s, 'mode': mode, 'lpips': .2, 'ssim': .8, 'psnr_db': 20.}
                if mode == audit.MODE: row.update(lpips=.05, ssim=.95)
                if mode.startswith('residual2048_alpha'): row.update(lpips=.1, ssim=.9)
                rows.append(row)
        result = audit.recompute_summary(rows, samples, Checks())
        self.assertTrue(all(result['development_gate'].values()))
        # Source-model comparison is diagnostic; it is not a fourth baseline gate.
        self.assertGreater(result['paired_differences']['residual2048_alpha0.25'][audit.MODE]['lpips']['route_bootstrap_95pct'][0], 0)
        for mode in result['paired_differences']:
            ci = result['paired_differences'][mode]['repeat_current']['lpips']
            self.assertAlmostEqual(ci['route_equal_mean'], -.1); self.assertEqual(ci['bootstrap_replicates'], 10000)
            self.assertEqual(ci['bootstrap_seed'], 17)
        for row in rows:
            if row['mode'] == 'residual2048_alpha0.25': row.update(lpips=.2, ssim=.8)
        self.assertFalse(audit.recompute_summary(rows, samples, Checks())['development_gate']['residual2048_alpha0.25'])
        with self.assertRaises(AssertionError): audit.recompute_summary(rows[:-1], samples, Checks())

    def test_missing_results_are_pending_without_metric_or_payload(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(audit, 'load_metric', side_effect=AssertionError('No metric')), \
                patch.object(audit.torch, 'load', side_effect=AssertionError('No payload')):
            out = Path(directory); result = audit.audit(out, metadata_only=True)
            self.assertEqual(result['status'], 'pending_evaluation'); self.assertFalse(result['audit_written'])
            self.assertFalse(result['cuda_initialized']); self.assertEqual(list(out.iterdir()), [])
            with self.assertRaises(FileNotFoundError): audit.audit(out)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__': unittest.main(verbosity=2)
