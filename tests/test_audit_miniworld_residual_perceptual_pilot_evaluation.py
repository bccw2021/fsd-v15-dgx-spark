"""Independent aggregation and artifact-scope guards, CPU only."""
from contextlib import redirect_stdout
import copy
import io
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'tests')]
import audit_miniworld_residual_perceptual_pilot_evaluation as a
import evaluate_miniworld_residual_perceptual_pilot as e
from test_evaluate_miniworld_residual_perceptual_pilot import fixture
from audit_miniworld_lora_common import Checks


class AuditTests(unittest.TestCase):
    def test_independent_numpy_route_ci_matches_contract_and_effect_direction(self):
        samples,rows=fixture()
        # Nonconstant route differences ensure this exercises route bootstrap,
        # not a degenerate CI over identical synthetic values.
        for row in rows:
            if row['mode']==a.MODES['perceptual4']:
                route=int(row['route'][-1]);row['lpips']+=route*.02;row['ssim']-=route*.005
        independent=a.recompute_summary(rows,samples,Checks());expected=e.summarize(rows,samples)
        for key,value in independent.items():a.compare_tree(value,expected[key],Checks())
        delta=np.array([-.05,-.03,-.01,.01]);draws=np.random.default_rng(17).integers(0,4,(10000,4))
        np.testing.assert_allclose(independent['perceptual4_minus_control']['lpips']['route_bootstrap_95pct'],
            np.quantile(delta[draws].mean(1),[.025,.975]),atol=1e-14)

    def test_timing_excludes_encoder_costs_without_fabricating_zero_measurements(self):
        row=dict(generation_seconds=1.,model_seconds=.2,decode_seconds=.7,decode_chunk_seconds=[.3,.4],
            first_four_future_ready_seconds=.55,full_eight_future_ready_seconds=.98,
            second_four_future_interval_seconds=.43,peak_cuda_allocated_bytes=100,
            timing_schedule='Both full-prefix DiT forwards finish before streaming VAE2+1 decode; first-ready includes both forwards')
        original=copy.deepcopy(row);a.validate_cached_timing(row,Checks());self.assertEqual(row,original)
        for key,value in [('prior_encode_seconds',0.),('condition_seconds',0.),('decode_seconds',.3),
            ('first_four_future_ready_seconds',.1),('full_eight_future_ready_seconds',1.1)]:
            bad={**row,key:value}
            with self.subTest(key=key),self.assertRaises(AssertionError):a.validate_cached_timing(bad,Checks())

    def test_historical_copy_only_allows_documented_timing_origin_and_directory_marks(self):
        old={'lpips':.2,'raw_sha256':'original','raw_directory':'old','measurement_origin':'old','generation_timing_is_current_run':True}
        row={**old,'raw_directory':'new','measurement_origin':'copied_audited_residual_reference','generation_timing_is_current_run':False}
        a.validate_historical(row,old,Checks())
        for key,value in [('lpips',.1),('raw_sha256','different'),('generation_timing_is_current_run',True)]:
            with self.subTest(key=key),self.assertRaises(AssertionError):a.validate_historical({**row,key:value},old,Checks())

    def test_pending_mode_cannot_claim_passed_or_create_output(self):
        with tempfile.TemporaryDirectory() as temp,redirect_stdout(io.StringIO()):
            out=Path(temp)/'not-created';result=a.audit(out,metadata_only=True)
            self.assertEqual(result['status'],'pending_evaluation');self.assertFalse(result['audit_passed'])
            self.assertFalse(result['cuda_initialized']);self.assertFalse(out.exists())
            with self.assertRaises(FileNotFoundError):a.audit(out)


if __name__=='__main__':unittest.main(verbosity=2)
