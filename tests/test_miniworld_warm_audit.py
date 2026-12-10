"""CPU positive/negative controls for warm-start evidence reconstruction/audit."""
from __future__ import annotations
import copy
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from export_miniworld_warm_inputs import validate_reconstruction, bindings
from evaluate_miniworld_lora_ablations import condition_hashes
from evaluate_miniworld_expanded import tensor_digest
from audit_miniworld_warm_start import array_digest, inside, check_copied, check_mixed, check_costs, source_trace, statistics
from audit_miniworld_lora_common import Checks
from test_miniworld_lora_warm_start import rows,samples
from evaluate_miniworld_lora_warm_start import summarize


class WarmAuditTests(unittest.TestCase):
    def test_posthoc_noise_and_condition_must_match_original_hashes_before_acceptance(self):
        noise=torch.randn((1,48,3,16,28),generator=torch.Generator().manual_seed(17))
        condition=torch.ones((1,3,1105,16,28))
        row={"noise_seed":123,"noise_sha256":tensor_digest(noise),**condition_hashes(condition)}
        valid=validate_reconstruction(noise,condition,123,row)
        self.assertEqual(valid["noise_sha256"],array_digest(noise))
        changed=noise.clone();changed[0,0,0,0,0]+=1
        for n,c,seed in ((changed,condition,123),(noise,condition+1,123),(noise,condition,124),
                (noise.to(torch.bfloat16),condition,123),(noise,condition[:,:,:720],123)):
            with self.assertRaises(ValueError):validate_reconstruction(n,c,seed,row)

    def test_incomplete_original_run_or_escaping_artifact_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):bindings(folder)
            for path in ("../outside","/tmp/outside","different/file"):
                with self.assertRaises(AssertionError):inside(folder,path,"raw")
            self.assertEqual(inside(folder,"raw/a.npz","raw"),Path(folder)/"raw/a.npz")

    def test_copied_rows_preserve_full_original_metric_timing_and_reference_provenance(self):
        original={"mode":"lora500_scale0.01","lpips":.12,"generation_seconds":3.}
        provenance={"audit_sha256":"audit"};row={**original,"split":"val","start_noise_time":1.,
            "measurement_origin":"copied_from_audited_reference","generation_timing_is_current_run":False,
            "reference_provenance":provenance}
        check_copied(row,original,provenance,Checks(),original["mode"])
        for change in ({"generation_seconds":1.},{"generation_timing_is_current_run":True},
            {"lpips":.1},{"reference_provenance":{}},{"extra":True}):
            with self.assertRaises(AssertionError):check_copied({**row,**change},original,provenance,Checks(),original["mode"])

    def test_independent_mixed_hashes_detect_seed_noise_prior_and_time_changes(self):
        prior=torch.full((1,2,3,2,2),2.);noise=torch.full_like(prior,-3.);seed=torch.full((1,2,1,2,2),7.)
        for t0 in (.25,.5,.75,1.):
            mixed=(1-t0)*prior+t0*noise
            row={"start_noise_time":t0,"noise_sha256":array_digest(noise),"prior_sha256":array_digest(prior),
                "observed_seed_sha256":array_digest(seed),"mixed_initialization_sha256_before_seed_clamp":array_digest(mixed)}
            mixed[:,:,:1]=seed;row["mixed_initialization_sha256_after_seed_clamp"]=array_digest(mixed)
            check_mixed(row,prior if t0<1 else None,noise,seed,Checks())
            for bad in ({"mixed_initialization_sha256_before_seed_clamp":"bad"},
                {"mixed_initialization_sha256_after_seed_clamp":"bad"},{"noise_sha256":"bad"},{"observed_seed_sha256":"bad"}):
                with self.assertRaises(AssertionError):check_mixed({**row,**bad},prior,noise,seed,Checks())

    def test_per_alternative_full_encoding_cost_and_stream_intervals_are_enforced(self):
        encoder={"prior_encode_seconds":.3,"condition_seconds":.1}
        row={"mode":"t0_0.25","generation_seconds":2.,"prior_encode_seconds":.3,"condition_seconds":.1,
            "decode_seconds":.7,"decode_chunk_seconds":[.4,.3],"stream_group_ready_seconds":[1.,1.9],
            "standalone_inference_seconds_including_prior_encode":2.4,"first_four_future_ready_seconds":1.,
            "all_eight_future_ready_seconds":1.9,"second_four_future_interval_seconds":.9,
            "measurement_origin":"generated_in_this_warm_start_evaluation","generation_timing_is_current_run":True,
            "condition_used":True,"sampling_steps":8,"cfg":1.,"vae_dtype":"float32","start_noise_time":.25,
            "sampler":{"model_forward_calls":17,"start_noise_time":.25}}
        check_costs(row,encoder,Checks())
        for change in ({"standalone_inference_seconds_including_prior_encode":2.2},{"prior_encode_seconds":.1},
            {"sampling_steps":4},{"second_four_future_interval_seconds":1.},{"generation_seconds":float("nan")}):
            with self.assertRaises(AssertionError):check_costs({**row,**change},encoder,Checks())

    def test_source_trace_preserves_single_current_rgb_and_parity_before_prior(self):
        trace=source_trace(Checks())
        self.assertEqual(trace["observed_rgb_index"],0)
        self.assertTrue(trace["exact_t1_gate_precedes_prior_loop_source"])
        self.assertFalse(trace["prior_encoder_reexecuted_on_CPU"])

    def test_independent_statistics_match_saved_route_bootstrap_and_reject_tampering(self):
        values=rows()
        for row in values:
            row["lpips"]+=int(row["sample_id"][3:])/1000
            if row["mode"]=="t0_0.25":row["lpips"]-=.01
        result=summarize(values,samples(),"lora500_scale0.01")
        independent=statistics(values,"lora500_scale0.01",Checks(),result)
        self.assertEqual(independent["summary"],result["summary"])
        for mutate in (lambda r:r.update(bootstrap_draws=1000),
            lambda r:r["paired_differences"]["t0_0.25"]["lora500_scale0.01"]["lpips"].update(route_bootstrap_95pct=[0.,1.]),
            lambda r:r["summary"]["static_prior_decode"].update(lpips=.9),
            lambda r:r["timing_seconds"]["t0_0.5"]["prior_encode_seconds"].update(max=0.)):
            bad=copy.deepcopy(result);mutate(bad)
            with self.assertRaises(AssertionError):statistics(values,"lora500_scale0.01",Checks(),bad)


if __name__=="__main__":
    torch.set_num_threads(1);unittest.main(verbosity=2)
