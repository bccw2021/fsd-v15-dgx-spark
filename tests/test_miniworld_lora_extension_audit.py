"""Independent origin and historical-time rejection tests for extension audits."""
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from audit_miniworld_lora_common import Checks
from audit_miniworld_lora_extension import check_reused_row,check_generated_row


class ExtensionAuditTests(unittest.TestCase):
    def test_copied_baseline_preserves_every_original_field_and_timing(self):
        old={"sample_id":"one","mode":"incumbent","generation_seconds":9.25,"lpips":.2,
             "lpips_per_frame":[.2]*8,"noise_sha256":"unchanged","raw_sha256":"bytes"}
        provenance={"audit_sha256":"audit"}
        row={**old,"measurement_origin":"copied_from_audited_reference","generation_timing_is_current_run":False,"reference_provenance":provenance}
        check_reused_row(row,old,provenance,Checks())
        for update in ({"generation_seconds":.5},{"lpips":.1},{"generation_timing_is_current_run":True},
                       {"reference_provenance":{"audit_sha256":"other"}},{"measurement_origin":"generated_in_this_extension"},
                       {"new_unrecorded_field":True}):
            with self.assertRaises(AssertionError):check_reused_row({**row,**update},old,provenance,Checks())

    def test_generated_candidate_cannot_claim_copied_origin_or_historical_time(self):
        row={"measurement_origin":"generated_in_this_extension","generation_timing_is_current_run":True}
        check_generated_row(row,Checks())
        for update in ({"measurement_origin":"copied_from_audited_reference"},{"generation_timing_is_current_run":False},
                       {"reference_provenance":{}}):
            with self.assertRaises(AssertionError):check_generated_row({**row,**update},Checks())


if __name__=="__main__":unittest.main(verbosity=2)
