"""CPU pairing, route-bootstrap, crossed controls and reporting checks."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import summarize_miniworld_motion as summary


def fixture(routes=7):
    values = {"repeat_current": (.30, .70), "static_base": (.40, .60), "motion_base": (.35, .65),
              "static_uve": (.32, .68), "motion_uve": (.20, .80), "static_uve_motion_pose": (.30, .70),
              "motion_uve_static_pose": (.25, .75), "motion_uve_wrong_speed": (.22, .78)}
    rows, expected = [], []
    for index in range(routes):
        sid, route, day = f"window-{index}", f"route-{index}", f"2020-01-{index+1:02d}"
        expected.append(dict(sample_id=sid, route=route, partition="test", recording_day=day))
        for mode, (lpips, ssim) in values.items():
            row = dict(expected[-1], mode=mode, lpips=lpips, ssim=ssim, psnr_db=20 + 10 * ssim,
                       generation_seconds=0. if mode == "repeat_current" else 2.)
            if mode == "motion_uve_wrong_speed":
                row["condition_metadata"] = {"donor_sample_id": f"window-{(index+1)%routes}",
                                             "recipient_observed_speed_mps": 10. + index,
                                             "donor_observed_speed_mps": 10. + (index+1) % routes}
            rows.append(row)
    return {"rows": rows, "expected_samples": expected,
            "provenance": {"evaluation_contract": {"observed_frame_excluded": True, "paired_noise": True,
                             "recording_day_disjoint": True, "test_not_used_for_selection": True}},
            "scale_selection": {"selected_scale": .03, "candidates": [
                {"scale": scale, "dev_route_equal_lpips": score} for scale, score in zip(summary.SCALES, (.4, .3, .2, .25, .27))]},
            "checkpoint_selection": {"selected_step": 1000}}


class MotionSummaryTests(unittest.TestCase):
    def test_complete_paired_gate_and_runner_contract_aliases(self):
        result = summary.summarize_report(fixture(), bootstrap_samples=200)
        self.assertEqual(result["coverage"]["rows"], 56)
        self.assertEqual(result["coverage"]["routes"], 7)
        self.assertTrue(result["gate"]["passed"])
        self.assertEqual(len(result["gate"]["criteria"]), 6)
        self.assertTrue(result["correct_speed_diagnostic"]["passed"])
        self.assertAlmostEqual(result["correct_speed_diagnostic"]["absolute_speed_difference_mps"]["mean"], 12 / 7)
        self.assertTrue(result["motion_fix_supported"])
        self.assertTrue(result["speed_optimization_eligible"])
        self.assertIs(result["evaluation_contract"]["test_used_for_scale_selection"], False)

    def test_missing_duplicate_nonfinite_and_whole_omitted_window_rejected(self):
        cases = []
        bad = fixture(); bad["rows"].pop(); cases.append((bad, "Missing pairs"))
        bad = fixture(); bad["rows"].append(copy.deepcopy(bad["rows"][0])); cases.append((bad, "Duplicate pair"))
        bad = fixture(); bad["rows"] = bad["rows"][8:]; cases.append((bad, "Expected sample coverage mismatch"))
        bad = fixture(); bad["rows"][0]["partition"] = "dev"; cases.append((bad, "Only test rows"))
        for value in (float("nan"), float("inf"), True, "0.2"):
            bad = fixture(); bad["rows"][0]["lpips"] = value; cases.append((bad, "Nonfinite or nonnumeric"))
        for bad, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                summary.summarize_report(bad, bootstrap_samples=200)

    def test_identity_day_dependence_and_bad_donor_rejected(self):
        bad = fixture(); bad["rows"][-1]["route"] = "changed-route"
        with self.assertRaises(ValueError):
            summary.summarize_report(bad, bootstrap_samples=200)
        bad = fixture()
        for row in bad["rows"]:
            if row["route"] == "route-1": row["recording_day"] = "2020-01-01"
        with self.assertRaisesRegex(ValueError, "one independently recorded route per day"):
            summary.summarize_report(bad, bootstrap_samples=200)
        bad = fixture()
        bad["rows"][7]["condition_metadata"]["donor_sample_id"] = "window-0"
        with self.assertRaisesRegex(ValueError, "different route"):
            summary.summarize_report(bad, bootstrap_samples=200)

    def test_route_equal_weight_and_bootstrap_use_complete_routes(self):
        data = fixture()
        for number in range(1, 8):
            sid = f"window-0-extra-{number}"
            data["expected_samples"].append(dict(data["expected_samples"][0], sample_id=sid))
            for row in data["rows"][:8]:
                data["rows"].append(dict(row, sample_id=sid))
        for row in data["rows"]:
            if row["mode"] == "motion_uve":
                row["lpips"] = .1 if row["route"] == "route-0" else .42
        result = summary.summarize_report(data, bootstrap_samples=1000, seed=31)
        estimate = result["partitions"]["test"]["paired_motion_uve_minus_comparator"]["static_uve"]["lpips"]
        values = [-.22] + [.10] * 6
        self.assertAlmostEqual(estimate["route_equal_mean"], sum(values) / 7)
        self.assertAlmostEqual(estimate["window_equal_mean"], (-.22 * 8 + .10 * 6) / 14)
        rng = np.random.default_rng(31)
        route_draws = rng.integers(7, size=(1000, 7))
        expected_interval = np.quantile(np.asarray(values)[route_draws].mean(axis=1), [.025, .975])
        np.testing.assert_allclose(estimate["route_bootstrap_95pct"], expected_interval, atol=1e-14)
        self.assertFalse(result["gate"]["passed"])

    def test_crossed_adapter_pose_interaction_is_paired_difference_of_differences(self):
        result = summary.summarize_report(fixture(), bootstrap_samples=200)
        effects = result["factorial_pose_effects"]["contrasts"]
        self.assertAlmostEqual(effects["base_pose_effect"]["metrics"]["lpips"]["route_equal_mean"], -.05)
        self.assertAlmostEqual(effects["static_adapter_pose_effect"]["metrics"]["lpips"]["route_equal_mean"], -.02)
        self.assertAlmostEqual(effects["motion_adapter_pose_effect"]["metrics"]["lpips"]["route_equal_mean"], -.05)
        self.assertAlmostEqual(effects["adapter_pose_interaction"]["metrics"]["lpips"]["route_equal_mean"], -.03)
        self.assertEqual(effects["adapter_pose_interaction"]["coefficients"],
                         {"motion_uve": 1, "motion_uve_static_pose": -1, "static_uve_motion_pose": -1, "static_uve": 1})

    def test_wrong_speed_is_diagnostic_and_not_main_gate(self):
        data = fixture()
        for row in data["rows"]:
            if row["mode"] == "motion_uve_wrong_speed":
                row["lpips"], row["ssim"] = .1, .9
        result = summary.summarize_report(data, bootstrap_samples=200)
        self.assertTrue(result["gate"]["passed"])
        self.assertFalse(result["correct_speed_diagnostic"]["passed"])
        self.assertTrue(result["speed_optimization_eligible"])
        self.assertFalse(result["correct_speed_diagnostic"]["part_of_main_gate"])

    def test_zero_scale_win_or_tie_prevents_motion_success_claim(self):
        for score in (.1, .2):
            data = fixture()
            data["scale_selection"]["candidates"][0]["dev_route_equal_lpips"] = score
            result = summary.summarize_report(data, bootstrap_samples=200)
            self.assertTrue(result["gate"]["passed"])
            self.assertFalse(result["motion_fix_supported"])
            self.assertFalse(result["speed_optimization_eligible"])
            if score == .1:
                self.assertTrue(result["scale_diagnostic"]["zero_wins"])
                with tempfile.TemporaryDirectory() as folder:
                    self.assertIn("不能称为修复成功", summary.render_html(result, Path(folder)))
        bad = fixture(); bad["scale_selection"]["selected_scale"] = .1
        with self.assertRaisesRegex(ValueError, "best nonzero"):
            summary.summarize_report(bad, bootstrap_samples=200)
        bad = fixture(); bad["scale_selection"]["candidates"].pop()
        with self.assertRaisesRegex(ValueError, "Scale grid"):
            summary.summarize_report(bad, bootstrap_samples=200)

    def test_missing_provenance_inventory_scale_and_fewer_routes_cannot_claim_success(self):
        for field in ("provenance", "expected_samples"):
            data = fixture(); data.pop(field)
            result = summary.summarize_report(data, bootstrap_samples=200)
            self.assertFalse(result["gate"]["passed"])
        data = fixture(); data.pop("scale_selection")
        result = summary.summarize_report(data, bootstrap_samples=200)
        self.assertTrue(result["gate"]["passed"])
        self.assertFalse(result["motion_fix_supported"])
        self.assertFalse(summary.summarize_report(fixture(routes=6), bootstrap_samples=200)["gate"]["passed"])
        data = fixture(); data["provenance"]["evaluation_contract"]["test_not_used_for_selection"] = False
        self.assertFalse(summary.summarize_report(data, bootstrap_samples=200)["gate"]["passed"])
        data = fixture(); data["provenance"]["evaluation_contract"]["test_used_for_scale_selection"] = True
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            summary.summarize_report(data, bootstrap_samples=200)

    def test_both_metrics_all_three_comparators_and_favorable_intervals_required(self):
        for comparator in summary.GATE_COMPARATORS:
            data = fixture()
            for row in data["rows"]:
                if row["mode"] == comparator: row["ssim"] = .8
            self.assertFalse(summary.summarize_report(data, bootstrap_samples=200)["gate"]["passed"])
        data = fixture()
        for row in data["rows"]:
            if row["mode"] == "motion_uve":
                row["lpips"] = 0 if row["route"] == "route-0" else .34
        result = summary.summarize_report(data, bootstrap_samples=1000)
        estimate = result["partitions"]["test"]["paired_motion_uve_minus_comparator"]["static_uve"]["lpips"]
        self.assertLess(estimate["route_equal_mean"], 0)
        self.assertGreater(estimate["route_bootstrap_95pct"][1], 0)
        self.assertFalse(result["gate"]["passed"])

    def test_row_order_invariance_and_frame_zero_checks(self):
        data = fixture()
        first = summary.summarize_report(data, bootstrap_samples=200)
        np.random.default_rng(3).shuffle(data["rows"])
        self.assertEqual(first, summary.summarize_report(data, bootstrap_samples=200))
        data["rows"][0]["evaluated_frame_indices"] = list(range(9))
        with self.assertRaisesRegex(ValueError, "frames 1 through 8"):
            summary.summarize_report(data, bootstrap_samples=200)
        data = fixture(); data["rows"][0]["lpips_per_frame"] = [0.] * 8
        with self.assertRaisesRegex(ValueError, "mean disagrees"):
            summary.summarize_report(data, bootstrap_samples=200)

    def test_cli_outputs_hash_linked_json_and_only_existing_first_sample_media(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder); evaluation = run / "evaluation"; evaluation.mkdir()
            data = fixture()
            # A route label must be rendered as text, never HTML.
            for row in data["rows"]:
                if row["route"] == "route-0": row["route"] = "<script>unsafe</script>"
            data["expected_samples"][0]["route"] = "<script>unsafe</script>"
            source = evaluation / "metrics.json"; source.write_text(json.dumps(data))
            (evaluation / "window-0-motion_uve.mp4").write_bytes(b"preview fixture")
            (evaluation / "window-1-motion_uve.mp4").write_bytes(b"not the fixed preview")
            (evaluation / "window-0-contact.png").write_bytes(b"preview fixture")
            (evaluation / "window-0-frames.npz").write_bytes(b"artifact link fixture")
            with patch.object(sys, "argv", ["summary", "--run", str(run), "--bootstrap-samples", "200"]):
                summary.main()
            result = json.loads((run / "summary.json").read_text())
            self.assertEqual(result["input_sha256"], summary.digest(source))
            self.assertEqual(result["environment"]["device"], "cpu")
            html = (run / "report.html").read_text()
            self.assertIn("window-0-motion_uve.mp4", html)
            self.assertNotIn("window-1-motion_uve.mp4", html)
            self.assertNotIn("window-0-static_base.mp4", html)
            self.assertIn("window-0-contact.png", html)
            self.assertIn("window-0-frames.npz", html)
            self.assertIn("&lt;script&gt;unsafe&lt;/script&gt;", html)
            self.assertNotIn("<script>unsafe</script>", html)


if __name__ == "__main__":
    unittest.main(verbosity=2)
