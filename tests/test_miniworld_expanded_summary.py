"""Pairing, route weighting, uncertainty and gate checks; no model imports."""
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
from scripts import summarize_miniworld_expanded as summary


def fixture(test_routes=4):
    rows, expected = [], []
    for partition, count in (("dev", 2), ("test", test_routes)):
        for index in range(count):
            sample_id, route = f"{partition}-{index}-window", f"{partition}-{index}-route"
            expected.append({"sample_id": sample_id, "route": route, "partition": partition})
            for mode in summary.MODES:
                good = mode == "correct"
                rows.append({"sample_id": sample_id, "route": route, "partition": partition, "mode": mode,
                             "psnr_db": 21.0 if good else 20.0,
                             "ssim": .8 if good else .7, "lpips": .2 if good else .3,
                             "generation_seconds": 1.0 if good else 2.0})
    return {"rows": rows, "expected_samples": expected,
            "evaluation_contract": dict(summary.DECLARATIONS)}


class ExpandedSummaryTests(unittest.TestCase):
    def test_all_pairs_present_and_fixed_positive_gate_is_provisional(self):
        result = summary.summarize_report(fixture(), bootstrap_samples=200)
        self.assertTrue(result["gate"]["passed"])
        self.assertEqual(result["gate"]["status"], "passes_this_run_exploratory_gate")
        self.assertEqual(len(result["gate"]["criteria"]), 6)
        self.assertEqual(result["partitions"]["test"]["routes"], 4)
        self.assertTrue(any("four test routes" in value for value in result["limitations"]))

    def test_missing_duplicate_and_cross_partition_route_are_rejected(self):
        bad = fixture(); bad["rows"].pop()
        with self.assertRaisesRegex(ValueError, "Missing pairs"):
            summary.summarize_report(bad, bootstrap_samples=200)
        bad = fixture(); bad["rows"].append(copy.deepcopy(bad["rows"][0]))
        with self.assertRaisesRegex(ValueError, "Duplicate pair"):
            summary.summarize_report(bad, bootstrap_samples=200)
        bad = fixture(); bad["rows"][-1]["route"] = bad["rows"][0]["route"]
        with self.assertRaisesRegex(ValueError, "Route crosses partitions"):
            summary.summarize_report(bad, bootstrap_samples=200)
        bad = fixture(); bad["rows"][-1]["route"] = "a-different-test-route"
        with self.assertRaisesRegex(ValueError, "Mismatched route/partition"):
            summary.summarize_report(bad, bootstrap_samples=200)

    def test_nonfinite_nonnumeric_and_missing_entire_sample_are_rejected(self):
        for value in (float("nan"), float("inf"), True, "0.5"):
            bad = fixture(); bad["rows"][0]["lpips"] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "Nonfinite or nonnumeric"):
                summary.summarize_report(bad, bootstrap_samples=200)
        bad = fixture(); bad["rows"] = bad["rows"][5:]
        with self.assertRaisesRegex(ValueError, "Expected sample coverage mismatch"):
            summary.summarize_report(bad, bootstrap_samples=200)

    def test_route_mean_is_not_window_mean_and_bootstrap_uses_route_means(self):
        data = fixture()
        # Duplicate route0's window nine times, preserving identities and pairs.
        original = [r for r in data["rows"] if r["sample_id"] == "test-0-window"]
        for index in range(1, 10):
            for row in original:
                duplicate = dict(row, sample_id=f"test-0-window-{index}")
                data["rows"].append(duplicate)
            data["expected_samples"].append({"sample_id": f"test-0-window-{index}",
                                              "route": "test-0-route", "partition": "test"})
        for row in data["rows"]:
            if row["partition"] == "test" and row["mode"] == "correct":
                row["lpips"] = .1 if row["route"] == "test-0-route" else .4
        result = summary.summarize_report(data, bootstrap_samples=500, seed=31)
        paired = result["partitions"]["test"]["paired_correct_minus_comparator"]["base"]["lpips"]
        self.assertAlmostEqual(paired["route_equal_mean"], .025)
        self.assertAlmostEqual(paired["window_equal_mean"], (-.2 * 10 + .1 * 3) / 13)
        expected = summary.route_bootstrap([-.2, .1, .1, .1], samples=500, seed=31)
        np.testing.assert_allclose(paired["route_bootstrap_95pct"], expected["route_bootstrap_95pct"], atol=1e-12)
        self.assertFalse(result["gate"]["passed"])

    def test_row_order_invariance_and_reproducibility(self):
        data = fixture()
        for row in data["rows"]:
            row["lpips"] += int(row["route"].split("-")[1]) * .001
        first = summary.summarize_report(data, bootstrap_samples=200, seed=29)
        np.random.default_rng(93).shuffle(data["rows"])
        second = summary.summarize_report(data, bootstrap_samples=200, seed=29)
        self.assertEqual(first, second)

    def test_favorable_mean_with_uncertainty_crossing_zero_fails(self):
        data = fixture()
        for row in data["rows"]:
            if row["partition"] == "test" and row["mode"] == "correct":
                row["lpips"] = .0 if row["route"] == "test-0-route" else .35
        result = summary.summarize_report(data, bootstrap_samples=1000)
        estimate = result["partitions"]["test"]["paired_correct_minus_comparator"]["base"]["lpips"]
        self.assertLess(estimate["route_equal_mean"], 0)
        self.assertGreater(estimate["route_bootstrap_95pct"][1], 0)
        self.assertFalse(result["gate"]["passed"])

    def test_both_metrics_and_wrong_zero_controls_required(self):
        for mode, metric, value in (("wrong", "lpips", .15), ("zero", "ssim", .85), ("base", "ssim", .8)):
            data = fixture()
            for row in data["rows"]:
                if row["partition"] == "test" and row["mode"] == mode:
                    row[metric] = value
            with self.subTest(mode=mode, metric=metric):
                self.assertFalse(summary.summarize_report(data, bootstrap_samples=200)["gate"]["passed"])

    def test_missing_provenance_test_selection_and_too_few_routes_cannot_pass(self):
        missing = fixture(); missing.pop("evaluation_contract")
        self.assertFalse(summary.summarize_report(missing, bootstrap_samples=200)["gate"]["passed"])
        selected = fixture(); selected["evaluation_contract"]["test_used_for_checkpoint_selection"] = True
        self.assertFalse(summary.summarize_report(selected, bootstrap_samples=200)["gate"]["passed"])
        small = summary.summarize_report(fixture(test_routes=3), bootstrap_samples=200)
        self.assertEqual(small["gate"]["status"], "not_eligible_insufficient_test_routes")

    def test_repeat_current_failure_blocks_speed_even_if_condition_gate_passes(self):
        data = fixture()
        for row in data["rows"]:
            if row["partition"] == "test" and row["mode"] == "repeat_current":
                row["lpips"], row["ssim"] = .1, .9
        result = summary.summarize_report(data, bootstrap_samples=200)
        self.assertTrue(result["gate"]["passed"])
        self.assertFalse(result["practical_quality_gate"]["passed"])
        self.assertFalse(result["speed_optimization_eligible"])

    def test_cli_preserves_finite_json_and_input_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / "rows.json", Path(folder) / "summary.json"
            source.write_text(json.dumps(fixture()))
            with patch.object(sys, "argv", ["summary", "--input", str(source), "--output", str(target), "--bootstrap-samples", "200"]):
                summary.main()
            result = json.loads(target.read_text())
            self.assertEqual(result["input_sha256"], summary.digest(source))
            self.assertEqual(result["environment"]["device"], "cpu")
            self.assertTrue(result["gate"]["passed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
