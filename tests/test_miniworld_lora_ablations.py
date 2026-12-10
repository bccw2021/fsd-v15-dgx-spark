"""CPU-only tests for dev access, causal ablations and paired summaries."""
from __future__ import annotations

import contextlib
import copy
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "source/MiniWorld")]

import torch
import evaluate_miniworld_lora_ablations as ab


def sample(sid="a", day=1, speed=20.):
    date = f"2018-01-{day:02d}"
    return {"sample_id": sid, "route": f"car|{date}--10-00-00", "recording_day": date,
        "partition": "dev", "eval_partition": "dev", "split": "val",
        "initial_latent": torch.zeros(1, 48, 1, 2, 3),
        "intrinsic": torch.tensor([[40., 0., 24.], [0., 40., 16.], [0., 0., 1.]]),
        "uve_features": torch.randn(4, 384, 2, 3, generator=torch.Generator().manual_seed(day)),
        "history_timestamp_s": torch.tensor([1., 1.1, 1.2, 1.3], dtype=torch.float64),
        "history_speed_timestamp_s": torch.tensor([.98, 1.08, 1.18, 1.28], dtype=torch.float64),
        "history_speed_mps": torch.full((4,), speed), "cutoff_timestamp_s": 1.3}


class FutureReadTrap(dict):
    def __getitem__(self, key):
        if key in {"rgb", "target_latents", "timestamp_s", "future_xy_m", "future_dt_s", "poses", "optimized_poses", "can_cv_xy_m"}:
            raise AssertionError("Forbidden inference read: " + key)
        return super().__getitem__(key)


def all_conditions(own=None, donor=None, scale=.01, wrong_speed=False):
    own = sample() if own is None else own
    donor = sample("b", day=2, speed=40.) if donor is None else donor
    modes = (*ab.MODES, "wrong_speed") if wrong_speed else ab.MODES
    return {mode: ab.build_condition(own, mode, scale, donor if mode in ("wrong_uve", "wrong_speed") else None, device="cpu")[0]
        for mode in modes}


def inventory_fixture():
    rows = {}
    for day in range(1, 5):
        for index in range(8):
            own = sample(f"d{day}-{index}", day)
            rows[own["sample_id"]] = {key: own[key] for key in ("sample_id", "route", "recording_day", "split", "eval_partition")}
    # Sealed-test metadata may exist, but the permitted inventory remains dev.
    rows["sealed"] = {"sample_id": "sealed", "route": "sealed", "recording_day": "2018-02-01", "split": "val", "eval_partition": "test"}
    return {"partitions": ["dev"], "data_rows": rows}, {"schema": "miniworld-optimize-single-camera-v1", "status": "complete"}


def metric_rows(samples):
    rows = []
    for own in samples:
        for mode in ab.MODES:
            correct = .1 if own["recording_day"] == "2018-01-01" else .4
            lpips = correct if mode == "correct" else (.2 if mode == "zero_uve" else .3)
            rows.append({**{key: own[key] for key in ("sample_id", "route", "recording_day", "split", "partition")},
                "mode": mode, "lpips": lpips, "ssim": 1 - lpips, "psnr_db": 30 - 10 * lpips,
                "generation_seconds": 2., "evaluated_frame_indices": list(range(1, 9)),
                "noise_sha256": own["sample_id"] + "noise", "noise_seed": 17, "observed_seed_sha256": own["sample_id"] + "seed",
                "pose_sha256": own["sample_id"] + "pose", "uve_sha256": mode, "validity_sha256": mode})
    return rows


class LoRAAblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_zero_preserves_pose_and_wrong_uses_only_donor_last_features(self):
        own, donor = sample(), sample("b", day=2, speed=60.)
        conditions = all_conditions(own, donor)
        checks = ab.check_conditions(conditions)
        self.assertTrue(checks["pose_preserved_for_zero_and_wrong_uve"])
        self.assertTrue(checks["wrong_uve_changes_feature_values"])
        self.assertEqual(tuple(conditions["zero_uve"].shape), (1, 3, 1105, 2, 3))
        expected = donor["uve_features"][-1][None, None].expand(1, 3, -1, -1, -1)
        self.assertTrue(torch.equal(conditions["wrong_uve"][:, :, 720:1104], expected))
        _, meta = ab.build_condition(own, "wrong_uve", .01, donor, device="cpu")
        self.assertEqual(meta["speed_mps"], 20.)

    def test_future_fields_cannot_affect_any_condition_or_noise(self):
        own, donor = sample(), sample("b", day=2, speed=40.)
        expected = all_conditions(own, donor, wrong_speed=True)
        expected_noise, expected_seed = ab.noise_for(own, "cpu")
        for value in (own, donor):
            value.update({key: object() for key in ("rgb", "target_latents", "timestamp_s", "future_xy_m", "poses", "optimized_poses", "can_cv_xy_m")})
        actual = all_conditions(FutureReadTrap(own), FutureReadTrap(donor), wrong_speed=True)
        self.assertEqual(set(ab.observed_input(FutureReadTrap(own))), set(ab.OBSERVED_FIELDS))
        for mode in actual:
            self.assertTrue(torch.equal(actual[mode], expected[mode]))
        noise, seed = ab.noise_for(FutureReadTrap(own), "cpu")
        self.assertEqual(seed, expected_seed)
        self.assertTrue(torch.equal(noise, expected_noise))

    def test_wrong_speed_uses_existing_synthetic_semantics_and_keeps_uve(self):
        own, donor = sample(), sample("b", day=2, speed=40.)
        conditions = all_conditions(own, donor, wrong_speed=True)
        checks = ab.check_conditions(conditions)
        self.assertTrue(checks["wrong_speed_changes_pose"])
        _, meta = ab.build_condition(own, "wrong_speed", .01, donor, device="cpu")
        self.assertEqual(meta["speed_mps"], 40.)
        self.assertIn("synthetic", meta["speed_source"])
        self.assertEqual(meta["recipient_observed_speed_mps"], 20.)
        self.assertEqual(meta["donor_sample_id"], "b")
        static = all_conditions(own, donor, scale=0., wrong_speed=True)
        self.assertFalse(ab.check_conditions(static)["wrong_speed_changes_pose"])

    def test_donor_controls_reject_wrong_partition_same_route_or_shape(self):
        for mutation in ("partition", "route", "shape", "split"):
            own, donor = sample(), sample("b", day=2)
            if mutation == "partition":
                donor["partition"] = donor["eval_partition"] = "test"
            elif mutation == "route":
                donor["route"] = own["route"]
            elif mutation == "shape":
                donor["uve_features"] = donor["uve_features"][:, :, :, :2]
            else:
                donor["split"] = "train"
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                ab.build_condition(own, "wrong_uve", .01, donor, device="cpu")
        with self.assertRaises(ValueError):
            ab.build_condition(sample(), "correct", .01, sample("b", day=2), device="cpu")

    def test_past_can_and_feature_cutoffs_remain_enforced(self):
        own, donor = sample(), sample("b", day=2)
        donor["history_timestamp_s"][-1] += .01
        with self.assertRaises(ValueError):
            ab.build_condition(own, "wrong_uve", .01, donor, device="cpu")
        own["history_speed_timestamp_s"][-1] = 1.31
        with self.assertRaises(ValueError):
            ab.build_condition(own, "zero_uve", .01, device="cpu")

    def test_runtime_controls_detect_accidental_pose_or_validity_changes(self):
        for mode, channel in (("zero_uve", 0), ("wrong_uve", 20), ("zero_uve", 1104), ("wrong_uve", 1104), ("wrong_speed", 720)):
            conditions = all_conditions(wrong_speed=True)
            conditions[mode][0, 0, channel, 0, 0] += 1.
            with self.subTest(mode=mode, channel=channel), self.assertRaises(ValueError):
                ab.check_conditions(conditions)

    def test_noise_depends_on_window_not_its_condition(self):
        own = sample()
        first, seed = ab.noise_for(own, "cpu")
        own["history_speed_mps"] += 10
        own["uve_features"] *= 4
        second, same_seed = ab.noise_for(own, "cpu")
        self.assertEqual(seed, same_seed)
        self.assertTrue(torch.equal(first, second))
        other, other_seed = ab.noise_for(sample("another"), "cpu")
        self.assertNotEqual(seed, other_seed)
        self.assertFalse(torch.equal(first, other))

    def test_donors_are_metadata_fixed_and_order_independent(self):
        samples = [sample("a"), sample("b", 2), sample("c", 3), sample("d", 4)]
        mapping = ab.deterministic_donors(samples, seed=17)
        self.assertEqual(mapping, ab.deterministic_donors(list(reversed(samples)), seed=17))
        lookup = {s["sample_id"]: s for s in samples}
        for sid, donor in mapping.items():
            self.assertNotEqual(lookup[sid]["route"], lookup[donor]["route"])

    def test_newdev_access_rejects_old_cohort_test_access_and_subsets(self):
        inv, manifest = inventory_fixture()
        ids = ab.newdev_ids(inv, manifest)
        self.assertEqual(len(ids), 32)
        self.assertNotIn("sealed", ids)
        for mutation in ("old_schema", "old_count", "test_access", "subset", "date"):
            changed, m = copy.deepcopy(inv), copy.deepcopy(manifest)
            if mutation == "old_schema":
                m["schema"] = "miniworld-motion-v1"
            elif mutation == "old_count":
                changed["data_rows"] = {sid: row for sid, row in changed["data_rows"].items() if sid.startswith(("d1", "d2"))}
            elif mutation == "test_access":
                changed["partitions"] = ["dev", "test"]
            elif mutation == "subset":
                del changed["data_rows"][ids[0]]
            else:
                for row in changed["data_rows"].values():
                    row["recording_day"] = "same_day"
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                ab.newdev_ids(changed, m)

    def test_bad_partition_rejected_before_loading_samples_or_model(self):
        inv, _ = inventory_fixture()
        inv["partitions"] = ["test"]
        with tempfile.TemporaryDirectory() as directory:
            manifest_path = Path(directory) / "manifest.json"
            manifest_path.write_text('{"schema":"miniworld-optimize-single-camera-v1","status":"complete"}')
            inv["manifest_path"] = str(manifest_path)
            argv = ["ablation", "--run", "unused", "--data-run", "unused", "--step", "500", "--scale", ".01", "--out", str(Path(directory) / "output")]
            with patch.object(sys, "argv", argv), patch.object(ab, "setup"), patch.object(ab, "inventory", return_value=inv), patch.object(ab, "load_sample") as load, patch.object(ab, "MotionEngine") as engine:
                with self.assertRaises(ValueError):
                    ab.main()
                load.assert_not_called()
                engine.assert_not_called()

    def test_cli_has_no_test_partition_or_sampling_override(self):
        args = ["--run", "run", "--data-run", "data", "--step", "500", "--scale", "0", "--out", "out"]
        self.assertEqual(ab.parser().parse_args(args).scale, 0.)
        for extra in (("--partition", "test"), ("--sampling-steps", "32"), ("--cfg", "2")):
            with self.subTest(extra=extra), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                ab.parser().parse_args([*args, *extra])

    def test_summary_pairs_windows_then_weights_routes_equally(self):
        samples = [sample("a"), sample("b", 2), sample("c", 2), sample("d", 2)]
        result = ab.summarize(metric_rows(samples), samples, ab.MODES)
        self.assertAlmostEqual(result["summary"]["correct"]["lpips"], .25)
        paired = result["paired_differences"]["correct_minus_zero_uve"]["lpips"]
        self.assertAlmostEqual(paired["route_equal_mean"], .05)
        self.assertEqual(paired["routes"], 2)
        self.assertEqual(paired["resampling_unit"], "complete route mean")
        self.assertFalse(paired["correct_improves_entire_95pct_interval"])
        self.assertFalse(result["overall_passed"])
        self.assertFalse(result["test_evaluated"])

    def test_summary_rejects_missing_pair_noise_mismatch_and_changed_identity(self):
        samples = [sample("a"), sample("b", 2)]
        original = metric_rows(samples)
        for mutation in ("missing", "duplicate", "noise", "route", "test", "frames", "pose", "nonfinite"):
            rows = copy.deepcopy(original)
            if mutation == "missing":
                rows.pop()
            elif mutation == "duplicate":
                rows.append(rows[0])
            elif mutation == "noise":
                rows[0]["noise_sha256"] = "changed"
            elif mutation == "route":
                rows[0]["route"] = "other"
            elif mutation == "test":
                rows[0]["partition"] = "test"
            elif mutation == "frames":
                rows[0]["evaluated_frame_indices"] = list(range(9))
            elif mutation == "pose":
                rows[0]["pose_sha256"] = "different"
            else:
                rows[0]["lpips"] = float("nan")
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                ab.summarize(rows, samples, ab.MODES)


if __name__ == "__main__":
    unittest.main(verbosity=2)
