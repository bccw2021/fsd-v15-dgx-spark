"""CPU-only data binding, selection and conditioning-control runner checks."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "source/MiniWorld")]

import numpy as np
import torch
from torch import nn

import evaluate_miniworld_motion as evaluate
import run_miniworld_motion as runner
from miniworld_conditioned import PoseWithUVE
from miniworld_motion_condition import condition_for_motion


def observed_sample():
    return {"sample_id": "dev-sample", "route": "car|2018-01-01--10-00-00", "split": "val", "partition": "dev",
            "recording_day": "2018-01-01", "cutoff_timestamp_s": 1.3,
            "history_timestamp_s": torch.tensor([1., 1.1, 1.2, 1.3], dtype=torch.float64),
            "history_speed_mps": torch.tensor([20., 20., 20., 20.], dtype=torch.float64),
            "initial_latent": torch.zeros(1, 48, 1, 16, 28),
            "rgb": torch.zeros(9, 256, 448, 3, dtype=torch.uint8),
            "intrinsic": torch.tensor([[350., 0., 224.], [0., 350., 128.], [0., 0., 1.]])}


def loader_fixture(run, *, npz_cutoff=1.3, npz_speed=None):
    (run / "cache").mkdir()
    (run / "data").mkdir()
    sample = observed_sample()
    source = run / "data/sample.npz"
    np.savez(source, history_timestamp_s=sample["history_timestamp_s"].numpy(),
             history_speed_timestamp_s=np.array([.98, 1.08, 1.18, 1.28]),
             history_speed_mps=sample["history_speed_mps"].numpy() if npz_speed is None else npz_speed,
             cutoff_timestamp_s=np.array(npz_cutoff),
             # Targets are deliberately nonsensical: the loader must not use
             # them to construct CAN observations or the prediction deadline.
             timestamp_s=np.full(9, -999.), future_xy_m=np.full((8, 2), np.nan))
    row = {key: sample[key] for key in ("sample_id", "route", "split", "recording_day", "cutoff_timestamp_s")}
    row.update(file="sample.npz", eval_partition="dev", sha256=runner.sha256(source))
    cache_path = run / "cache/sample.pt"
    cache_path.write_text("patched Torch deserialization fixture")
    cached = {key: row[key] for key in ("sample_id", "route", "split")}
    cached.update(file="sample.pt", sha256=runner.sha256(cache_path))
    sample["source_sha256"] = row["sha256"]
    inv = {"data_rows": {row["sample_id"]: row}, "cache_rows": {row["sample_id"]: cached}}
    return inv, sample


class MotionRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_loader_restores_actual_CAN_time_and_excludes_other_partitions(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            inv, sample = loader_fixture(run)
            inv["data_rows"]["test-sample"] = {"sample_id": "test-sample", "eval_partition": "test"}
            with patch.object(runner.torch, "load", return_value=copy.deepcopy(sample)) as load:
                result = runner.load_samples(run, inv, {"dev"})
            self.assertEqual(load.call_count, 1)
            self.assertEqual(len(result), 1)
            torch.testing.assert_close(result[0]["history_speed_timestamp_s"], torch.tensor([.98, 1.08, 1.18, 1.28], dtype=torch.float64))
            self.assertNotIn("history_speed_timestamp_s", sample)

    def test_loader_rejects_original_speed_disagreement(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            inv, sample = loader_fixture(run, npz_speed=np.array([20., 20., 20., 30.]))
            with patch.object(runner.torch, "load", return_value=sample), self.assertRaisesRegex(ValueError, "observation conflicts"):
                runner.load_samples(run, inv, {"dev"})

    def test_loader_binds_raw_npz_cutoff_to_manifest_and_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            inv, sample = loader_fixture(run, npz_cutoff=1.25)
            with patch.object(runner.torch, "load", return_value=sample), self.assertRaisesRegex(ValueError, "[Cc]utoff"):
                runner.load_samples(run, inv, {"dev"})

    def test_loader_rejects_cached_recording_day_conflict(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            inv, sample = loader_fixture(run)
            sample["recording_day"] = "1999-12-31"
            with patch.object(runner.torch, "load", return_value=sample), self.assertRaisesRegex(ValueError, "[Dd]ay|recording"):
                runner.load_samples(run, inv, {"dev"})

    def test_base_mode_really_bypasses_whichever_adapter_is_active(self):
        torch.manual_seed(17)
        pose = nn.Module()
        pose.patchify = nn.Conv2d(720, 8, 1)
        pose.res_mlp = nn.Linear(8, 8)
        pose.to_mod = nn.Linear(8, 48)
        adapted = PoseWithUVE(pose, bottleneck=4)
        value = observed_sample()
        value["history_speed_timestamp_s"] = torch.tensor([.98, 1.08, 1.18, 1.28], dtype=torch.float64)
        for mode in ("static_base", "motion_base"):
            active, scale, features = evaluate.mode_spec(mode, .03)
            self.assertEqual(active, "base")
            rays, _ = condition_for_motion(value, rollout_frames=3, units_per_meter=scale, feature_mode=features, device="cpu")
            self.assertEqual(rays.shape[2], 720)
            with patch.object(adapted.uve_conditioner, "forward", side_effect=AssertionError("Base invoked the adapter")):
                result = adapted(rays, 1, 3)
            self.assertTrue(torch.isfinite(result).all())
        engine = evaluate.MotionEngine.__new__(evaluate.MotionEngine)
        engine.active = "motion"
        engine.activate("base")
        self.assertEqual(engine.active, "motion")

    def test_scale_selection_keeps_static_failure_visible_and_selects_positive(self):
        class Engine:
            scale = 0.
            def warmup(self, value):
                pass
            def generate(self, value, mode):
                return None, None, {"scale": self.scale}
        samples = [{"sample_id": "dev-a", "route": "a", "partition": "dev"},
                   {"sample_id": "dev-b", "route": "b", "partition": "dev"}]
        scores = {0.: .1, .01: .5, .03: .3, .1: .4, .3: .6}
        def row(engine, sample, mode, pred, timing):
            return {**sample, "mode": mode, "lpips": scores[engine.scale]}
        with tempfile.TemporaryDirectory() as folder:
            args = SimpleNamespace(run=Path(folder))
            with patch.object(evaluate, "row_for", side_effect=row), patch.object(evaluate, "provenance", return_value={}), patch.object(evaluate, "progress"):
                evaluate.scale_stage(args, {"manifest_sha256": "manifest", "cache_index_sha256": "cache"}, samples, Engine())
            result = json.loads((args.run / "scale-selection.json").read_text())
            self.assertEqual(result["selected_units_per_meter"], .03)
            self.assertEqual(result["overall_best_scale"], 0.)
            self.assertTrue(result["static_is_better"])
            self.assertFalse(result["positive_beats_static"])
            self.assertEqual([r["scale"] for r in result["candidates"]], list(runner.SCALES))

    def test_dev_selection_rejects_test_and_uses_equal_routes(self):
        rows = [{"sample_id": f"a-{i}", "route": "many", "partition": "dev", "lpips": .1} for i in range(10)]
        rows.append({"sample_id": "b", "route": "few", "partition": "dev", "lpips": .5})
        self.assertAlmostEqual(evaluate.equal_route(rows)[0], .3)
        rows[-1]["partition"] = "test"
        with self.assertRaisesRegex(ValueError, "dev-only"):
            evaluate.equal_route(rows)

    def test_training_reuses_original_deterministic_sample_schedule(self):
        from run_miniworld_expanded import sample_order
        self.assertIs(runner.sample_order, sample_order)
        ids = [f"sample-{i:03d}" for i in range(192)]
        expected = [sample_order(ids, i, 17) for i in range(1000)]
        actual = [runner.sample_order(ids, i, 17) for i in range(1000)]
        self.assertEqual(actual, expected)
        self.assertEqual(set(actual[:192]), set(ids))

    def test_wrong_speed_control_preserves_recipient_inputs_and_labels_synthetic(self):
        own = observed_sample()
        own["history_speed_timestamp_s"] = torch.tensor([.98, 1.08, 1.18, 1.28], dtype=torch.float64)
        own["uve_features"] = torch.ones(4, 384, 16, 28)
        donor = copy.deepcopy(own)
        donor.update(sample_id="donor", route="car|2018-01-02--10-00-00", recording_day="2018-01-02")
        donor["history_speed_mps"].fill_(40.)
        original = own["history_speed_mps"].clone()
        changed, metadata = evaluate.wrong_speed_sample(own, donor)
        self.assertTrue(torch.equal(own["history_speed_mps"], original))
        self.assertTrue(torch.equal(changed["history_speed_mps"], torch.full((4,), 40., dtype=torch.float64)))
        for key in ("history_timestamp_s", "history_speed_timestamp_s", "initial_latent", "uve_features", "rgb"):
            self.assertIs(changed[key], own[key])
        self.assertEqual(metadata["speed_difference_mps"], 20.)
        self.assertIn("synthetic", metadata["speed_policy"])
        self.assertIn("not describe a real", metadata["speed_source"])
        donor["partition"] = "test"
        with self.assertRaisesRegex(ValueError, "same split and partition"):
            evaluate.wrong_speed_sample(own, donor)

    def test_frozen_scale_rechecks_plan_candidate_coverage_and_dev_rule(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            (run / "experiment-plan.json").write_text("fixed plan")
            inv = {"manifest_sha256": "manifest", "cache_index_sha256": "cache",
                   "data_rows": {"dev": {"eval_partition": "dev"}, "test": {"eval_partition": "test"}}}
            candidates = []
            for scale, lpips in zip(runner.SCALES, (.1, .5, .3, .4, .6)):
                candidates.append({"scale": scale, "dev_route_equal_lpips": lpips,
                                   "rows": [{"sample_id": "dev", "route": "r", "partition": "dev", "lpips": lpips}]})
            payload = {"provenance": {"manifest_sha256": "manifest", "cache_index_sha256": "cache",
                                      "experiment_plan_sha256": runner.sha256(run / "experiment-plan.json"),
                                      "source_sha256": {name: runner.sha256(ROOT / name) for name in runner.SOURCES}},
                       "candidates": candidates, "selected_units_per_meter": .03}
            path = run / "scale-selection.json"
            path.write_text(json.dumps(payload))
            self.assertEqual(evaluate.validate_frozen_scale(run, inv)["selected_units_per_meter"], .03)
            for mutate, message in ((lambda p: p.update(selected_units_per_meter=.3), "selection rule"),
                                    (lambda p: p["candidates"].pop(), "coverage"),
                                    (lambda p: p["candidates"][0]["rows"][0].update(partition="test"), "dev-only"),
                                    (lambda p: p["candidates"][0].update(dev_route_equal_lpips=.9), "score mismatch")):
                changed = copy.deepcopy(payload); mutate(changed); path.write_text(json.dumps(changed))
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    evaluate.validate_frozen_scale(run, inv)
            path.write_text(json.dumps(payload))
            (run / "experiment-plan.json").write_text("changed plan")
            with self.assertRaisesRegex(ValueError, "plan/data changed"):
                evaluate.validate_frozen_scale(run, inv)


if __name__ == "__main__":
    unittest.main(verbosity=2)
