"""CPU-only evaluator provenance and selection tests; no models are loaded."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_miniworld_expanded as ev


def fixture_inventory(run):
    (run / "data-complete").mkdir()
    (run / "cache").mkdir()
    (run / "training").mkdir()
    (run / "experiment-plan.json").write_text('{"seed":17}')
    rows, cached = [], []
    for index, partition in enumerate(("train", "dev", "test")):
        row = {"sample_id": partition + "-sample", "route": f"car|2018-01-0{index + 1}--10-00-00",
               "split": "train" if partition == "train" else "val", "eval_partition": partition,
               "recording_day": f"2018-01-0{index + 1}", "sha256": "source-" + partition}
        rows.append(row)
        # Only dev's cached file exists: loading test in selection must fail.
        if partition == "dev":
            (run / "cache/dev.pt").write_text("dev-cache")
        cached.append({key: row[key] for key in ("sample_id", "route", "split")})
        cached[-1].update({"file": partition + ".pt", "sha256": ev.sha256(run / "cache/dev.pt") if partition == "dev" else "unavailable"})
    manifest = {"status": "complete", "samples": rows}
    path = run / "data-complete/manifest.json"
    path.write_text(json.dumps(manifest))
    index = {"manifest_sha256": ev.sha256(path), "samples": cached}
    (run / "cache/index.json").write_text(json.dumps(index))
    return manifest, index


def fake_cache(row):
    return {key: row[key] for key in ("sample_id", "route", "split")} | {
        "source_sha256": row["sha256"], "initial_latent": torch.zeros(1, 48, 1, 16, 28),
        "rgb": torch.zeros(9, 256, 448, 3, dtype=torch.uint8)}


class ExpandedEvaluationTests(unittest.TestCase):
    def test_select_loader_does_not_deserialize_test_or_train(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            manifest, _ = fixture_inventory(run)
            inventory = ev.read_inventory(run)
            expected = fake_cache(manifest["samples"][1])
            with patch.object(ev.torch, "load", return_value=expected) as loader:
                samples = ev.load_partition_samples(run, inventory, {"dev"})
            self.assertEqual(loader.call_count, 1)
            self.assertEqual(loader.call_args.args[0].name, "dev.pt")
            self.assertEqual([sample["partition"] for sample in samples], ["dev"])
            # Test remains inaccessible even though its identity was checked.
            self.assertFalse((run / "cache/test.pt").exists())

    def test_day_overlap_and_cached_day_conflict_fail(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            manifest, index = fixture_inventory(run)
            inventory = ev.read_inventory(run)
            cached = fake_cache(manifest["samples"][1]) | {"recording_day": "1999-12-31"}
            with patch.object(ev.torch, "load", return_value=cached), self.assertRaisesRegex(ValueError, "recording day"):
                ev.load_partition_samples(run, inventory, {"dev"})
            manifest["samples"][2]["recording_day"] = manifest["samples"][1]["recording_day"]
            path = run / "data-complete/manifest.json"
            path.write_text(json.dumps(manifest))
            index["manifest_sha256"] = ev.sha256(path)
            (run / "cache/index.json").write_text(json.dumps(index))
            with self.assertRaisesRegex(ValueError, "crosses partitions"):
                ev.read_inventory(run)

    def test_seed_does_not_depend_on_iteration_or_checkpoint(self):
        first = {sample_id: ev.sample_seed(sample_id, 17) for sample_id in ("a", "b", "c")}
        second = {sample_id: ev.sample_seed(sample_id, 17) for sample_id in ("c", "a", "b")}
        self.assertEqual(first, second)
        self.assertEqual(len(set(first.values())), 3)
        self.assertNotEqual(first["a"], ev.sample_seed("a", 18))

    def test_selection_route_weighting_ties_and_test_rejection(self):
        rows = [{"sample_id": f"sample-{i}", "route": "frequent", "partition": "dev", "mode": "correct", "lpips": .1} for i in range(10)]
        rows.append({"sample_id": "rare", "route": "rare", "partition": "dev", "mode": "correct", "lpips": .5})
        score, per_route = ev.route_equal_lpips(rows)
        self.assertAlmostEqual(score, .3)
        self.assertEqual(len(per_route), 2)
        self.assertEqual(ev.choose_checkpoint([{"step": step, "dev_route_equal_lpips": .3} for step in (1000, 250, 500)])["step"], 250)
        with self.assertRaisesRegex(ValueError, "predeclared"):
            ev.choose_checkpoint([{"step": 250, "dev_route_equal_lpips": .3}])
        bad = copy.deepcopy(rows)
        bad[-1]["partition"] = "test"
        with self.assertRaisesRegex(ValueError, "only correct-mode dev"):
            ev.route_equal_lpips(bad)

    def test_metrics_exclude_observed_frame_zero(self):
        truth = np.zeros((9, 32, 32, 3), dtype=np.uint8)
        prediction = truth.copy()
        prediction[0] = 255
        def metric_stub(metric, a, b, batch_size):
            self.assertEqual(a.shape[0], 8)
            np.testing.assert_array_equal(a, b)
            return [0.] * len(a)
        with patch.object(ev, "lpips_frames", side_effect=metric_stub):
            report = ev.score_prediction(None, prediction, truth)
        self.assertEqual(report["lpips"], 0)
        self.assertEqual(report["ssim"], 1)
        self.assertEqual(report["psnr_db"], 120)
        self.assertEqual(report["evaluated_frame_indices"], list(range(1, 9)))

    def test_selection_verifies_aggregate_plan_checkpoint_and_source(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            fixture_inventory(run)
            inventory = ev.read_inventory(run)
            args = SimpleNamespace(run=run, seed=17, sampling_steps=8)
            candidates = []
            for step in ev.STEPS:
                path = run / f"training/checkpoint-{step}.pt"
                path.write_text(str(step))
                candidates.append({"path": str(path), "sha256": ev.sha256(path), "step": step,
                                   "dev_route_equal_lpips": .2 + step / 10000,
                                   "rows": [{"sample_id": "dev-sample", "route": inventory["data_rows"]["dev-sample"]["route"], "partition": "dev", "mode": "correct", "lpips": .2 + step / 10000}]})
            chosen = {key: candidates[0][key] for key in ("path", "sha256", "step", "dev_route_equal_lpips")}
            selection = {"status": "complete", "test_used_for_checkpoint_selection": False,
                         "seed": 17, "sampling_steps": 8, "dev_sample_ids": ["dev-sample"],
                         "source_sha256": {name: ev.sha256(ROOT / name) for name in ev.SOURCE_FILES},
                         "candidates": candidates, "selected_checkpoint": chosen}
            selection.update({key: inventory[key] for key in ("manifest_sha256", "cache_index_sha256", "experiment_plan_sha256")})
            self.assertEqual(ev.validate_selection(args, inventory, selection)[1], 250)
            for key in ("experiment_plan_sha256", "manifest_sha256", "cache_index_sha256"):
                changed = copy.deepcopy(selection)
                changed[key] = "bad"
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "provenance mismatch"):
                    ev.validate_selection(args, inventory, changed)
            changed = copy.deepcopy(selection)
            changed["candidates"][0]["rows"][0]["partition"] = "test"
            with self.assertRaisesRegex(ValueError, "only correct-mode dev"):
                ev.validate_selection(args, inventory, changed)
            (run / "training/checkpoint-250.pt").write_text("changed")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                ev.validate_selection(args, inventory, selection)

    def test_main_rejects_unplanned_seed_before_loading_any_files(self):
        for extra in (("--seed", "18"), ("--sampling-steps", "4")):
            with patch.object(sys, "argv", ["evaluate", "--run", "/nonexistent", "--stage", "select", *extra]), self.assertRaises(SystemExit):
                ev.main()

    def test_evaluation_pairs_all_modes_and_rejects_nonzero_zero_control(self):
        class Engine:
            mismatch = False
            def load_checkpoint(self, *args):
                return {"step": 250, "sha256": "checkpoint"}
            def warmup(self, sample):
                pass
            def generate(self, sample, mode, donor=None):
                if mode == "wrong":
                    self_test.assertNotEqual(sample["route"], donor["route"])
                    self_test.assertEqual(sample["partition"], donor["partition"])
                latent = torch.ones(1) if self.mismatch and mode == "zero" else torch.zeros(1)
                return sample["rgb"].numpy(), latent, {"generation_seconds": 1., "noise_sha256": sample["sample_id"]}
        self_test = self
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            (run / "evaluation").mkdir()
            (run / "selection.json").write_text("{}")
            args = SimpleNamespace(run=run, seed=17, sampling_steps=8)
            samples = [{"sample_id": f"{part}-{i}", "route": f"route-{part}-{i}", "split": "val", "partition": part,
                        "rgb": torch.zeros(9, 32, 32, 3, dtype=torch.uint8)}
                       for part in ("dev", "test") for i in range(2)]
            def fake_row(engine, sample, mode, prediction, timing):
                return {key: sample[key] for key in ("sample_id", "route", "partition")} | {"mode": mode, "lpips": 0., "ssim": 1., "psnr_db": 120., **timing}
            with patch.object(ev, "metric_row", side_effect=fake_row), patch.object(ev, "feature_diagnostics", return_value={}), \
                 patch.object(ev, "save_preview") as preview, patch.object(ev, "provenance", return_value={}), patch.object(ev, "progress"):
                ev.evaluate(args, {"day_disjoint_partitions": True}, samples, Engine(), {"selection_rule": "dev"}, (None, 250))
                self.assertEqual(preview.call_count, 2)
                report = json.loads((run / "evaluation/metrics.json").read_text())
                self.assertEqual(len(report["rows"]), 20)
                self.assertEqual(len(report["expected_samples"]), 4)
                self.assertTrue(all(check["latents_bitwise_equal"] for check in report["base_zero_checks"]))
                for file in report["frames"]:
                    with np.load(run / "evaluation" / file["file"]) as arrays:
                        self.assertEqual(set(arrays.files), {"truth", *ev.MODES})
                # Failed numerical control prevents writing a final report.
                (run / "evaluation/metrics.json").unlink()
                bad = Engine(); bad.mismatch = True
                with self.assertRaisesRegex(RuntimeError, "Zero validity"):
                    ev.evaluate(args, {"day_disjoint_partitions": True}, samples, bad, {"selection_rule": "dev"}, (None, 250))
                self.assertFalse((run / "evaluation/metrics.json").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
