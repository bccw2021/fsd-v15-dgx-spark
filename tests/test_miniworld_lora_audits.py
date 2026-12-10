"""CPU negative controls for independent experiment audits, without model loading."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from audit_miniworld_lora_common import (Checks, check_log, paired_rows, route_statistics,
    training_ancestry, digest, restore_cpu_rng, parameter_shapes, state_delta)


def checkpoint(root, day, warm=None):
    (root / "data").mkdir(parents=True); (root / "cache").mkdir(); (root / "training").mkdir()
    (root / "data/manifest.json").write_text(json.dumps({"status": "complete", "samples": [{"eval_partition": "train", "recording_day": day}]}))
    (root / "cache/index.json").write_text("{}")
    config = {"base_sha256": "base", "code_sha256": {}, "data_run": str(root), "windows": 1,
              "manifest_sha256": digest(root / "data/manifest.json"), "cache_index_sha256": digest(root / "cache/index.json"), "warm_start": warm}
    path = root / "training/checkpoint-1.pt"; torch.save({"step": 1, "config": config}, path); return path


class AuditContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_rejects_duplicate_steps_wrong_samples_and_restarts_elapsed_time_only_per_interval(self):
        ids = ["only"]
        cfg = {"seed": 17, "loss_kind": "original", "task_policy": "both"}
        rows = [{"step": i, "sample_id": "only", "context_tasks": ["original_joint"], "loss_kind": "original", "loss": .1, "gradient_norm": .5, "elapsed_seconds": float(i)} for i in range(1, 4)]
        check_log(rows, ids, cfg, 0, 3, Checks())
        for key, value in (("step", 1), ("sample_id", "heldout"), ("loss", float("nan")), ("elapsed_seconds", .5), ("context_tasks", [0])):
            bad = copy.deepcopy(rows); bad[1][key] = value
            with self.assertRaises(AssertionError): check_log(bad, ids, cfg, 0, 3, Checks())
        resumed = [{**rows[0], "step": 4, "elapsed_seconds": .2}]
        check_log(resumed, ids, cfg, 3, 4, Checks())

    def test_alternating_task_uses_global_step_across_resume(self):
        cfg = {"seed": 17, "loss_kind": "matched", "task_policy": "alternating"}
        row = {"step": 4, "sample_id": "only", "context_tasks": [1], "loss_kind": "matched", "loss": .1, "gradient_norm": .1, "elapsed_seconds": .1}
        check_log([row], ["only"], cfg, 3, 4, Checks())
        with self.assertRaises(AssertionError): check_log([{**row, "context_tasks": [0]}], ["only"], cfg, 3, 4, Checks())

    def test_recursive_ancestry_rejects_hidden_heldout_date_and_changed_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); parent = checkpoint(root / "parent", "heldout-day")
            child = checkpoint(root / "child", "train-day", {"path": str(parent), "sha256": digest(parent)})
            good = training_ancestry(child, "base", {"another-heldout-day"}, Checks())
            self.assertEqual(good["training_recording_days"], ["heldout-day", "train-day"])
            with self.assertRaisesRegex(AssertionError, "overlap"): training_ancestry(child, "base", {"heldout-day"}, Checks())
            (root / "parent/cache/index.json").write_text("{ }")
            with self.assertRaisesRegex(AssertionError, "cache index"): training_ancestry(child, "base", set(), Checks())

    def test_legacy_ancestor_partition_window_count_is_checked_as_train(self):
        with tempfile.TemporaryDirectory() as folder:
            path = checkpoint(Path(folder) / "legacy", "train-day")
            state = torch.load(path, map_location="cpu", weights_only=True)
            state["config"]["windows"] = {"train": 1, "dev": 16, "test": 28}; torch.save(state, path)
            self.assertEqual(training_ancestry(path, "base", set(), Checks())["training_recording_days"], ["train-day"])
            state["config"]["windows"]["train"] = 2; torch.save(state, path)
            with self.assertRaisesRegex(AssertionError, "window claim"): training_ancestry(path, "base", set(), Checks())

    def test_paired_rows_reject_missing_duplicate_and_unpaired_noise(self):
        modes = ["repeat_current", "incumbent", "frozen_base", "candidate"]
        rows = [{"sample_id": sid, "mode": mode, "noise_sha256": "noise-" + sid} for sid in ("a", "b") for mode in modes]
        self.assertEqual(len(paired_rows(rows, ["a", "b"], modes, Checks())), 8)
        for bad in (rows[:-1], rows+[rows[0]], [*rows[:-1], {**rows[-1], "noise_sha256": "wrong"}]):
            with self.assertRaises(AssertionError): paired_rows(bad, ["a", "b"], modes, Checks())

    def test_route_bootstrap_preserves_clusters_and_is_not_window_weighted(self):
        rows = []
        for route, count, effect in (("small", 1, -2.), ("large", 9, 0.)):
            for index in range(count):
                for mode in ("repeat_current", "incumbent", "frozen_base", "candidate"):
                    value = 10. + (effect if mode == "candidate" else 0.)
                    rows.append({"sample_id": f"{route}{index}", "route": route, "mode": mode, "lpips": value, "ssim": value, "psnr_db": value})
        output = route_statistics(rows, ["candidate"], draws=10000, seed=17)
        result = output["comparisons"]["candidate"]["repeat_current"]["lpips"]
        self.assertEqual(result["candidate_minus_baseline"], -1.)
        self.assertEqual(result["route_bootstrap_95pct"], [-2., 0.])
        self.assertEqual(result["improved_routes"], 1)
        self.assertEqual(output, route_statistics(list(reversed(rows)), ["candidate"], draws=10000, seed=17))
        self.assertEqual(output["bootstrap"]["routes"], 2)

    def test_cpu_rng_restoration_does_not_mutate_process_rng(self):
        p = random.Random(7); n = np.random.RandomState(8); name, keys, pos, hg, cg = n.get_state()
        state = {"torch_rng_state": torch.Generator().manual_seed(9).get_state(), "cuda_rng_state": torch.zeros(16, dtype=torch.uint8),
                 "python_rng_state": p.getstate(), "numpy_rng_state": {"name": name, "keys": keys.tolist(), "position": pos, "has_gauss": hg, "cached_gaussian": cg}}
        before_torch = torch.get_rng_state(); before_python = random.getstate(); before_numpy = np.random.get_state()
        restore_cpu_rng(state, Checks())
        self.assertTrue(torch.equal(before_torch, torch.get_rng_state())); self.assertEqual(before_python, random.getstate())
        self.assertTrue(np.array_equal(before_numpy[1], np.random.get_state()[1]))
        with self.assertRaises(AssertionError): restore_cpu_rng({**state, "cuda_rng_state": torch.zeros(15, dtype=torch.uint8)}, Checks())

    def test_lora_and_uve_expected_parameter_counts_are_independent(self):
        for rank, expected in ((8, 1548288), (16, 3096576)):
            uve, lora = parameter_shapes({"lora_rank": rank})
            self.assertEqual(sum(int(np.prod(shape)) for shape in uve.values()), 474752)
            self.assertEqual(sum(int(np.prod(shape)) for shape in lora.values()), expected)
            self.assertEqual((len(uve), len(lora)), (6, 112))
        self.assertEqual(state_delta({"x": torch.tensor([3., 4.])}, {"x": torch.zeros(2)}), 5.)


if __name__ == "__main__": unittest.main(verbosity=2)
