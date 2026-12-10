"""CPU checks for expanded-run isolation, provenance and resumable ordering.

The training-stage checks stop immediately before model loading. Held-out
cache paths deliberately do not exist, so opening one makes the test fail.
"""
from __future__ import annotations

import copy
from datetime import date, timedelta
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_miniworld_expanded as runner
from miniworld_conditioned import inject_uve_conditioner, pack_spatial_condition


class BeforeModelLoad(Exception):
    """Sentinel: all CPU training validation passed; no GPU work may follow."""


def make_fixture(run: Path) -> dict:
    data, cache = run / "data-complete", run / "cache"
    data.mkdir()
    cache.mkdir()
    rows, cached, day = [], [], 0
    for partition, routes, windows in (("train", 24, 8), ("dev", 4, 4), ("test", 4, 4)):
        for route_number in range(routes):
            recorded = str(date(2020, 1, 1) + timedelta(days=day))
            day += 1
            route = f"device|{recorded}--12-00-00"
            for window in range(windows):
                sample_id = f"{partition}-{route_number:02d}-{window:02d}"
                row = {"sample_id": sample_id, "split": "train" if partition == "train" else "val",
                       "eval_partition": partition, "route": route, "recording_day": recorded,
                       "file": sample_id + ".npz", "sha256": "a" * 64}
                rows.append(row)
                sample = {key: row[key] for key in ("sample_id", "split", "eval_partition", "route", "recording_day")}
                sample.update(partition=partition, source_sha256=row["sha256"])
                target = cache / (sample_id + ".pt")
                # Deliberately no dev/test tensor files, even though their
                # metadata remains part of the complete cache inventory.
                if partition == "train":
                    torch.save(sample, target)
                cached.append({"sample_id": sample_id, "split": row["split"], "route": route,
                               "partition": partition, "recording_day": recorded,
                               "file": target.name,
                               "sha256": runner.sha256(target) if partition == "train" else "b" * 64})
    manifest = {"status": "complete", "samples": rows}
    manifest_path = data / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    index = {"manifest_sha256": runner.sha256(manifest_path), "samples": cached}
    (cache / "index.json").write_text(json.dumps(index))
    return {"manifest": manifest, "index": index}


class ExpandedRunnerTests(unittest.TestCase):
    def test_epoch_permutations_resume_mid_epoch_and_ignore_global_rng(self):
        ids = [f"sample-{n:03d}" for n in range(192)]
        continuous = [runner.sample_order(ids, step, 17) for step in range(1000)]
        resumed = [runner.sample_order(list(reversed(ids)), step, 17) for step in range(500, 1000)]
        self.assertEqual(continuous[500:], resumed)
        for epoch in range(5):
            self.assertEqual(sorted(continuous[192 * epoch:192 * (epoch + 1)]), ids)
        self.assertNotEqual(continuous[:192], continuous[192:384])
        np.random.seed(4)
        random.seed(5)
        np.random.random(100)
        random.random()
        self.assertEqual(continuous[500], runner.sample_order(ids, 500, 17))
        with self.assertRaises(ValueError):
            runner.sample_order([], 0, 17)
        with self.assertRaises(ValueError):
            runner.sample_order(ids, -1, 17)

    def test_manifest_requires_budget_unique_samples_and_day_isolation(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            original = make_fixture(run)["manifest"]
            _, _, counts, routes = runner.manifest_for(run)
            self.assertEqual(counts, {"train": 192, "dev": 16, "test": 16})
            self.assertEqual(routes, {"train": 24, "dev": 4, "test": 4})
            mutations = []
            bad = copy.deepcopy(original); bad["status"] = "failed"
            mutations.append((bad, "must be complete"))
            bad = copy.deepcopy(original); bad["samples"].append(copy.deepcopy(bad["samples"][0]))
            mutations.append((bad, "Duplicate sample IDs"))
            bad = copy.deepcopy(original); bad["samples"].pop()
            mutations.append((bad, "Budget mismatch"))
            bad = copy.deepcopy(original); bad["samples"][-1]["recording_day"] = bad["samples"][0]["recording_day"]
            mutations.append((bad, "crosses partitions"))
            bad = copy.deepcopy(original); bad["samples"][-1]["split"] = "train"
            mutations.append((bad, "Invalid partition/split"))
            for bad, message in mutations:
                with self.subTest(message=message):
                    (run / "data-complete/manifest.json").write_text(json.dumps(bad))
                    with self.assertRaisesRegex(ValueError, message):
                        runner.manifest_for(run)

    def test_training_never_deserializes_heldout_tensors(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            make_fixture(run)
            args = SimpleNamespace(run=run, seed=17, resume=None)
            original_load = torch.load
            with patch.object(runner, "load_model", side_effect=BeforeModelLoad), \
                 patch.object(runner.torch, "load", wraps=original_load) as loads:
                with self.assertRaises(BeforeModelLoad):
                    runner.train(args)
            paths = [Path(call.args[0]).name for call in loads.call_args_list]
            self.assertEqual(len(paths), 192)
            self.assertTrue(all(path.startswith("train-") for path in paths))
            self.assertTrue(all(call.kwargs.get("weights_only") is True for call in loads.call_args_list))

    def test_training_rejects_bad_inventory_and_changed_cache_before_model_load(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            original = make_fixture(run)["index"]
            index_path = run / "cache/index.json"
            args = SimpleNamespace(run=run, seed=17, resume=None)
            mutations = []
            bad = copy.deepcopy(original); bad["manifest_sha256"] = "0" * 64
            mutations.append((bad, "Cache/data provenance mismatch"))
            bad = copy.deepcopy(original); bad["samples"][-1] = copy.deepcopy(bad["samples"][0])
            mutations.append((bad, "Cache sample coverage mismatch"))
            bad = copy.deepcopy(original); bad["samples"][-1]["partition"] = "train"
            mutations.append((bad, "Cache index partition/identity mismatch"))
            bad = copy.deepcopy(original); bad["samples"][0]["sha256"] = "0" * 64
            mutations.append((bad, "Training cache hash mismatch"))
            for bad, message in mutations:
                with self.subTest(message=message):
                    index_path.write_text(json.dumps(bad))
                    with patch.object(runner, "load_model") as loader:
                        with self.assertRaisesRegex(ValueError, message):
                            runner.train(args)
                        loader.assert_not_called()
            # A cache whose bytes and index hash agree must still retain the
            # exact source-window identity from the source manifest.
            changed = copy.deepcopy(original)
            cache_path = run / "cache" / changed["samples"][0]["file"]
            sample = torch.load(cache_path, weights_only=True)
            sample["source_sha256"] = "c" * 64
            torch.save(sample, cache_path)
            changed["samples"][0]["sha256"] = runner.sha256(cache_path)
            index_path.write_text(json.dumps(changed))
            with patch.object(runner, "load_model") as loader:
                with self.assertRaisesRegex(ValueError, "Cache identity/source mismatch"):
                    runner.train(args)
                loader.assert_not_called()

    def test_adapter_update_leaves_original_parameters_frozen_and_unchanged(self):
        torch.manual_seed(17)
        pose = nn.Module()
        pose.patchify = nn.Conv2d(6, 8, 1)
        pose.res_mlp = nn.Linear(8, 8)
        pose.to_mod = nn.Linear(8, 48)
        net = nn.Module()
        net.pose_encoder = pose
        before = {key: value.detach().clone() for key, value in net.named_parameters()}
        adapter = inject_uve_conditioner(net, feature_channels=384, bottleneck=64)
        trainable = {id(value) for value in net.parameters() if value.requires_grad}
        self.assertEqual(trainable, {id(value) for value in adapter.parameters()})
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=1e-4, weight_decay=.01)
        rays = torch.randn(1, 3, 6, 2, 2)
        features = torch.randn(1, 3, 384, 2, 2)
        condition = pack_spatial_condition(rays, features, torch.ones(1, 3, 1, 2, 2))
        loss = (net.pose_encoder(condition, 1, 3) - 1).square().mean()
        loss.backward()
        self.assertGreater(float(adapter.output_proj.weight.grad.abs().max()), 0)
        self.assertTrue(all(value.grad is None for name, value in net.named_parameters() if name in before))
        optimizer.step()
        for name, value in net.named_parameters():
            if name in before:
                torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        self.assertGreater(float(adapter.output_proj.weight.detach().abs().max()), 0)


if __name__ == "__main__":
    unittest.main()
