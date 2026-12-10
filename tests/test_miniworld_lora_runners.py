"""CPU-only training/evaluation orchestration contracts; no GPU model is loaded."""
from __future__ import annotations
from contextlib import redirect_stderr
import copy
import io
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
import train_miniworld_lora as train
import evaluate_miniworld_lora as evaluate


def minimal_checkpoint(run, days, *, warm=None, declared_days=None):
    (run / "data").mkdir(parents=True); (run / "cache").mkdir(); (run / "training").mkdir()
    train.atomic_json(run / "data/manifest.json", {"status": "complete", "samples": [
        {"eval_partition": "train", "recording_day": day} for day in days]})
    train.atomic_json(run / "cache/index.json", {"samples": []})
    config = {"data_run": str(run), "data_kind": "optimize", "base_sha256": "base",
              "manifest_sha256": train.sha256(run / "data/manifest.json"),
              "cache_index_sha256": train.sha256(run / "cache/index.json"), "code_sha256": {},
              "lora_rank": 8, "lora_alpha": 8., "warm_start": warm}
    if declared_days is not None: config["training_recording_days"] = declared_days
    train.atomic_json(run / "experiment-plan.json", {"config": config})
    contract = evaluate.lora_contract(config)
    state = {"step": 500, "config": config, "plan_sha256": train.sha256(run / "experiment-plan.json"),
             "adapter": {}, "lora": {"_extra_state": contract}, "lora_configuration": contract}
    path = run / "training/checkpoint-500.pt"; torch.save(state, path)
    return path, state


class LoRARunnerContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_predeclared_pause_and_resume_boundaries(self):
        checkpoints = [500, 1000, 2000, 4000]
        self.assertEqual(train.validate_schedule(4000, checkpoints, 1000), 1000)
        self.assertEqual(train.validate_schedule(4000, checkpoints, 4000, 1000), 4000)
        for args in ((4000, [1000, 500, 4000], None, 0), (4000, checkpoints, 750, 0),
                     (4000, checkpoints, 1000, 1000), (4000, checkpoints, 2000, 777)):
            with self.assertRaises(ValueError): train.validate_schedule(*args)

    def test_matched_both_accumulates_half_weight_gradients_one_graph_at_a_time(self):
        p = nn.Parameter(torch.tensor(2.)); events = []
        def matched(net, sample, condition, seed, context_task, timestep_shift):
            events.append((context_task, None if p.grad is None else float(p.grad)))
            return p.square() * (1 if context_task == 0 else 3)
        with patch.object(train, "matched_flow_loss", side_effect=matched):
            loss, tasks = train.backward_objective(None, None, None, 5, loss_kind="matched", task_policy="both", timestep_shift=2.667)
        self.assertEqual(events, [(0, None), (1, 2.)])
        self.assertEqual(tasks, [0, 1]); self.assertEqual(float(loss), 8.)
        self.assertEqual(float(p.grad), 8.); self.assertFalse(loss.requires_grad)

    def test_alternating_and_original_loss_paths_preserve_their_gradients(self):
        p = nn.Parameter(torch.tensor(2.))
        with patch.object(train, "matched_flow_loss", return_value=3*p.square()) as matched:
            loss, tasks = train.backward_objective(None, None, None, 5, loss_kind="matched", task_policy="alternating", timestep_shift=2.667)
            self.assertEqual(matched.call_args.kwargs["context_task"], 1)
        self.assertEqual(tasks, [1]); self.assertEqual(float(loss), 12.); self.assertEqual(float(p.grad), 12.)
        p.grad = None
        with patch.object(train, "flow_loss", return_value=p.square()+3) as original, patch.object(train, "matched_flow_loss") as matched:
            loss, tasks = train.backward_objective(None, None, None, 5, loss_kind="original", task_policy="both", timestep_shift=2.667)
            self.assertEqual(original.call_count, 1); matched.assert_not_called()
        self.assertEqual(tasks, ["original_joint"]); self.assertEqual(float(loss), 7.); self.assertEqual(float(p.grad), 4.)

    def test_optimizer_groups_and_resume_contract_include_separate_learning_rates(self):
        uve, lora = nn.Linear(2, 2), nn.Linear(2, 1)
        optimizer = train.optimizer_for(uve, lora)
        self.assertEqual([(g["name"], g["lr"], g["weight_decay"]) for g in optimizer.param_groups],
                         [("uve", 1e-4, .01), ("attention_lora", 5e-5, .01)])
        config = {"loss_kind": "matched", "task_policy": "both"}; lc = {"rank": 8}
        state = {"config": config, "plan_sha256": "plan", "lora_configuration": lc, "lora": {"_extra_state": lc}}
        train.verify_resume(state, config, "plan", lc)
        with self.assertRaisesRegex(ValueError, "Resume data"):
            train.verify_resume(state, {**config, "loss_kind": "original"}, "plan", lc)
        with self.assertRaisesRegex(ValueError, "LoRA configuration"):
            train.verify_resume(state, config, "plan", {"rank": 16})

    def test_baselines_all_finish_before_lora_injection_and_candidates_never_call_baselines(self):
        events = []; installed = []
        samples = [{"sample_id": "a", "partition": "dev"}, {"sample_id": "b", "partition": "dev"}]
        checkpoints = [{"step": 500}, {"step": 1000}]
        def baseline(sample, mode):
            self.assertFalse(installed); events.append(("baseline", sample["sample_id"], mode)); return None, None, {}
        def install(checkpoint): installed.append(True); events.append(("install", checkpoint["step"]))
        def load(checkpoint): self.assertTrue(installed); events.append(("load", checkpoint["step"]))
        def candidate(sample, scale): self.assertTrue(installed); events.append(("candidate", sample["sample_id"], scale)); return None, None, {}
        records = []
        evaluate.run_evaluation_schedule(samples, checkpoints, [.01, 0.], baseline_predict=baseline,
            install_lora=install, load_candidate=load, candidate_predict=candidate,
            record=lambda sample, mode, pred, latents, timing: records.append((sample["sample_id"], mode)))
        self.assertEqual([e[0] for e in events[:6]], ["baseline"]*6)
        self.assertEqual(events[6], ("install", 500))
        self.assertEqual(sum(e[0] == "install" for e in events), 1)
        self.assertEqual(len(records), 2 * (3 + 2*2))
        with self.assertRaisesRegex(ValueError, "development"):
            evaluate.run_evaluation_schedule([{"partition": "test"}], checkpoints, [.01], baseline_predict=baseline,
                install_lora=install, load_candidate=load, candidate_predict=candidate, record=lambda *args: None)

    def test_parser_has_no_test_or_legacy_data_entrypoint(self):
        p = evaluate.parser()
        args = p.parse_args(["--run", "/tmp/run", "--data-run", "/tmp/data"])
        self.assertEqual(args.data_kind, "optimize")
        with redirect_stderr(io.StringIO()):
            for extra in (["--partitions", "test"], ["--data-kind", "old_motion"]):
                with self.assertRaises(SystemExit): p.parse_args(["--run", "/tmp/run", "--data-run", "/tmp/data", *extra])
        args = train.parser().parse_args(["--run", "/tmp/run", "--data-run", "/tmp/data"])
        self.assertEqual((args.loss_kind, args.task_policy, args.rank, args.alpha), ("matched", "both", 8, 8.))

    def test_warm_start_training_date_ancestry_is_recomputed_and_disjointness_enforced(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); parent, _ = minimal_checkpoint(root / "parent", ["2018-01-01"])
            child, _ = minimal_checkpoint(root / "child", ["2018-02-01"],
                warm={"path": str(parent), "sha256": train.sha256(parent)}, declared_days=["2018-01-01", "2018-02-01"])
            info = train.checkpoint_training_info(child, "base")
            self.assertEqual(info["training_recording_days"], ["2018-01-01", "2018-02-01"])
            self.assertEqual(len(info["ancestors"]), 1)
            with self.assertRaisesRegex(ValueError, "overlap"):
                train.assert_days_disjoint(info["training_recording_days"], {"2018-01-01"})
            with self.assertRaisesRegex(ValueError, "base"):
                train.checkpoint_training_info(child, "another-base")
            with (root / "parent/cache/index.json").open("a") as handle: handle.write(" ")
            with self.assertRaisesRegex(ValueError, "cache index"):
                train.checkpoint_training_info(child, "base")

    def test_training_config_rejects_warm_start_ancestry_on_sealed_test_dates(self):
        args=SimpleNamespace(warm_start=Path("/tmp/warm.pt"),data_run=Path("/tmp/data"),
            updates=4000,checkpoints=[500,1000,2000,4000],rank=8,alpha=8.,scale=.01,
            loss_kind="original",task_policy="both")
        inv={"manifest_sha256":"manifest","cache_index_sha256":"cache","data_rows":{
            "train":{"eval_partition":"train","recording_day":"train-day"},
            "dev":{"eval_partition":"dev","recording_day":"dev-day"},
            "sealed":{"eval_partition":"test","recording_day":"sealed-test-day"}}}
        with patch.object(train,"sha256",return_value="hash"):
            for forbidden in ("dev-day","sealed-test-day"):
                with patch.object(train,"checkpoint_training_info",return_value={"training_recording_days":[forbidden]}):
                    with self.assertRaisesRegex(ValueError,"overlap"):
                        train.build_config(args,inv)
            with patch.object(train,"checkpoint_training_info",return_value={"training_recording_days":["train-day"]}):
                config,ids=train.build_config(args,inv)
            self.assertEqual(ids,["train"])
            self.assertEqual(config["excluded_development_and_test_recording_days"],["dev-day","sealed-test-day"])

    def test_candidate_config_data_plan_and_lora_contract_are_verified(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder) / "run"; path, state = minimal_checkpoint(run, ["2018-01-01"], declared_days=["2018-01-01"])
            inv = {key: state["config"][key] for key in ("manifest_sha256", "cache_index_sha256")}
            value = evaluate.validate_candidate(path, 500, run, inv, {"2018-02-01"}, "base")
            self.assertEqual(value["step"], 500)
            with self.assertRaisesRegex(ValueError, "data identity"):
                evaluate.validate_candidate(path, 500, run, {**inv, "cache_index_sha256": "wrong"}, {"2018-02-01"}, "base")
            with self.assertRaisesRegex(ValueError, "overlap"):
                evaluate.validate_candidate(path, 500, run, inv, {"2018-01-01"}, "base")
            changed = copy.deepcopy(state); changed["lora"]["_extra_state"]["rank"] = 16; torch.save(changed, path)
            with self.assertRaisesRegex(ValueError, "LoRA"):
                evaluate.validate_candidate(path, 500, run, inv, {"2018-02-01"}, "base")

    def test_complete_rng_state_roundtrip_without_GPU_execution(self):
        with patch.object(torch.cuda, "get_rng_state", return_value=torch.tensor([1, 2], dtype=torch.uint8)), patch.object(torch.cuda, "set_rng_state") as set_cuda:
            state = train.capture_rng()
            expected = (float(torch.rand(())), float(np.random.rand()), random.random())
            train.restore_rng(state)
            actual = (float(torch.rand(())), float(np.random.rand()), random.random())
            self.assertEqual(actual, expected); set_cuda.assert_called_once()

    def test_summary_is_equal_route_weighted_and_raw_npz_is_atomic(self):
        rows = [{"mode": "a", "route": route, "lpips": score, "ssim": score, "psnr_db": score}
                for route, score in (("route1", 1.), ("route1", 1.), ("route2", 3.))]
        self.assertEqual(evaluate.summarize(rows)["a"]["lpips"], 2.)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "raw/sample.npz"
            evaluate.atomic_npz(path, prediction=np.ones((2, 3), dtype=np.uint8))
            with np.load(path) as data: self.assertTrue(np.array_equal(data["prediction"], np.ones((2, 3), dtype=np.uint8)))
            self.assertFalse(path.with_name(path.name + ".tmp").exists())

    def test_evaluation_requires_complete_coverage_and_identical_noise(self):
        modes=["repeat_current","incumbent","frozen_base","lora500_scale0.01"]
        rows=[{"sample_id":sid,"mode":mode,"noise_sha256":"same-"+sid} for sid in ("a","b") for mode in modes]
        evaluate.validate_row_coverage(rows,["a","b"],modes)
        with self.assertRaisesRegex(ValueError,"Incomplete"):
            evaluate.validate_row_coverage(rows[:-1],["a","b"],modes)
        bad=copy.deepcopy(rows);bad[-1]["noise_sha256"]="different"
        with self.assertRaisesRegex(ValueError,"same per-window"):
            evaluate.validate_row_coverage(bad,["a","b"],modes)


if __name__ == "__main__": unittest.main(verbosity=2)
