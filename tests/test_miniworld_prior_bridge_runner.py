"""CPU-only independent audit of the new A/B trainer orchestration."""
from __future__ import annotations

from contextlib import ExitStack, redirect_stdout, redirect_stderr
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import torch
from torch import nn
import train_miniworld_lora as original
import train_miniworld_prior_bridge as train


class FakeLoRA(nn.Module):
    def __init__(self):
        super().__init__()
        self.value = nn.Parameter(torch.randn(()))
        self.merged = False

    def configuration(self): return {"rank": 8, "alpha": 8., "test_contract": "cpu-only"}
    def get_extra_state(self): return self.configuration()
    def set_extra_state(self, value):
        if value != self.configuration(): raise ValueError("Test LoRA contract changed")
    def parameter_count(self): return 1


def parent_weights():
    uve = nn.Linear(1, 1, bias=False); lora = FakeLoRA()
    with torch.no_grad(): uve.weight.fill_(.7); lora.value.fill_(-.3)
    return {"step": 500, "adapter": copy.deepcopy(uve.state_dict()), "lora": copy.deepcopy(lora.state_dict()),
            "lora_configuration": lora.configuration(), "optimizer": {"must_never_load": True}}


def args_for(root, mode="low_t", until=2, resume=None):
    return SimpleNamespace(run=root / mode, data_run=root / "data", parent=root / "parent/training/checkpoint-500.pt",
        mode=mode, prior_cache=root / "prior" if mode == "bridge" else None,
        updates=4, checkpoints=[2, 4], until_step=until, resume=resume)


def make_parent(root, *, day="train-day"):
    run = root / "parent"
    (run / "data").mkdir(parents=True); (run / "cache").mkdir(); (run / "training").mkdir()
    base = root / "base.pt"; base.write_bytes(b"frozen base fixture")
    train.atomic_json(run / "data/manifest.json", {"status": "complete", "samples": [
        {"eval_partition": "train", "recording_day": day}]})
    train.atomic_json(run / "cache/index.json", {"samples": []})
    config = {"schema": "matched-prefix-uve-attention-lora-v1", "data_run": str(run),
        "base_sha256": train.sha256(base), "manifest_sha256": train.sha256(run / "data/manifest.json"),
        "cache_index_sha256": train.sha256(run / "cache/index.json"), "code_sha256": {},
        "lora_rank": 8, "lora_alpha": 8., "loss_kind": "original", "warm_start": None,
        "training_recording_days": [day]}
    train.atomic_json(run / "experiment-plan.json", {"config": config})
    state = parent_weights(); state.update(config=config, plan_sha256=train.sha256(run / "experiment-plan.json"))
    path = run / "training/checkpoint-500.pt"; torch.save(state, path)
    return path, base, state


def inventory():
    rows = {f"train-{number:04d}": {"eval_partition": "train", "recording_day": "train-day"} for number in range(1024)}
    rows.update(dev={"eval_partition": "dev", "recording_day": "dev-day"},
                sealed={"eval_partition": "test", "recording_day": "sealed-day"})
    return {"data_rows": rows, "manifest_sha256": "source-manifest", "cache_index_sha256": "source-cache"}


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_loads_both_parent_parameter_sets_with_fresh_optimizer(self):
        parent = parent_weights(); uve = nn.Linear(1, 1, bias=False); lora = FakeLoRA()
        optimizer = train.optimizer_for(uve, lora)
        train.initialize_both(uve, lora, parent)
        torch.testing.assert_close(uve.weight, parent["adapter"]["weight"], rtol=0, atol=0)
        torch.testing.assert_close(lora.value, parent["lora"]["value"], rtol=0, atol=0)
        self.assertEqual(optimizer.state_dict()["state"], {})
        self.assertEqual([(g["name"], g["lr"]) for g in optimizer.param_groups], [("uve", 1e-4), ("attention_lora", 5e-5)])
        changed = copy.deepcopy(parent); changed["lora_configuration"]["rank"] = 16
        with self.assertRaisesRegex(ValueError, "configuration"): train.initialize_both(uve, lora, changed)

    def test_config_binds_parent_source_plan_sidecar_and_exact_train_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); path, base, state = make_parent(root); args = args_for(root); args.parent = path
            inv = inventory()
            with patch.object(original, "BASE", base), patch.object(original, "SOURCES", ()), patch.object(train, "SOURCES", ()):
                with patch.object(train, "static_prior_inventory") as load_prior:
                    low, ids, _, prior = train.config_for(args, inv)
                    load_prior.assert_not_called(); self.assertIsNone(prior)
                self.assertEqual(len(ids), 1024); self.assertNotIn("dev", ids); self.assertNotIn("sealed", ids)
                self.assertEqual(low["warm_start"]["sha256"], train.sha256(path))
                self.assertEqual(low["warm_start"]["parameters"], "UVE adapter AND attention LoRA")
                self.assertEqual(low["warm_start"]["optimizer"], "reset for new objective")
                self.assertEqual(low["manifest_sha256"], "source-manifest")
                self.assertEqual(low["cache_index_sha256"], "source-cache")
                self.assertEqual(low["training_recording_days"], ["train-day"])
                args.mode = "bridge"; args.prior_cache = root / "prior"
                sidecar = {"index_sha256": "sidecar-index", "identity_sha256": "sidecar-identity"}
                with patch.object(train, "static_prior_inventory", return_value=sidecar) as load_prior:
                    bridge, bridge_ids, _, bound = train.config_for(args, inv)
                    load_prior.assert_called_once_with(args.prior_cache, inv, ids)
                self.assertEqual(bridge_ids, ids); self.assertEqual(bound, sidecar)
                self.assertEqual(bridge["static_prior_cache"]["index_sha256"], "sidecar-index")
                self.assertEqual(bridge["static_prior_cache"]["identity_sha256"], "sidecar-identity")
                self.assertEqual(bridge["rho"], .5)
                self.assertEqual(bridge["warm_start"], low["warm_start"])
                args.mode = "low_t"
                with self.assertRaisesRegex(ValueError, "Only bridge"): train.config_for(args, inv)
                args.prior_cache = None
                with (path.parent.parent / "experiment-plan.json").open("a") as handle: handle.write(" ")
                with self.assertRaisesRegex(ValueError, "audited original-loss"): train.config_for(args, inv)

    def test_parent_ancestry_on_dev_or_sealed_dates_is_rejected_from_metadata(self):
        for forbidden in ("dev-day", "sealed-day"):
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder); path, base, _ = make_parent(root, day=forbidden)
                args = args_for(root); args.parent = path
                with patch.object(original, "BASE", base), patch.object(original, "SOURCES", ()), patch.object(train, "SOURCES", ()):
                    with self.assertRaisesRegex(ValueError, "overlap"): train.config_for(args, inventory())

    def test_exact_resume_rejects_other_arm_plan_source_or_sidecar(self):
        config = {"loss_kind": "bridge", "code_sha256": {"module": "frozen"}, "rho": .5,
                  "static_prior_cache": {"index_sha256": "index", "identity_sha256": "identity"}}
        contract = FakeLoRA().configuration()
        state = {"config": config, "plan_sha256": "plan", "lora_configuration": contract,
                 "lora": {"_extra_state": contract}}
        train.verify_resume(state, config, "plan", contract)
        for changed in ({**config, "loss_kind": "low_t"}, {**config, "rho": .25},
                        {**config, "code_sha256": {"module": "changed"}},
                        {**config, "static_prior_cache": {"index_sha256": "changed", "identity_sha256": "identity"}}):
            with self.assertRaisesRegex(ValueError, "Resume data"): train.verify_resume(state, changed, "plan", contract)
        with self.assertRaisesRegex(ValueError, "Resume data"): train.verify_resume(state, config, "another-plan", contract)

    def test_source_snapshot_is_content_bound_and_never_overwrites_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); source = root / "scripts/frozen.py"; source.parent.mkdir(); source.write_text("original\n")
            config = {"code_sha256": {"scripts/frozen.py": train.sha256(source)}}
            with patch.object(train, "ROOT", root):
                train.snapshot_sources(root / "run", config); train.snapshot_sources(root / "run", config)
                target = root / "run/provenance/source-snapshot/scripts/frozen.py"
                self.assertEqual(target.read_bytes(), source.read_bytes())
                target.write_text("changed snapshot\n")
                with self.assertRaisesRegex(ValueError, "snapshot differs"): train.snapshot_sources(root / "run", config)
                source.write_text("changed source\n")
                with self.assertRaisesRegex(ValueError, "Source changed"): train.snapshot_sources(root / "other-run", config)

    def run_mock_main(self, args, *, nontraining=False):
        parent = parent_weights(); ids = ["train-a", "train-b", "train-c", "train-d"]
        config = {"code_sha256": {}, "loss_kind": args.mode, "rho": .5, "updates": 4,
                  "checkpoints": [2, 4], "parent_identity": "same-frozen-parent-500"}
        prior_inv = {"cpu_sidecar": True} if args.mode == "bridge" else None
        events = []; models = []

        def load_model(*unused, **kwargs):
            net = nn.Module(); net.base = nn.Parameter(torch.tensor(5.), requires_grad=False)
            models.append(net)
            return SimpleNamespace(net=net, timestep_shift=2.667), {"device": "cpu-mock"}

        def inject_uve(model):
            model.net.uve = nn.Linear(1, 1, bias=False)
            return model.net.uve

        def inject_lora(model, **kwargs):
            model.net.lora = FakeLoRA()
            return model.net.lora

        def get(sid):
            self.assertIn(sid, ids)
            events.append(("read", sid))
            return {"partition": "dev" if nontraining else "train", "sample_id": sid}

        def loss(net, sample, condition, seed, **kwargs):
            events.append(("loss", sample["sample_id"], seed, kwargs["step"], kwargs["step"] % 2, kwargs["mode"]))
            self.assertEqual(kwargs["rho"], .5); self.assertEqual(kwargs["timestep_shift"], 2.667)
            if args.mode == "low_t": self.assertIsNone(kwargs["static_prior"])
            else: self.assertTrue(torch.equal(kwargs["static_prior"], torch.tensor([3.])))
            return (net.uve.weight.sum() + 2 * net.lora.value - .1 + .02 * torch.rand(())).square()

        with ExitStack() as stack:
            replacements = {"parser": SimpleNamespace(parse_args=lambda: args), "setup": None,
                "data_access": ({}, get), "config_for": (config, ids, parent, prior_inv),
                "environment": {"device": "cpu-mock"}}
            for name, value in replacements.items(): stack.enter_context(patch.object(train, name, return_value=value))
            for name, function in (("load_model", load_model), ("inject_uve_conditioner", inject_uve),
                                   ("inject_attention_lora", inject_lora), ("prior_bridge_flow_loss", loss)):
                stack.enter_context(patch.object(train, name, side_effect=function))
            stack.enter_context(patch.object(train, "condition_for_motion", return_value=(torch.tensor([0.]), {})))
            prior_loader = stack.enter_context(patch.object(train, "load_static_prior", return_value=torch.tensor([3.])))
            for name in ("synchronize", "reset_peak_memory_stats", "set_rng_state"):
                stack.enter_context(patch.object(torch.cuda, name))
            stack.enter_context(patch.object(torch.cuda, "get_rng_state", return_value=torch.tensor([0], dtype=torch.uint8)))
            stack.enter_context(patch.object(torch.cuda, "max_memory_allocated", return_value=0))
            stack.enter_context(redirect_stdout(io.StringIO()))
            train.main()
            if args.mode == "low_t": prior_loader.assert_not_called()
            else: self.assertEqual(prior_loader.call_count, sum(event[0] == "loss" for event in events))
        return events, models[0]

    def test_both_arms_share_samples_tasks_seeds_and_initialization_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); events = []
            for mode in ("low_t", "bridge"):
                args = args_for(root, mode)
                recorded, net = self.run_mock_main(args)
                events.append([event[1:5] for event in recorded if event[0] == "loss"])
                initial = torch.load(args.run / "training/initialization.pt", weights_only=True)
                parent = parent_weights()
                self.assertEqual(initial["step"], 0); self.assertEqual(initial["parent_step"], 500)
                self.assertEqual(initial["optimizer"]["state"], {})
                torch.testing.assert_close(initial["adapter"]["weight"], parent["adapter"]["weight"], rtol=0, atol=0)
                torch.testing.assert_close(initial["lora"]["value"], parent["lora"]["value"], rtol=0, atol=0)
                final = torch.load(args.run / "training/checkpoint-2.pt", weights_only=True)
                self.assertEqual(final["parent_step"], 500)
                self.assertTrue(final["optimizer"]["state"])
                self.assertEqual(float(net.base), 5.); self.assertIsNone(net.base.grad)
            self.assertEqual(events[0], events[1])
            self.assertEqual([event[1:] for event in events[0]], [(18, 0, 0), (19, 1, 1)])

    def test_same_arm_resume_is_exact_including_optimizer_rng_and_sample_order(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            full = args_for(root / "full", "bridge", until=4)
            full_events, _ = self.run_mock_main(full)
            split = args_for(root / "split", "bridge", until=2)
            first_events, _ = self.run_mock_main(split)
            split.until_step = 4; split.resume = split.run / "training/checkpoint-2.pt"
            second_events, _ = self.run_mock_main(split)
            full_state = torch.load(full.run / "training/checkpoint-4.pt", weights_only=True)
            split_state = torch.load(split.run / "training/checkpoint-4.pt", weights_only=True)
            torch.testing.assert_close(full_state["adapter"]["weight"], split_state["adapter"]["weight"], rtol=0, atol=0)
            torch.testing.assert_close(full_state["lora"]["value"], split_state["lora"]["value"], rtol=0, atol=0)
            for key, values in full_state["optimizer"]["state"].items():
                for field, value in values.items():
                    torch.testing.assert_close(value, split_state["optimizer"]["state"][key][field], rtol=0, atol=0)
            torch.testing.assert_close(full_state["torch_rng_state"], split_state["torch_rng_state"], rtol=0, atol=0)
            self.assertEqual(full_events, first_events + second_events)
            self.assertEqual(split_state["resume_start_step"], 2)

    def test_training_guard_rejects_held_out_sample_before_loss(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "Nontraining"):
                self.run_mock_main(args_for(Path(folder)), nontraining=True)

    def test_parser_fixed_defaults_have_no_test_partition_entrypoint(self):
        p = train.parser(); required = ["--run", "/tmp/run", "--data-run", "/tmp/data",
            "--parent", "/tmp/parent", "--mode", "low_t"]
        args = p.parse_args(required)
        self.assertEqual((args.updates, args.checkpoints, args.until_step), (4096, [1024, 2048, 4096], 1024))
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit): p.parse_args(required + ["--partition", "test"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
