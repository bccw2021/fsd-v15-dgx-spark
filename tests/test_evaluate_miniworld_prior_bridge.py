"""CPU-only audit-binding, controlled-pair and inference isolation tests."""
from __future__ import annotations

from contextlib import ExitStack, redirect_stderr
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import torch
import evaluate_miniworld_prior_bridge as evaluate
from evaluate_miniworld_lora_ablations import OBSERVED_FIELDS


def cohort():
    return [{"sample_id": f"r{route}-w{window}", "route": f"route{route}", "recording_day": f"dev-day{route}",
             "partition": "dev", "split": "val"} for route in range(4) for window in range(8)]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value))


def warm_fixture(root):
    directory = root / "parent/warm"; directory.mkdir(parents=True)
    data = root / "data"; (data / "data").mkdir(parents=True)
    manifest = data / "data/manifest.json"; manifest.write_text("{}")
    (data / "optimization-contract.json").write_text("{}")
    write_json(directory / "input-reconstruction/index.json", {})
    write_json(directory.parent / "experiment-plan.json", {})
    base = root / "base.pt"; base.write_bytes(b"base")
    for name in evaluate.AUDIT_CODE.values():
        path = root / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b"fixed audit source")
    samples = cohort(); ids = [s["sample_id"] for s in samples]
    inv = {"manifest_path": str(manifest), "manifest_sha256": evaluate.sha256(manifest),
        "cache_index_sha256": "cache-index", "data_rows": {}, "cache_rows": {}}
    for sample in samples:
        sid = sample["sample_id"]
        inv["data_rows"][sid] = {**sample, "eval_partition": "dev", "sha256": "source-" + sid}
        inv["cache_rows"][sid] = {"sha256": "cache-" + sid}
    inv["data_rows"]["sealed"] = {"eval_partition": "test", "recording_day": "sealed-day"}
    parent = {"path": str(root / "parent/training/checkpoint-500.pt"), "sha256": "parent500", "step": 500}
    plan = {"cohort": "newdev32", "scale": .01, "sampling_steps": 8, "cfg": 1., "vae_dtype": "float32", "seed": 17,
        "manifest_sha256": inv["manifest_sha256"], "cache_index_sha256": inv["cache_index_sha256"],
        "metric_frames": list(range(1, 9)), "code_sha256": {}, "candidate": parent,
        "samples": [{**s, "source_sha256": "source-" + s["sample_id"], "cache_sha256": "cache-" + s["sample_id"]} for s in samples],
        "preview_ids": [s["sample_id"] for s in samples if s["sample_id"].endswith("w0")]}
    rows, encodings, raw_hashes, prior_hashes, input_hashes = [], [], {}, {}, {}
    for sample in samples:
        sid = sample["sample_id"]
        for mode in ("truth", *evaluate.WARM_MODES):
            relative = f"raw/{sid}__{mode}.npz"; path = directory / relative
            path.parent.mkdir(exist_ok=True); path.write_bytes((sid + mode).encode())
            digest = evaluate.sha256(path); raw_hashes[relative] = digest
            if mode != "truth":
                rows.append({**sample, "mode": mode, "raw_file": relative, "raw_sha256": digest,
                    "evaluated_frame_indices": list(range(1, 9)), "lpips": .1, "ssim": .9, "psnr_db": 25.})
        relative = f"priors/{sid}.npz"; path = directory / relative; path.parent.mkdir(exist_ok=True); path.write_bytes(sid.encode())
        digest = evaluate.sha256(path); prior_hashes[relative] = digest
        encodings.append({"sample_id": sid, "prior_file": relative, "prior_file_sha256": digest})
        relative = f"tensors/{sid}.npz"; path = directory / "input-reconstruction" / relative
        path.parent.mkdir(exist_ok=True); path.write_bytes(sid.encode()); input_hashes[relative] = evaluate.sha256(path)
    parity_raw = directory / "parity-t1-first-window.npz"; parity_raw.write_bytes(b"exact parity")
    raw_hashes[parity_raw.name] = evaluate.sha256(parity_raw)
    results = {"plan": plan, "rows": rows, "prior_encodings": encodings, "metric": {"name": "CPU-test-metric"}}
    write_json(directory / "plan.json", plan); write_json(directory / "results.json", results)
    write_json(directory / "parity.json", {}); write_json(directory / "prior-encodings.json", encodings)
    (directory / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    files = {key: directory / name for key, name in (("plan", "plan.json"), ("results", "results.json"),
        ("rows", "rows.jsonl"), ("parity", "parity.json"), ("prior_encodings", "prior-encodings.json"))}
    audit = {"schema": "miniworld-warm-start-development-audit-v1", "status": "passed", "windows": 32, "rows": 256,
        "test_images_or_predictions_read": False, "same_checkpoint_t1_exact": True,
        "all_mixed_initialization_hashes_recomputed": True,
        "source_sha256": {**{key: evaluate.sha256(path) for key, path in files.items()},
            "training_plan": evaluate.sha256(directory.parent / "experiment-plan.json"), "manifest": inv["manifest_sha256"],
            "cache_index": inv["cache_index_sha256"], "optimization_contract": evaluate.sha256(data / "optimization-contract.json"),
            "inputs_index": evaluate.sha256(directory / "input-reconstruction/index.json"),
            **{key: evaluate.sha256(root / name) for key, name in evaluate.AUDIT_CODE.items()}},
        "raw_artifact_sha256": raw_hashes, "prior_artifact_sha256": prior_hashes,
        "input_reconstruction_artifact_sha256": input_hashes}
    write_json(directory / "audit.json", audit)
    return directory, inv, ids, parent, base


class ReferenceTests(unittest.TestCase):
    def read(self, root, fixture):
        directory, inv, ids, parent, base = fixture
        with patch.object(evaluate, "ROOT", root), patch.object(evaluate, "BASE", base), \
                patch.object(evaluate, "WARM_SOURCES", ()), patch.object(evaluate, "validate_candidate", return_value=parent) as candidate:
            reference = evaluate.read_warm_reference(directory, inv, ids)
            self.assertIn("sealed-day", candidate.call_args.args[4])
            return reference

    def test_complete_reference_preserves_all_rows_raw_and_prior_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); fixture = warm_fixture(root); ref = self.read(root, fixture)
            self.assertEqual(len(ref["rows"]), 256); self.assertEqual(len(ref["raw_files"]), 320)
            historical = evaluate.reused_rows(ref)
            self.assertTrue(all(row["generation_timing_is_current_run"] is False for row in historical))
            self.assertTrue(all(row["measurement_origin"] == "copied_from_audited_warm_reference" for row in historical))
            self.assertNotIn("generation_timing_is_current_run", ref["rows"][0])

    def test_rejects_incomplete_audit_and_changed_bound_files(self):
        for kind in ("status", "plan", "raw", "parity_raw", "prior", "input", "audit_source", "source_inventory"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as folder:
                root = Path(folder); fixture = warm_fixture(root); directory, _, ids, _, _ = fixture
                if kind == "status":
                    audit = json.loads((directory / "audit.json").read_text()); audit["status"] = "failed"; write_json(directory / "audit.json", audit)
                elif kind == "source_inventory":
                    with patch.object(evaluate, "WARM_SOURCES", ("missing.py",)), patch.object(evaluate, "ROOT", root), \
                            patch.object(evaluate, "BASE", fixture[4]):
                        with self.assertRaisesRegex(ValueError, "source inventory"):
                            evaluate.read_warm_reference(directory, fixture[1], fixture[2])
                    continue
                else:
                    path = {"plan": directory / "plan.json", "raw": directory / f"raw/{ids[0]}__truth.npz",
                        "parity_raw": directory / "parity-t1-first-window.npz", "prior": directory / f"priors/{ids[0]}.npz",
                        "input": directory / f"input-reconstruction/tensors/{ids[0]}.npz",
                        "audit_source": root / evaluate.AUDIT_CODE["audit_code"]}[kind]
                    with path.open("ab") as handle: handle.write(b" ")
                with self.assertRaises(ValueError): self.read(root, fixture)

    def test_path_traversal_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            for relative in ("../outside", "/absolute"):
                with self.assertRaises(ValueError): evaluate.inside(folder, relative)


def pair_fixture(root):
    parent_path = root / "parent.pt"
    parent = {"adapter": {"weight": torch.tensor([.7])}, "lora": {"value": torch.tensor([-.3]), "_extra_state": {"rank": 8}}}
    torch.save(parent, parent_path)
    parent_ref = {"path": str(parent_path), "sha256": evaluate.sha256(parent_path), "step": 500}
    samples = cohort(); ids = [s["sample_id"] for s in samples]
    train_ids = [f"train-{i:04d}" for i in range(1024)]
    inv = {"data_rows": {sid: {"eval_partition": "train", "recording_day": "train-day"} for sid in train_ids}}
    inv["data_rows"].update({s["sample_id"]: {**s, "eval_partition": "dev"} for s in samples})
    inv["data_rows"]["sealed"] = {"eval_partition": "test", "recording_day": "sealed-day"}
    base = root / "base.pt"; base.write_bytes(b"base")
    sidecar = root / "sidecar"; identity = {"original_manifest": "same"}
    index = {"status": "complete", "identity": identity, "identity_sha256": evaluate.canonical_hash(identity)}
    write_json(sidecar / "index.json", index)
    for mode in evaluate.ARMS:
        run = root / mode; (run / "training").mkdir(parents=True)
        config = {"schema": "miniworld-static-prior-bridge-lora-v1", "loss_kind": mode, "rho": .5,
            "task_policy": "alternating", "seed": 17, "windows": 1024, "units_per_meter": .01,
            "lora_rank": 8, "lora_alpha": 8., "updates": 4096, "checkpoints": [1024, 2048, 4096],
            "warm_start": {"path": str(parent_path), "sha256": parent_ref["sha256"], "parameters": "UVE adapter AND attention LoRA"},
            "flow": mode, "static_prior_cache": None if mode == "low_t" else {"directory": str(sidecar),
                "index_sha256": evaluate.sha256(sidecar / "index.json"), "identity_sha256": index["identity_sha256"]}}
        write_json(run / "experiment-plan.json", {"config": config})
        initial = {**copy.deepcopy(parent), "step": 0, "parent_step": 500, "config": config,
            "plan_sha256": evaluate.sha256(run / "experiment-plan.json"), "optimizer": {"state": {}}}
        torch.save(initial, run / "training/initialization.pt")
        torch.save({"config": config}, run / "training/checkpoint-1024.pt")
        rows = [{"step": i + 1, "sample_id": evaluate.sample_order(train_ids, i, 17), "context_tasks": [i % 2],
                 "noise_seed": 18 + i, "loss_kind": mode, "rho": .5, "loss": .1, "gradient_norm": .2} for i in range(1024)]
        (run / "training/steps-0-1024.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return inv, ids, {"parent": parent_ref}, base


class PairTests(unittest.TestCase):
    def validate(self, root, fixture):
        inv, ids, reference, base = fixture
        def candidate(path, step, run, inventory, held_out, expected_base):
            self.assertEqual(step, 1024); self.assertIn("sealed-day", held_out)
            return {"path": str(path), "sha256": evaluate.sha256(path), "step": step}
        with patch.object(evaluate, "BASE", base), patch.object(evaluate, "validate_candidate", side_effect=candidate) as validate:
            result = evaluate.validate_pair(root / "low_t", root / "bridge", 1024, inv, ids, reference)
            self.assertEqual(validate.call_count, 2)
            return result

    def test_identical_parent_initialization_and_all_1024_controls_pass(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); fixture = pair_fixture(root)
            candidates, states, provenance = self.validate(root, fixture)
            self.assertEqual(set(candidates), set(evaluate.ARMS))
            self.assertEqual(states["bridge"]["config"]["rho"], .5)
            self.assertTrue(provenance["low_t"]["UVE_and_LoRA_match_parent"])

    def test_changed_initialization_optimizer_sidecar_and_task_noise_are_rejected(self):
        for kind in ("uve", "lora", "optimizer", "sidecar", "task", "noise", "sample", "step"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as folder:
                root = Path(folder); fixture = pair_fixture(root); run = root / "bridge/training"
                if kind in ("uve", "lora", "optimizer"):
                    path = run / "initialization.pt"; state = torch.load(path, weights_only=True)
                    if kind == "uve": state["adapter"]["weight"] += 1
                    elif kind == "lora": state["lora"]["value"] += 1
                    else: state["optimizer"]["state"] = {0: {"step": 1}}
                    torch.save(state, path)
                elif kind == "sidecar":
                    with (root / "sidecar/index.json").open("a") as handle: handle.write(" ")
                else:
                    path = run / "steps-0-1024.jsonl"; rows = [json.loads(x) for x in path.read_text().splitlines()]
                    key, value = {"task": ("context_tasks", [1]), "noise": ("noise_seed", 19),
                                  "sample": ("sample_id", "dev"), "step": ("step", 2)}[kind]
                    rows[0][key] = value; path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                with self.assertRaises(ValueError): self.validate(root, fixture)


class InferenceTests(unittest.TestCase):
    def test_prior_requires_bitwise_original_fp32_values(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); prior = torch.randn(1, 2, 3, 1, 1)
            path = root / "priors/s.npz"; evaluate.atomic_npz(path, static_prior=prior.numpy())
            ref = {"directory": str(root), "prior_encodings": {"s": {"prior_file": "priors/s.npz",
                "prior_file_sha256": evaluate.sha256(path), "prior_sha256": evaluate.tensor_digest(prior)}}}
            self.assertTrue(evaluate.verify_prior_exact(prior, ref, "s")["prior_matches_warm_bitwise"])
            for changed in (prior + .00001, prior.half()):
                with self.assertRaises(ValueError): evaluate.verify_prior_exact(changed, ref, "s")

    def test_same_observed_inputs_and_full_cost_per_arm_no_future_labels(self):
        sample = {key: object() for key in OBSERVED_FIELDS}
        sample.update(sample_id="one", partition="dev", split="val", future_rgb=object(), target_latents=object())
        condition, noise, prior = object(), object(), object(); calls, rows = [], []
        def prepare(value):
            self.assertIs(value, sample)
            return condition, noise, prior, {"prior_encode_seconds": .3, "condition_seconds": .02}
        def predict(source, c, n, p):
            self.assertEqual(set(source), set(OBSERVED_FIELDS))
            self.assertNotIn("target_latents", source); self.assertNotIn("future_rgb", source)
            self.assertIs(c, condition); self.assertIs(n, noise); self.assertIs(p, prior)
            return None, None, {"generation_seconds": 1.}
        evaluate.run_pair([sample], prepare=prepare, install=calls.append, predict=predict,
            record=lambda s, mode, prediction, latents, timing: rows.append(timing))
        self.assertEqual(calls, ["low_t", "bridge"])
        self.assertEqual([row["standalone_inference_seconds_including_prior_encode"] for row in rows], [1.32, 1.32])
        sample["partition"] = "test"
        with self.assertRaises(ValueError): evaluate.run_pair([sample], prepare=prepare, install=calls.append, predict=predict, record=lambda *x: None)

    def test_all_mixed_noise_seed_and_condition_hashes_must_match_reference(self):
        values = {key: "same-" + key for key in evaluate.PAIRED_HASHES}
        evaluate.validate_paired_inputs(values, values)
        for key in evaluate.PAIRED_HASHES:
            changed = dict(values); changed[key] = "different"
            with self.assertRaises(ValueError): evaluate.validate_paired_inputs(changed, values)

    def test_summary_is_route_paired_and_rejects_partial_rows_or_amortized_cost(self):
        samples = cohort(); rows = []
        modes = (*evaluate.WARM_MODES, "low_t1024_rho0.5", "bridge1024_rho0.5")
        for sample in samples:
            for mode in modes:
                row = {**sample, "mode": mode, "evaluated_frame_indices": list(range(1, 9)),
                    "lpips": .2 if mode.startswith("bridge1024") else .3, "ssim": .9, "psnr_db": 20.,
                    **{key: sample["sample_id"] + key for key in evaluate.PAIRED_HASHES}}
                if mode not in evaluate.WARM_MODES:
                    row.update(sampling_steps=8, cfg=1., vae_dtype="float32", start_noise_time=.5,
                        prior_encode_seconds=.3, condition_seconds=.02, generation_seconds=1.,
                        standalone_inference_seconds_including_prior_encode=1.32)
                rows.append(row)
        result = evaluate.summarize(rows, samples, 1024)
        delta = result["paired_differences"]["bridge1024_rho0.5"]["low_t1024_rho0.5"]["lpips"]
        self.assertEqual(len(delta["per_route"]), 4)
        self.assertTrue(all(abs(value + .1) < 1e-12 for value in delta["per_route"].values()))
        self.assertEqual((result["bootstrap_draws"], result["bootstrap_seed"]), (10000, 17))
        self.assertFalse(result["overall_passed"]); self.assertFalse(result["test_evaluated"])
        with self.assertRaises(ValueError): evaluate.summarize(rows[:-1], samples, 1024)
        changed = copy.deepcopy(rows); changed[-1]["standalone_inference_seconds_including_prior_encode"] = 1.17
        with self.assertRaisesRegex(ValueError, "complete current prior"): evaluate.summarize(changed, samples, 1024)

    def test_parser_no_test_or_unplanned_step_switch(self):
        p = evaluate.parser(); required = ["--low-t-run", "/tmp/a", "--bridge-run", "/tmp/b", "--data-run", "/tmp/data",
            "--warm-reference", "/tmp/warm", "--out", "/tmp/out"]
        self.assertEqual(p.parse_args(required).step, 1024)
        with redirect_stderr(io.StringIO()):
            for extra in (["--step", "1000"], ["--partition", "test"]):
                with self.assertRaises(SystemExit): p.parse_args(required + extra)


if __name__ == "__main__": unittest.main(verbosity=2)
