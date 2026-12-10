"""Independently audit matched-prefix pilot records and checkpoints on CPU.

No image, prediction, LPIPS score, or held-out evaluation is read. Sample order
is reconstructed from the documented epoch/seed rule rather than importing the
training helper. The audit verifies recorded execution and recoverable state;
it cannot prove every floating-point operation without rerunning GPU training.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(8 << 20), b""):
            result.update(block)
    return result.hexdigest()


def resolve_recorded(path):
    path = Path(path)
    if str(path).startswith("/work/"):
        return ROOT / path.relative_to("/work")
    return path if path.is_absolute() else ROOT / path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/miniworld-optimize-20261207/matched-pilot")
    args = parser.parse_args()
    torch.set_num_threads(2)
    started = time.monotonic()
    checks = 0

    def require(condition, message):
        nonlocal checks
        if not condition:
            raise AssertionError(message)
        checks += 1

    plan_path = args.run / "experiment-plan.json"
    log_path = args.run / "training/steps-0-1000.jsonl"
    report_path = args.run / "training/report-0-1000.json"
    plan = json.loads(plan_path.read_text())
    report = json.loads(report_path.read_text())
    config = plan["config"]
    require(config == report["config"], "Plan/report configuration mismatch")
    require(config["seed"] == 17 and config["updates"] == 1000, "Unexpected seed/budget")
    require(config["checkpoints"] == [250, 500, 1000], "Unexpected checkpoint schedule")
    require(config["warm_start"] is None, "Pilot unexpectedly warm-started")
    require(report["completed_step"] == 1000 and report["resume_start_step"] == 0, "Incomplete/resumed pilot")
    require(report["trainable_parameters"] == 474752, "Trainable parameter count differs")
    data_run = resolve_recorded(config["data_run"])
    manifest_path = data_run / "data/manifest.json"
    index_path = data_run / "cache/index.json"
    require(digest(manifest_path) == config["manifest_sha256"], "Data manifest hash differs")
    require(digest(index_path) == config["cache_index_sha256"], "Cache index hash differs")
    manifest = json.loads(manifest_path.read_text())
    index = json.loads(index_path.read_text())
    source_rows = {s["sample_id"]: s for s in manifest["samples"]}
    cache_rows = {s["sample_id"]: s for s in index["samples"]}
    train_ids = sorted(sid for sid, row in source_rows.items() if row["eval_partition"] == "train")
    require(len(train_ids) == config["windows"] == 192, "Training inventory differs")
    train_days = {source_rows[sid]["recording_day"] for sid in train_ids}
    forbidden_days = {row["recording_day"] for row in source_rows.values() if row["eval_partition"] != "train"}
    require(not train_days & forbidden_days, "Old dev/test date entered training")
    reservation_path = args.run.parent / "data-reservation.json"
    reservation = json.loads(reservation_path.read_text())
    new_reserved = set(reservation["partition_days"]["dev"] + reservation["partition_days"]["test"])
    require(not train_days & new_reserved, "New reserved dates entered the pilot")
    for filename, checksum in config["code_sha256"].items():
        require(digest(ROOT / filename) == checksum, f"Training/source code changed: {filename}")
    require(digest(ROOT / "weights/miniworld/MiniWorld_0_5b_re10k.pt") == config["base_sha256"], "Frozen base hash differs")
    for sid in train_ids:
        require(sid in cache_rows, f"Missing cached training sample: {sid}")
        row = cache_rows[sid]
        require(row["partition"] == "train", f"Cache partition differs: {sid}")
        require(row["route"] == source_rows[sid]["route"], f"Cache route differs: {sid}")
        require(digest(index_path.parent / row["file"]) == row["sha256"], f"Training cache bytes changed: {sid}")
    records = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    require(len(records) == 1000, "Log count differs from completed updates")
    require([r["step"] for r in records] == list(range(1, 1001)), "Steps are not contiguous and unique")
    permutations = {}
    for epoch in range(math.ceil(1000 / 192)):
        generator = np.random.default_rng(np.random.SeedSequence([17, epoch]))
        permutations[epoch] = generator.permutation(192).tolist()
    for ordinal, row in enumerate(records):
        epoch, offset = divmod(ordinal, 192)
        expected_id = train_ids[permutations[epoch][offset]]
        require(row["sample_id"] == expected_id, f"Deterministic sample order mismatch at step {ordinal+1}")
        require(source_rows[row["sample_id"]]["eval_partition"] == "train", f"Nontraining update {ordinal+1}")
        require(row["context_task"] == ordinal % 2, f"Task schedule mismatch at step {ordinal+1}")
        require(math.isfinite(row["loss"]) and row["loss"] >= 0, f"Nonfinite/negative loss at step {ordinal+1}")
        require(math.isfinite(row["gradient_norm"]) and row["gradient_norm"] >= 0, f"Nonfinite/negative gradient norm at step {ordinal+1}")
        require(math.isfinite(row["elapsed_seconds"]) and row["elapsed_seconds"] > 0, f"Invalid elapsed time at step {ordinal+1}")
        if ordinal:
            require(row["elapsed_seconds"] > records[ordinal-1]["elapsed_seconds"], f"Nonmonotonic log time at step {ordinal+1}")
    for epoch in range(5):
        require(Counter(r["sample_id"] for r in records[epoch * 192:(epoch+1)*192]) == Counter(train_ids),
                f"Full epoch {epoch} omits or duplicates a sample")
    require(report["elapsed_seconds"] >= records[-1]["elapsed_seconds"], "Report ends before final update")
    require(Counter(r["context_task"] for r in records) == {0: 500, 1: 500}, "Task counts differ")
    expected_shapes = {"feature_norm.weight": [384], "feature_norm.bias": [384],
                       "input_proj.weight": [64, 385, 1, 1], "input_proj.bias": [64],
                       "output_proj.weight": [6912, 64, 1, 1], "output_proj.bias": [6912]}
    checkpoints = []
    previous_adapter = None
    for checkpoint_record in report["checkpoints"]:
        step = checkpoint_record["step"]
        checkpoint_path = args.run / "training" / checkpoint_record["file"]
        require(digest(checkpoint_path) == checkpoint_record["sha256"], f"Checkpoint hash mismatch: {step}")
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        required_keys = {"adapter", "optimizer", "config", "model_info", "plan_sha256", "step", "epoch",
                         "resume_start_step", "torch_rng_state", "cuda_rng_state", "rng_policy"}
        require(required_keys <= set(state), f"Incomplete checkpoint payload: {step}")
        require(state["config"] == config, f"Checkpoint config differs: {step}")
        require(state["plan_sha256"] == digest(plan_path), f"Checkpoint plan hash differs: {step}")
        require(state["step"] == step and state["resume_start_step"] == 0, f"Checkpoint step/resume differs: {step}")
        require(state["epoch"] == step / 192, f"Checkpoint epoch differs: {step}")
        require(state["model_info"]["learned_weights_strictly_matched"] is True, f"Frozen base not strictly loaded: {step}")
        adapter = state["adapter"]
        require(set(adapter) == set(expected_shapes), f"Unexpected adapter state keys: {step}")
        for name, shape in expected_shapes.items():
            value = adapter[name]
            require(list(value.shape) == shape and value.dtype == torch.float32, f"Adapter shape/dtype differs: {step}/{name}")
            require(value.device.type == "cpu" and bool(torch.isfinite(value).all()), f"Adapter values invalid: {step}/{name}")
        require(sum(v.numel() for v in adapter.values()) == 474752, f"Adapter size differs: {step}")
        require(float(adapter["output_proj.weight"].abs().sum()) > 0, f"Adapter stayed zero-initialized: {step}")
        optimizer = state["optimizer"]
        require(len(optimizer["param_groups"]) == 1, f"Unexpected optimizer groups: {step}")
        group = optimizer["param_groups"][0]
        require(group["lr"] == config["lr"] and group["weight_decay"] == config["weight_decay"], f"Optimizer hyperparameters differ: {step}")
        require(tuple(group["betas"]) == (.9, .999) and group["eps"] == 1e-8, f"AdamW defaults differ: {step}")
        require(group["params"] == list(range(6)) and set(optimizer["state"]) == set(range(6)), f"Optimizer parameter identity differs: {step}")
        parameters = []
        for param_id, (name, value) in enumerate(adapter.items()):
            saved = optimizer["state"][param_id]
            require(set(saved) == {"step", "exp_avg", "exp_avg_sq"}, f"Missing optimizer state: {step}/{name}")
            require(int(saved["step"].item()) == step, f"Optimizer step counter differs: {step}/{name}")
            for key in ("exp_avg", "exp_avg_sq"):
                require(saved[key].shape == value.shape and bool(torch.isfinite(saved[key]).all()), f"Optimizer moments invalid: {step}/{name}/{key}")
            require(bool((saved["exp_avg_sq"] >= 0).all()), f"Negative second moment: {step}/{name}")
            parameters.append(torch.nn.Parameter(value.clone()))
        restored = torch.optim.AdamW(parameters, lr=config["lr"], weight_decay=config["weight_decay"])
        restored.load_state_dict(optimizer)
        require(len(restored.state) == 6, f"CPU optimizer restore failed: {step}")
        cpu_rng, cuda_rng = state["torch_rng_state"], state["cuda_rng_state"]
        require(cpu_rng.dtype == torch.uint8 and cpu_rng.ndim == 1 and cpu_rng.numel() == 5056, f"CPU RNG format differs: {step}")
        require(cuda_rng.dtype == torch.uint8 and cuda_rng.ndim == 1 and cuda_rng.numel() == 16, f"CUDA RNG format differs: {step}")
        local_generator = torch.Generator(device="cpu")
        local_generator.set_state(cpu_rng)
        require(torch.equal(local_generator.get_state(), cpu_rng), f"CPU RNG restore failed: {step}")
        delta = None
        if previous_adapter is not None:
            delta = sum(float((adapter[key] - previous_adapter[key]).double().square().sum()) for key in adapter) ** .5
            require(math.isfinite(delta) and delta > 0, f"Weights did not change between checkpoints: {step}")
        previous_adapter = {key: value.clone() for key, value in adapter.items()}
        checkpoints.append({"step": step, "sha256": checkpoint_record["sha256"], "parameters": 474752,
                            "optimizer_parameter_states": 6, "CPU_optimizer_restore": "passed",
                            "CPU_rng_restore": "passed", "CUDA_rng_format": "16-byte torch.uint8, CPU inspection only",
                            "adapter_L2_change_from_previous_checkpoint": delta})
    require([c["step"] for c in checkpoints] == [250, 500, 1000], "Missing/extra checkpoint")
    output = {"schema": "matched-prefix-training-audit-v1", "status": "passed", "checks": checks,
              "created_utc": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": time.monotonic() - started,
              "device": "cpu", "CUDA_operations": False, "test_RGB_or_predictions_read": False,
              "command": " ".join([sys.executable, *sys.argv]),
              "source_sha256": {"plan": digest(plan_path), "training_log": digest(log_path),
                                "training_report": digest(report_path), "data_manifest": digest(manifest_path),
                                "cache_index": digest(index_path), "audit_code": digest(__file__)},
              "updates": 1000, "unique_logged_steps": 1000, "sample_order": "Every update matches independently reconstructed seed17 epoch permutation",
              "context_tasks": {"0": 500, "1": 500}, "training_windows": 192, "training_recording_days": len(train_days),
              "complete_epochs": 5, "partial_epoch_updates": 40,
              "training_dates_disjoint_from_old_dev_test_and_new_dev_test": True,
              "loss_range": [min(r["loss"] for r in records), max(r["loss"] for r in records)],
              "gradient_norm_range": [min(r["gradient_norm"] for r in records), max(r["gradient_norm"] for r in records)],
              "checkpoints": checkpoints,
              "limitations": "This audits immutable execution logs, source/data identities, all training-cache bytes and recoverable CPU checkpoint state. It does not rerun GPU training, restore CUDA RNG on GPU, or imply predictive-quality improvement.",
              "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__}}
    (args.run / "training-audit.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output), flush=True)


if __name__ == "__main__":
    main()
