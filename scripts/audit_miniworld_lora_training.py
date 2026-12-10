"""Audit completed UVE+LoRA training intervals and recoverable state on CPU."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import time
import numpy as np
import torch
from audit_miniworld_lora_common import (ROOT, Checks, digest, resolve, code_hashes,
    training_ancestry, check_log, parameter_shapes, lora_contract, state_delta, restore_cpu_rng)


def audit(run, until):
    started = time.monotonic(); check = Checks(); run = resolve(run)
    plan_path = run / "experiment-plan.json"; plan = json.loads(plan_path.read_text()); config = plan["config"]
    check(config["seed"] == 17 and config["data_kind"] == "optimize", "Unexpected experiment contract")
    check(until in config["checkpoints"] and until <= config["updates"], "Audit boundary not predeclared")
    check(config["optimizer"] == "AdamW" and config["weight_decay"] == .01, "Optimizer contract differs")
    code_hashes(config["code_sha256"], check)
    check(digest(ROOT / "weights/miniworld/MiniWorld_0_5b_re10k.pt") == config["base_sha256"], "Base weight bytes changed")
    data_run = resolve(config["data_run"]); mp = data_run / "data/manifest.json"; ip = data_run / "cache/index.json"
    check(digest(mp) == config["manifest_sha256"] and digest(ip) == config["cache_index_sha256"], "Training data identities changed")
    manifest, index = json.loads(mp.read_text()), json.loads(ip.read_text())
    check(manifest["status"] == "complete" and index["manifest_sha256"] == digest(mp), "Incomplete/unbound training data")
    data = {r["sample_id"]: r for r in manifest["samples"]}; cache = {r["sample_id"]: r for r in index["samples"]}
    check(len(data) == len(manifest["samples"]) and len(cache) == len(index["samples"]), "Duplicate data/cache identities")
    ids = sorted(sid for sid, row in data.items() if row["eval_partition"] == "train")
    check(len(ids) == config["windows"], "Training window count differs")
    train_days = {data[sid]["recording_day"] for sid in ids}
    held_days = {r["recording_day"] for r in data.values() if r["eval_partition"] != "train"}
    held_routes = {r["route"] for r in data.values() if r["eval_partition"] != "train"}
    check(not train_days & held_days and not {data[sid]["route"] for sid in ids} & held_routes, "Training/held-out date or route overlap")
    check(sorted(train_days) == config["current_training_recording_days"], "Current training-day claim differs")
    check(sorted(held_days) == config["excluded_development_and_test_recording_days"], "Held-out date claim differs")
    reservation = json.loads((data_run / "data-reservation.json").read_text())
    check(held_days == set(reservation["partition_days"]["dev"] + reservation["partition_days"]["test"]), "Held-out dates differ from frozen reservation")
    for sid in ids:
        row = cache[sid]; source = data[sid]
        check(row["partition"] == "train" and row["source_sha256"] == source["sha256"], f"Cache partition/source mismatch: {sid}")
        check(all(row[k] == source[k] for k in ("route", "recording_day", "cutoff_timestamp_s")), f"Cache sample identity mismatch: {sid}")
        check(digest(ip.parent / row["file"]) == row["sha256"], f"Training cache content changed: {sid}")
    warm = config.get("warm_start"); previous_uve = None; ancestry = None
    if warm:
        check(digest(resolve(warm["path"])) == warm["sha256"], "Warm-start checkpoint changed")
        ancestry = training_ancestry(warm["path"], config["base_sha256"], held_days, check)
        check(ancestry["training_recording_days"] == warm["ancestry"]["training_recording_days"], "Warm-start declared ancestry differs")
        check(ancestry["checkpoint"]["sha256"] == warm["ancestry"]["checkpoint"]["sha256"], "Warm-start ancestor identity differs")
        train_days.update(ancestry["training_recording_days"])
        previous_uve = torch.load(resolve(warm["path"]), map_location="cpu", weights_only=True)["adapter"]
    check(sorted(train_days) == config["training_recording_days"] and not train_days & held_days, "Full ancestry date isolation differs")
    intervals = []
    for path in (run / "training").glob("report-*-*.json"):
        report = json.loads(path.read_text()); end = report["completed_step"]; start = report["resume_start_step"]
        if end <= until: intervals.append((start, end, path, report))
    intervals.sort(key=lambda item: item[0]); cursor = 0; records = []; checkpoint_records = []; report_hashes = {}; log_hashes = {}
    for start, end, path, report in intervals:
        check(start == cursor and start < end, "Training intervals missing/overlapping")
        check(start == 0 or start in config["checkpoints"], "Resume boundary not predeclared")
        check(end in config["checkpoints"] and report["config"] == config, "Report/config/stop boundary differs")
        log_path = run / f"training/steps-{start}-{end}.jsonl"
        rows = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
        check_log(rows, ids, config, start, end, check)
        check(report["elapsed_seconds"] >= rows[-1]["elapsed_seconds"], "Report ends before logged update")
        check(report["uve_parameters"] == 474752 and report["lora_parameters"] == config["lora_estimate"]["parameters"], "Trainable parameter count differs")
        expected = [s for s in config["checkpoints"] if start < s <= end]
        check([c["step"] for c in report["checkpoints"]] == expected, "Checkpoint report coverage differs")
        checkpoint_records.extend((c, start) for c in report["checkpoints"])
        records.extend(rows); report_hashes[path.name] = digest(path); log_hashes[log_path.name] = digest(log_path); cursor = end
    check(cursor == until and len(records) == until, "Requested completed training boundary not fully available")
    for epoch in range(until // len(ids)):
        check(Counter(r["sample_id"] for r in records[epoch*len(ids):(epoch+1)*len(ids)]) == Counter(ids), "Full epoch has missing/duplicate samples")
    uve_shapes, lora_shapes = parameter_shapes(config); previous_lora = None; checked = []
    for row, start in checkpoint_records:
        step = row["step"]; path = run / f"training/checkpoint-{step}.pt"
        check(digest(path) == row["sha256"], f"Checkpoint digest mismatch: {step}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        required = {"adapter", "lora", "lora_configuration", "optimizer", "config", "model_info", "plan_sha256", "step", "epoch", "resume_start_step", "torch_rng_state", "cuda_rng_state", "python_rng_state", "numpy_rng_state", "rng_policy"}
        check(required <= state.keys(), "Checkpoint missing recoverable state")
        check(state["config"] == config and state["plan_sha256"] == digest(plan_path), "Checkpoint config/plan binding differs")
        check(state["step"] == step and state["resume_start_step"] == start and state["epoch"] == step / len(ids), "Checkpoint step/epoch/resume mismatch")
        check(state["model_info"]["learned_weights_strictly_matched"] is True, "Base loading was not strict")
        check(state["lora_configuration"] == state["lora"]["_extra_state"] == lora_contract(config), "LoRA architecture/merge contract differs")
        uve = state["adapter"]; lora = {k: v for k, v in state["lora"].items() if k != "_extra_state"}
        for weights, shapes, name in ((uve, uve_shapes, "UVE"), (lora, lora_shapes, "LoRA")):
            check(list(weights) == list(shapes), f"Unexpected {name} parameter names/order")
            for key, value in weights.items():
                check(tuple(value.shape) == shapes[key] and value.dtype == torch.float32 and value.device.type == "cpu", f"{name} shape/dtype differs: {key}")
                check(bool(torch.isfinite(value).all()), f"Nonfinite {name} weights: {key}")
        check(sum(v.numel() for v in lora.values()) == config["lora_estimate"]["parameters"], "LoRA parameter count differs")
        changed_b = [key for key, value in lora.items() if key.endswith(".B") and float(value.abs().sum()) > 0]
        check(len(changed_b) == 56, "Some LoRA targets stayed zero initialized")
        uve_delta = state_delta(uve, previous_uve) if previous_uve is not None else None
        lora_delta = state_delta(lora, previous_lora) if previous_lora is not None else None
        if uve_delta is not None: check(uve_delta > 0, "UVE weights did not change from initialization/previous checkpoint")
        if lora_delta is not None: check(lora_delta > 0, "LoRA weights did not change between checkpoints")
        opt = state["optimizer"]; groups = opt["param_groups"]; values = [*uve.values(), *lora.values()]
        check(len(groups) == 2, "Optimizer does not contain precisely two groups")
        expected_groups = [("uve", 1e-4, list(range(6))), ("attention_lora", 5e-5, list(range(6, 118)))]
        for group, (name, lr, param_ids) in zip(groups, expected_groups):
            check(group["name"] == name and group["lr"] == lr and group["params"] == param_ids, "Optimizer group identity/order/rate differs")
            check(group["weight_decay"] == .01 and tuple(group["betas"]) == (.9, .999) and group["eps"] == 1e-8, "AdamW hyperparameters differ")
        check(set(opt["state"]) == set(range(len(values))) == set(range(118)), "Missing/extra optimizer parameter states")
        for index, value in enumerate(values):
            saved = opt["state"][index]
            check(set(saved) == {"step", "exp_avg", "exp_avg_sq"} and saved["step"].item() == step, "Optimizer counter/state mismatch")
            for key in ("exp_avg", "exp_avg_sq"):
                check(saved[key].shape == value.shape and bool(torch.isfinite(saved[key]).all()), "Optimizer moments invalid")
            check(bool((saved["exp_avg_sq"] >= 0).all()), "Negative AdamW second moment")
        parameters = [torch.nn.Parameter(v.clone()) for v in values]
        restored = torch.optim.AdamW([{"params": parameters[:6], "lr": 1e-4}, {"params": parameters[6:], "lr": 5e-5}], weight_decay=.01)
        restored.load_state_dict(opt); check(len(restored.state) == 118, "CPU AdamW restore failed")
        restore_cpu_rng(state, check)
        checked.append({"step": step, "sha256": row["sha256"], "resume_start_step": start, "epoch": state["epoch"],
                        "uve_delta_L2_from_previous_or_warm_start": uve_delta, "lora_delta_L2_from_previous_checkpoint": lora_delta,
                        "nonzero_LoRA_B_targets": len(changed_b), "optimizer_states": 118, "CPU_optimizer_RNG_restore": "passed"})
        previous_uve, previous_lora = uve, lora
    return {"schema": "miniworld-lora-training-audit-v1", "status": "passed", "checks": check.count,
            "created_utc": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": time.monotonic()-started,
            "device": "cpu", "GPU_operations": False, "test_images_or_predictions_read": False,
            "command": " ".join([sys.executable, *sys.argv]), "updates": until, "training_windows": len(ids),
            "training_recording_days": len(train_days), "completed_epochs": until // len(ids), "partial_epoch_updates": until % len(ids),
            "all_update_sample_ids_and_tasks_verified": True, "warm_start_ancestry": ancestry, "checkpoints": checked,
            "loss_range": [min(r["loss"] for r in records), max(r["loss"] for r in records)],
            "gradient_norm_range": [min(r["gradient_norm"] for r in records), max(r["gradient_norm"] for r in records)],
            "source_sha256": {"plan": digest(plan_path), "manifest": digest(mp), "cache_index": digest(ip),
                "reports": report_hashes, "logs": log_hashes, "audit_code": digest(__file__),
                "audit_common": digest(ROOT / "scripts/audit_miniworld_lora_common.py")},
            "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
            "limitations": "Checks recorded execution and actual recoverable CPU state; does not rerun GPU updates, restore CUDA state on GPU, or claim predictive quality. LoRA B is compared with its exact zero initialization; A initialization RNG is not reconstructed."}


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--until-step", type=int, required=True); args = parser.parse_args(); torch.set_num_threads(2)
    output = audit(args.run, args.until_step)
    path = resolve(args.run) / f"training-audit-0-{args.until_step}.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({k: output[k] for k in ("status", "checks", "updates", "training_windows", "elapsed_seconds")}), flush=True)


if __name__ == "__main__": main()
