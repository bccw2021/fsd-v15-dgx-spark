"""CPU audit of prior adaptation, extending the frozen full LoRA state audit."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import torch
from audit_miniworld_lora_common import Checks, digest, resolve, state_delta, restore_cpu_rng
from audit_miniworld_lora_training import audit as full_training_audit
from prepare_miniworld_optimize_cache import atomic_json


def same_state(left, right, check):
    check(set(left) == set(right), "Initialization parameter set differs from parent")
    for key, value in left.items():
        check(torch.equal(value, right[key]) if isinstance(value, torch.Tensor) else value == right[key],
              "Initialization differs from parent: " + key)


def audit(run, until):
    run = resolve(run); torch.set_num_threads(2); check = Checks()
    plan_path = run / "experiment-plan.json"; config = json.loads(plan_path.read_text())["config"]
    check(config["schema"] == "miniworld-static-prior-bridge-lora-v1" and config["loss_kind"] in ("low_t", "bridge")
          and config["rho"] == .5 and config["units_per_meter"] == .01 and config["task_policy"] == "alternating", "Wrong adaptation contract")
    check(config["updates"] == 4096 and config["checkpoints"] == [1024, 2048, 4096], "Predeclared schedule changed")
    # This frozen audit reconstructs every epoch permutation; checks source/data/
    # ancestor days, checkpoint hashes, all 118 optimizer states, RNG restore,
    # parameter dimensions/finiteness and state changes across every interval.
    report = full_training_audit(run, until)
    parent = torch.load(resolve(config["warm_start"]["path"]), map_location="cpu", weights_only=True)
    initial_path = run / "training/initialization.pt"
    initial = torch.load(initial_path, map_location="cpu", weights_only=True)
    check(parent["step"] == 500 and initial["parent_step"] == 500 and initial["step"] == initial["resume_start_step"] == 0,
          "Initialization step/parent differs")
    check(initial["config"] == config and initial["plan_sha256"] == digest(plan_path), "Initialization config/hash differs")
    check(initial["optimizer"]["state"] == {}, "Changed objective retained optimizer history")
    check(initial["lora_configuration"] == parent["lora_configuration"], "Parent LoRA structure differs")
    same_state(initial["adapter"], parent["adapter"], check); same_state(initial["lora"], parent["lora"], check)
    restore_cpu_rng(initial, check)
    all_rows = []; first_checkpoint = None
    for path in sorted((run / "training").glob("report-*-*.json"), key=lambda p: int(p.stem.split("-")[1])):
        segment = json.loads(path.read_text()); start, end = segment["resume_start_step"], segment["completed_step"]
        if end > until: continue
        check(segment["initialization_sha256"] == digest(initial_path), "Training report initialization binding differs")
        log = run / f"training/steps-{start}-{end}.jsonl"
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        for row in rows:
            check(row["noise_seed"] == 17 + row["step"] and row["rho"] == .5,
                  "Local flow seed or rho differs")
        all_rows.extend(rows)
        for entry in segment["checkpoints"]:
            cp = torch.load(run / f"training/checkpoint-{entry['step']}.pt", map_location="cpu", weights_only=True)
            check(cp["parent_step"] == 500, "Checkpoint ancestry step differs")
            if first_checkpoint is None: first_checkpoint = cp
    uve_delta = state_delta(first_checkpoint["adapter"], initial["adapter"])
    lora_delta = state_delta({k:v for k,v in first_checkpoint["lora"].items() if isinstance(v,torch.Tensor)},
                             {k:v for k,v in initial["lora"].items() if isinstance(v,torch.Tensor)})
    check(uve_delta > 0 and lora_delta > 0, "Both UVE and LoRA must change from exact parent")
    sidecar = config["static_prior_cache"]; prior_binding = None
    if config["loss_kind"] == "bridge":
        prior_dir = resolve(sidecar["directory"]); prior_audit = json.loads((prior_dir / "audit.json").read_text())
        check(prior_audit["status"] == "passed" and prior_audit["training_windows"] == 1024
              and prior_audit["index_sha256"] == sidecar["index_sha256"] == digest(prior_dir / "index.json")
              and prior_audit["identity_sha256"] == sidecar["identity_sha256"], "Bridge prior audit/identity changed")
        for file, checksum in prior_audit["prior_file_sha256"].items():
            check(digest(prior_dir / file) == checksum, "Prior changed after cache audit")
        prior_binding = {"audit_sha256": digest(prior_dir / "audit.json"), **sidecar}
    else: check(sidecar is None, "Low-t consumed prior cache")
    report.update(schema="miniworld-prior-bridge-training-audit-v1", checks=report["checks"] + check.count,
        initialization_parent_exact_UVE_and_LoRA=True, initialization_optimizer_empty=True,
        initialization_sha256=digest(initial_path), parent_checkpoint_sha256=config["warm_start"]["sha256"],
        first_checkpoint_UVE_delta_L2=uve_delta, first_checkpoint_LoRA_delta_L2=lora_delta,
        flow_seed_18_plus_zero_based_step_verified=True, static_prior_audit=prior_binding,
        completed_utc=datetime.now(timezone.utc).isoformat())
    report["source_sha256"]["frozen_full_training_audit"] = digest(Path(__file__).parent / "audit_miniworld_lora_training.py")
    report["source_sha256"]["audit_code"] = digest(Path(__file__))
    sequence = [(r["step"], r["sample_id"], r["context_tasks"], r["noise_seed"]) for r in all_rows]
    import hashlib
    report["sample_task_noise_sequence_sha256"] = hashlib.sha256(json.dumps(sequence).encode()).hexdigest()
    report["limitations"] = "Checks actual saved UVE/LoRA initialization, all logged sample/task/noise seeds, recoverable optimizer and CPU RNG, CUDA RNG format, source/data hashes and ancestor dates; no GPU update replay or CUDA RNG restoration. Teacher-forced future prefix is permitted for training only. Predictive quality is reported by the separate development audit."
    atomic_json(run / f"training-audit-0-{until}.json", report)
    print({k: report[k] for k in ("status", "checks", "updates", "sample_task_noise_sequence_sha256")}, flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--run", required=True); p.add_argument("--until-step", type=int, required=True)
    args = p.parse_args(); audit(args.run, args.until_step)
