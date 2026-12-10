"""Resumable UVE plus attention-LoRA training on the frozen optimization split."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import shlex
import sys
import time
import numpy as np
import torch

from miniworld_runtime import ROOT, BASE, setup, environment, sha256, load_model
from miniworld_causal_training import matched_flow_loss
from miniworld_motion_condition import condition_for_motion
from miniworld_conditioned import inject_uve_conditioner
from miniworld_lora import inject_attention_lora, attention_lora_parameter_estimate
from train_miniworld_matched import data_access, atomic_json
from prepare_miniworld_optimize_cache import atomic_torch_save
from run_miniworld_expanded import sample_order
from run_miniworld_single import flow_loss

SOURCES = (
    "scripts/train_miniworld_lora.py", "scripts/train_miniworld_matched.py",
    "scripts/miniworld_lora.py", "scripts/miniworld_causal_training.py",
    "scripts/miniworld_conditioned.py", "scripts/miniworld_motion_condition.py",
    "scripts/miniworld_experiment_condition.py", "scripts/miniworld_runtime.py",
    "scripts/run_miniworld_expanded.py", "scripts/run_miniworld_single.py", "scripts/prepare_miniworld_optimize_cache.py",
    "source/MiniWorld/miniworld/miniworld.py", "source/MiniWorld/miniworld/denoiser.py",
    "source/MiniWorld/miniworld/conditioning/poses.py", "source/MiniWorld/miniworld/conditioning/actions.py",
)


def validate_schedule(updates, checkpoints, until_step=None, start_step=0):
    if updates <= 0 or not checkpoints or sorted(set(checkpoints)) != list(checkpoints) or checkpoints[0] <= 0 or checkpoints[-1] != updates:
        raise ValueError("Checkpoints must increase from positive values to total updates")
    until = updates if until_step is None else until_step
    if until not in checkpoints or start_step < 0 or start_step >= until or (start_step and start_step not in checkpoints):
        raise ValueError("Resume/stop only at a predeclared checkpoint with work remaining")
    return until


def verify_code(config):
    for name, digest in config["code_sha256"].items():
        if sha256(ROOT / name) != digest:
            raise ValueError("Checkpoint source changed: " + name)


def checkpoint_training_info(path, expected_base=None, seen=None):
    """Validate inherited training dates, including recursively warm-started UVE.

    Legacy checkpoints infer the data directory from their run when data_run is
    absent. Only matching manifest hashes are accepted; date claims are derived
    from the manifest rather than trusted from checkpoint metadata.
    """
    path = Path(path).resolve(); seen = set() if seen is None else set(seen)
    if str(path) in seen or len(seen) >= 16: raise ValueError("Cyclic/deep warm-start chain")
    seen.add(str(path)); state = torch.load(path, map_location="cpu", weights_only=True); config = state["config"]
    if expected_base is not None and config["base_sha256"] != expected_base:
        raise ValueError("Warm-start/candidate base weight mismatch")
    verify_code(config)
    data_run = Path(config["data_run"]) if "data_run" in config else path.parent.parent
    candidates = [data_run / "data/manifest.json", data_run / "data-complete/manifest.json"]
    manifest_path = next((p for p in candidates if p.exists() and sha256(p) == config["manifest_sha256"]), None)
    if manifest_path is None: raise ValueError("Checkpoint training manifest changed or is missing")
    cache_path = data_run / "cache/index.json"
    if sha256(cache_path) != config["cache_index_sha256"]:
        raise ValueError("Checkpoint training cache index changed")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "complete": raise ValueError("Incomplete inherited training data")
    days = {row["recording_day"] for row in manifest["samples"] if row["eval_partition"] == "train"}
    if not days: raise ValueError("Checkpoint has no documented training dates")
    ancestors = []
    warm = config.get("warm_start")
    if warm:
        parent = Path(warm["path"])
        if sha256(parent) != warm["sha256"]: raise ValueError("Warm-start ancestor content changed")
        inherited = checkpoint_training_info(parent, config["base_sha256"], seen)
        days.update(inherited["training_recording_days"])
        ancestors = [inherited["checkpoint"], *inherited["ancestors"]]
    if "training_recording_days" in config and sorted(days) != config["training_recording_days"]:
        raise ValueError("Checkpoint training-date claim disagrees with its data ancestry")
    return {"checkpoint": {"path": str(path), "sha256": sha256(path), "step": state["step"]},
            "training_recording_days": sorted(days), "ancestors": ancestors}


def assert_days_disjoint(training_days, development_days):
    if set(training_days) & set(development_days):
        raise ValueError("Training/warm-start dates overlap held-out development/test dates")


def capture_rng():
    name, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return {"torch_rng_state": torch.get_rng_state(), "cuda_rng_state": torch.cuda.get_rng_state(),
            "python_rng_state": random.getstate(), "numpy_rng_state": {"name": name, "keys": keys.tolist(),
                "position": position, "has_gauss": has_gauss, "cached_gaussian": cached_gaussian}}


def restore_rng(state):
    torch.set_rng_state(state["torch_rng_state"]); torch.cuda.set_rng_state(state["cuda_rng_state"])
    random.setstate(state["python_rng_state"])
    value = state["numpy_rng_state"]
    np.random.set_state((value["name"], np.asarray(value["keys"], dtype=np.uint32), value["position"],
                         value["has_gauss"], value["cached_gaussian"]))


def optimizer_for(uve, lora):
    return torch.optim.AdamW([{"params": list(uve.parameters()), "lr": 1e-4, "name": "uve"},
                              {"params": list(lora.parameters()), "lr": 5e-5, "name": "attention_lora"}],
                             weight_decay=.01)


def verify_trainable_set(net, uve, lora):
    expected = {id(p) for p in [*uve.parameters(), *lora.parameters()]}
    actual = {id(p) for p in net.parameters() if p.requires_grad}
    if actual != expected: raise ValueError("Trainable parameters differ from UVE and LoRA only")
    if lora.merged: raise ValueError("Training requires unmerged LoRA")
    return [*uve.parameters(), *lora.parameters()]


def verify_resume(state, config, plan_hash, lora_config):
    if state["config"] != config or state["plan_sha256"] != plan_hash:
        raise ValueError("Resume data/code/config/plan differs")
    if state["lora_configuration"] != lora_config or state["lora"]["_extra_state"] != lora_config:
        raise ValueError("Resume LoRA configuration differs")


def backward_objective(net, sample, condition, step, *, loss_kind, task_policy, timestep_shift):
    """Backpropagate each weighted task immediately, retaining at most one graph.

    Original loss retains its original joint two-latent objective; task_policy
    has no mathematical effect on that branch and is still recorded explicitly.
    Returned loss is detached and must not be backpropagated a second time.
    """
    if loss_kind not in ("matched", "original") or task_policy not in ("alternating", "both"):
        raise ValueError("Invalid loss/task policy")
    tasks = ([None] if loss_kind == "original" else [0, 1] if task_policy == "both" else [step % 2])
    weight = 1. / len(tasks); total = None
    for task in tasks:
        if task is None:
            loss = flow_loss(net, sample, condition, 18 + step, timestep_shift=timestep_shift)
        else:
            loss = matched_flow_loss(net, sample, condition, 18 + step, context_task=task, timestep_shift=timestep_shift)
        if not torch.isfinite(loss): raise RuntimeError("Nonfinite training loss")
        weighted = loss * weight
        weighted.backward()
        detached = weighted.detach()
        total = detached if total is None else total + detached
        del weighted, loss
    return total, (["original_joint"] if loss_kind == "original" else tasks)


def build_config(args, inv):
    ids = sorted(sid for sid, row in inv["data_rows"].items() if row["eval_partition"] == "train")
    if not ids: raise ValueError("Empty training split")
    base_hash = sha256(BASE)
    inherited = checkpoint_training_info(args.warm_start, base_hash) if args.warm_start else None
    days = {inv["data_rows"][sid]["recording_day"] for sid in ids}
    if inherited: days.update(inherited["training_recording_days"])
    held_out_days = {r["recording_day"] for r in inv["data_rows"].values() if r["eval_partition"] in ("dev", "test")}
    assert_days_disjoint(days, held_out_days)
    config = {"schema": "matched-prefix-uve-attention-lora-v1", "data_run": str(args.data_run.resolve()),
        "data_kind": "optimize", "manifest_sha256": inv["manifest_sha256"], "cache_index_sha256": inv["cache_index_sha256"],
        "code_sha256": {name: sha256(ROOT / name) for name in SOURCES}, "base_sha256": base_hash,
        "seed": 17, "updates": args.updates, "checkpoints": args.checkpoints, "windows": len(ids),
        "training_recording_days": sorted(days), "current_training_recording_days": sorted({inv["data_rows"][sid]["recording_day"] for sid in ids}),
        "excluded_development_and_test_recording_days": sorted(held_out_days),
        "optimizer": "AdamW", "parameter_groups": {"uve": {"lr": 1e-4}, "attention_lora": {"lr": 5e-5}},
        "weight_decay": .01, "batch_size": 1, "gradient_clip": 1., "adapter_bottleneck": 64,
        "lora_rank": args.rank, "lora_alpha": args.alpha, "lora_targets": "qkv and proj in every existing attention block",
        "lora_merged": False, "lora_estimate": attention_lora_parameter_estimate(rank=args.rank),
        "units_per_meter": args.scale, "trainable": "UVE adapter and attention LoRA only; original weights frozen",
        "loss_kind": args.loss_kind, "task_policy": args.task_policy,
        "loss": ("Original independent-noise chunk flow loss; both future latents jointly scored; task_policy is inapplicable"
                 if args.loss_kind == "original" else "Clean-prefix current-latent loss; teacher-forced first future latent only in training task1; both tasks each weight0.5 with separate backward, or alternating step%2 as explicitly configured"),
        "flow": "clean-noise velocity, independent per-step seed18+step, logit-normal shifted2.667",
        "warm_start": ({"path": str(args.warm_start.resolve()), "sha256": sha256(args.warm_start),
                        "optimizer": "reset; UVE weights only initialization", "ancestry": inherited} if args.warm_start else None)}
    return config, ids


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--data-run", type=Path, required=True)
    p.add_argument("--data-kind", choices=("optimize",), default="optimize")
    p.add_argument("--warm-start", type=Path)
    p.add_argument("--updates", type=int, default=4000)
    p.add_argument("--checkpoints", type=int, nargs="+", default=[500, 1000, 2000, 4000])
    p.add_argument("--until-step", type=int)
    p.add_argument("--resume", type=Path)
    p.add_argument("--rank", type=int, choices=(8, 16), default=8)
    p.add_argument("--alpha", type=float, default=8.)
    p.add_argument("--scale", type=float, choices=(0., .01), default=.01)
    p.add_argument("--loss-kind", choices=("matched", "original"), default="matched")
    p.add_argument("--task-policy", choices=("alternating", "both"), default="both")
    return p


def main():
    args = parser().parse_args(); setup()
    validate_schedule(args.updates, args.checkpoints, args.until_step)
    if not np.isfinite(args.alpha) or args.alpha <= 0: raise ValueError("Positive finite LoRA alpha required")
    plan = args.run / "experiment-plan.json"
    if args.resume and args.warm_start is None and plan.exists():
        old_warm = json.loads(plan.read_text())["config"].get("warm_start")
        if old_warm: args.warm_start = Path(old_warm["path"])
    inv, get = data_access(args.data_run, "optimize"); config, ids = build_config(args, inv)
    args.run.mkdir(parents=True, exist_ok=True)
    if plan.exists():
        if json.loads(plan.read_text())["config"] != config: raise ValueError("Immutable LoRA plan differs")
    else:
        if args.resume: raise ValueError("Resume requires the original experiment plan")
        atomic_json(plan, {"config": config, "created_utc": datetime.now(timezone.utc).isoformat(),
            "command": shlex.join([sys.executable, *sys.argv]), "quality_gate": "Dev selection is tuning only; keep independent test sealed until the complete candidate is frozen"})
    torch.manual_seed(17); np.random.seed(17); random.seed(17)
    model, model_info = load_model(3, 256, 448, checkpointing=True)
    uve = inject_uve_conditioner(model); lora = inject_attention_lora(model, rank=args.rank, alpha=args.alpha)
    parameters = verify_trainable_set(model.net, uve, lora); optimizer = optimizer_for(uve, lora)
    start = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        verify_resume(state, config, sha256(plan), lora.configuration())
        uve.load_state_dict(state["adapter"], strict=True); lora.load_state_dict(state["lora"], strict=True)
        optimizer.load_state_dict(state["optimizer"]); start = state["step"]; restore_rng(state)
    elif args.warm_start:
        state = torch.load(args.warm_start, map_location="cpu", weights_only=True)
        uve.load_state_dict(state["adapter"], strict=True)
    until = validate_schedule(args.updates, args.checkpoints, args.until_step, start)
    out = args.run / "training"; out.mkdir(exist_ok=True)
    log_path = out / f"steps-{start}-{until}.jsonl"
    if log_path.exists() or any((out / f"checkpoint-{s}.pt").exists() for s in args.checkpoints if start < s <= until):
        raise FileExistsError("Training interval already exists")
    model.net.train(); torch.cuda.synchronize(); started = time.perf_counter(); torch.cuda.reset_peak_memory_stats()
    with log_path.open("x") as log:
        for step in range(start, until):
            sid = sample_order(ids, step, 17); sample = get(sid)
            if sample["partition"] != "train": raise ValueError("Nontraining sample entered optimizer")
            condition, _ = condition_for_motion(sample, rollout_frames=3, units_per_meter=args.scale)
            optimizer.zero_grad(set_to_none=True)
            loss, tasks = backward_objective(model.net, sample, condition, step, loss_kind=args.loss_kind,
                                             task_policy=args.task_policy, timestep_shift=model.timestep_shift)
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True); optimizer.step()
            row = {"step": step + 1, "sample_id": sid, "context_tasks": tasks, "loss_kind": args.loss_kind, "loss": float(loss),
                   "gradient_norm": float(norm), "elapsed_seconds": time.perf_counter() - started}
            log.write(json.dumps(row) + "\n"); log.flush()
            if step == start or (step + 1) % 25 == 0:
                status = {"stage": "training", "completed": step + 1, "total": args.updates, "resume_start_step": start, "last": row}
                atomic_json(args.run / "progress.json", status); print(json.dumps(status), flush=True)
            if step + 1 in args.checkpoints:
                state = {"adapter": uve.state_dict(), "lora": lora.state_dict(), "lora_configuration": lora.configuration(),
                         "optimizer": optimizer.state_dict(), "config": config, "model_info": model_info,
                         "plan_sha256": sha256(plan), "step": step + 1, "epoch": (step + 1) / len(ids),
                         "resume_start_step": start, "rng_policy": "Explicit sample/flow seeds plus Python/NumPy/Torch CPU/CUDA state", **capture_rng()}
                atomic_torch_save(out / f"checkpoint-{step + 1}.pt", state)
    torch.cuda.synchronize()
    atomic_json(out / f"report-{start}-{until}.json", {"config": config, "environment": environment(), "completed_step": until,
        "resume_start_step": start, "elapsed_seconds": time.perf_counter() - started,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(), "uve_parameters": sum(p.numel() for p in uve.parameters()),
        "lora_parameters": lora.parameter_count(), "checkpoints": [{"step": s, "sha256": sha256(out / f"checkpoint-{s}.pt")}
            for s in args.checkpoints if start < s <= until]})
    atomic_json(args.run / "progress.json", {"stage": "training_complete" if until == args.updates else "checkpoint_ready", "completed": until, "total": args.updates})


if __name__ == "__main__": main()
