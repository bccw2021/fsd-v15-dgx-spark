"""Controlled low-time versus causal-static-prior bridge adaptation.

Both arms start from identical UVE and LoRA parameters. Optimizer history is
reset when the objective changes; subsequent same-arm resumes retain it. This
does not modify any source or checkpoint from the original-loss experiment.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import shlex
import shutil
import sys
import time

import numpy as np
import torch

from miniworld_runtime import ROOT, BASE, setup, environment, sha256, load_model
from miniworld_conditioned import inject_uve_conditioner
from miniworld_lora import inject_attention_lora
from miniworld_motion_condition import condition_for_motion
from miniworld_prior_bridge_training import prior_bridge_flow_loss
from prepare_miniworld_static_prior_cache import static_prior_inventory, load_static_prior
from prepare_miniworld_optimize_cache import atomic_torch_save
from train_miniworld_matched import data_access, atomic_json
from train_miniworld_lora import (SOURCES as ORIGINAL_SOURCES, build_config as original_config,
    checkpoint_training_info, capture_rng, restore_rng, optimizer_for, verify_trainable_set,
    verify_resume, validate_schedule)
from run_miniworld_expanded import sample_order

SOURCES = tuple(dict.fromkeys((*ORIGINAL_SOURCES,
    "scripts/train_miniworld_prior_bridge.py", "scripts/miniworld_prior_bridge_training.py",
    "scripts/prepare_miniworld_static_prior_cache.py", "scripts/miniworld_causal_warm_start.py",
    "scripts/miniworld_sequential_fast.py", "source/MiniWorld/miniworld/vae/codec.py",
    "source/MiniWorld/miniworld/vae/wan22_vae.py")))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--data-run", type=Path, required=True)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--mode", choices=("low_t", "bridge"), required=True)
    p.add_argument("--prior-cache", type=Path)
    p.add_argument("--updates", type=int, default=4096)
    p.add_argument("--checkpoints", nargs="+", type=int, default=[1024, 2048, 4096])
    p.add_argument("--until-step", type=int, default=1024)
    p.add_argument("--resume", type=Path)
    return p


def initialize_both(uve, lora, state):
    if state["lora_configuration"] != lora.configuration() or state["lora"]["_extra_state"] != lora.configuration():
        raise ValueError("Parent UVE+LoRA configuration differs")
    uve.load_state_dict(state["adapter"], strict=True)
    lora.load_state_dict(state["lora"], strict=True)


def config_for(args, inv):
    parent = torch.load(args.parent, map_location="cpu", weights_only=True)
    if parent["config"]["lora_rank"] != 8 or parent["config"]["lora_alpha"] != 8.:
        raise ValueError("Fixed A/B experiment requires rank8 alpha8 parent")
    if parent["config"]["schema"] != "matched-prefix-uve-attention-lora-v1":
        raise ValueError("Start this A/B comparison from the original LoRA family")
    if (parent["config"]["loss_kind"] != "original" or parent["step"] != 500
            or parent["plan_sha256"] != sha256(args.parent.parent.parent / "experiment-plan.json")):
        raise ValueError("Fixed parent is the audited original-loss step500 candidate")
    inherited_args = argparse.Namespace(data_run=args.data_run, warm_start=args.parent,
        updates=args.updates, checkpoints=args.checkpoints, rank=8, alpha=8.,
        scale=.01, loss_kind="matched", task_policy="alternating")
    config, ids = original_config(inherited_args, inv)
    if len(ids) != 1024:
        raise ValueError("The fixed A/B comparison requires all 1024 training windows")
    if (args.mode == "bridge") != (args.prior_cache is not None):
        raise ValueError("Only bridge mode requires a static-prior cache")
    prior_inv = static_prior_inventory(args.prior_cache, inv, ids) if args.mode == "bridge" else None
    config.update(schema="miniworld-static-prior-bridge-lora-v1", loss_kind=args.mode,
        code_sha256={name: sha256(ROOT / name) for name in SOURCES},
        rho=.5, task_policy="alternating", units_per_meter=.01,
        loss="FP32 MSE on the active future latent only; teacher-forced clean prefix for task1",
        flow=("t=.5*s; z=(1-t)*Y+t*eps; target=Y-eps" if args.mode == "low_t" else
              "Q=.5*P+.5*eps; z=(1-s)*Y+s*Q; t=.5*s; target=(Y-Q)/.5"),
        time_distribution="s=shift(sigmoid(N(0,1)),2.667); same local-generator draws in both arms",
        training_tasks="step%2; independent observed seed; task1 clean label prefix used only for training",
        static_prior_cache=({"directory": str(args.prior_cache.resolve()),
            "index_sha256": prior_inv["index_sha256"], "identity_sha256": prior_inv["identity_sha256"]}
            if prior_inv is not None else None))
    config["warm_start"].update(optimizer="reset for new objective", parameters="UVE adapter AND attention LoRA",
        parent_lora_configuration=parent["lora_configuration"])
    return config, ids, parent, prior_inv


def snapshot_sources(run, config):
    destination = run / "provenance/source-snapshot"
    for name, digest in config["code_sha256"].items():
        source = ROOT / name; target = destination / name
        if sha256(source) != digest:
            raise ValueError("Source changed before training snapshot")
        if target.exists():
            if sha256(target) != digest:
                raise ValueError("Existing immutable source snapshot differs")
        else:
            target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source, target)


def main():
    args = parser().parse_args(); setup()
    validate_schedule(args.updates, args.checkpoints, args.until_step)
    inv, get = data_access(args.data_run, "optimize")
    config, ids, parent, prior_inv = config_for(args, inv)
    parent_step = parent["step"]
    args.run.mkdir(parents=True, exist_ok=True); plan = args.run / "experiment-plan.json"
    if plan.exists():
        if not args.resume or json.loads(plan.read_text())["config"] != config:
            raise ValueError("Existing experiment requires an identical explicit resume")
    else:
        if args.resume:
            raise ValueError("Resume requires the original immutable plan")
        atomic_json(plan, {"config": config, "created_utc": datetime.now(timezone.utc).isoformat(),
            "command": shlex.join([sys.executable, *sys.argv]),
            "inference_contract": "8 steps, CFG1, FP32 decoder, causal current-frame prior, rho=.5; test remains sealed"})
    snapshot_sources(args.run, config)
    torch.manual_seed(17); np.random.seed(17); random.seed(17)
    model, model_info = load_model(3, 256, 448, checkpointing=True)
    uve = inject_uve_conditioner(model); lora = inject_attention_lora(model, rank=8, alpha=8.)
    parameters = verify_trainable_set(model.net, uve, lora); optimizer = optimizer_for(uve, lora)
    start = 0; out = args.run / "training"; out.mkdir(exist_ok=True)

    def state_at(step):
        return {"adapter": uve.state_dict(), "lora": lora.state_dict(),
            "lora_configuration": lora.configuration(), "optimizer": optimizer.state_dict(),
            "config": config, "model_info": model_info, "plan_sha256": sha256(plan),
            "step": step, "epoch": step / len(ids), "resume_start_step": start,
            "parent_step": parent_step, "rng_policy": "Same sample/flow seeds in A/B plus saved optimizer and all RNG state",
            **capture_rng()}

    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        verify_resume(state, config, sha256(plan), lora.configuration())
        initialize_both(uve, lora, state); optimizer.load_state_dict(state["optimizer"])
        start = state["step"]; restore_rng(state)
    else:
        initialize_both(uve, lora, parent)
        init_path = out / "initialization.pt"
        if init_path.exists():
            raise FileExistsError("Initialization evidence already exists")
        atomic_torch_save(init_path, state_at(0))
    until = validate_schedule(args.updates, args.checkpoints, args.until_step, start)
    log_path = out / f"steps-{start}-{until}.jsonl"
    if log_path.exists() or any((out / f"checkpoint-{s}.pt").exists() for s in args.checkpoints if start < s <= until):
        raise FileExistsError("Training interval already exists")
    del parent
    model.net.train(); torch.cuda.synchronize(); started = time.perf_counter(); torch.cuda.reset_peak_memory_stats()
    with log_path.open("x") as log:
        for step in range(start, until):
            sid = sample_order(ids, step, 17); sample = get(sid)
            if sample["partition"] != "train":
                raise ValueError("Nontraining sample reached optimizer")
            prior = load_static_prior(args.prior_cache, prior_inv, sid) if prior_inv is not None else None
            condition, _ = condition_for_motion(sample, rollout_frames=3, units_per_meter=.01)
            optimizer.zero_grad(set_to_none=True)
            loss = prior_bridge_flow_loss(model.net, sample, condition, 18 + step, step=step,
                mode=args.mode, static_prior=prior, rho=.5, timestep_shift=model.timestep_shift)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite controlled adaptation loss")
            loss.backward(); norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            optimizer.step()
            row = {"step": step + 1, "sample_id": sid, "context_tasks": [step % 2],
                "loss_kind": args.mode, "rho": .5, "noise_seed": 18 + step,
                "loss": float(loss.detach()), "gradient_norm": float(norm),
                "elapsed_seconds": time.perf_counter() - started}
            log.write(json.dumps(row) + "\n"); log.flush()
            if step == start or (step + 1) % 25 == 0:
                status = {"stage": "training", "completed": step + 1, "total": args.updates,
                    "resume_start_step": start, "last": row}
                atomic_json(args.run / "progress.json", status); print(json.dumps(status), flush=True)
            if step + 1 in args.checkpoints:
                atomic_torch_save(out / f"checkpoint-{step + 1}.pt", state_at(step + 1))
    torch.cuda.synchronize()
    atomic_json(out / f"report-{start}-{until}.json", {"config": config, "environment": environment(),
        "completed_step": until, "resume_start_step": start, "elapsed_seconds": time.perf_counter() - started,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "uve_parameters": sum(p.numel() for p in uve.parameters()), "lora_parameters": lora.parameter_count(),
        "initialization_sha256": sha256(out / "initialization.pt"),
        "checkpoints": [{"step": s, "sha256": sha256(out / f"checkpoint-{s}.pt")}
            for s in args.checkpoints if start < s <= until]})
    atomic_json(args.run / "progress.json", {"stage": "training_complete" if until == args.updates else "checkpoint_ready",
        "completed": until, "total": args.updates})


if __name__ == "__main__":
    main()
