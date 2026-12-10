"""Fixed tenfold image supervision in a data-dependent development experiment.

The control is the original bridge arm resumed from step1024. This branch
inherits exactly the same trainable weights, Adam state and random state, then
uses the same global sample/noise/task schedule. Only its loss changes. RGB
future labels are used solely for supervised loss, never condition construction.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import shlex
import sys
import time

import numpy as np
import torch

from miniworld_runtime import ROOT, BASE, VAE, setup, environment, sha256, load_model
from miniworld_conditioned import inject_uve_conditioner
from miniworld_lora import inject_attention_lora
from miniworld_motion_condition import condition_for_motion
from miniworld_image_auxiliary_training import bridge_image_flow_loss
from prepare_miniworld_static_prior_cache import static_prior_inventory, load_static_prior
from prepare_miniworld_optimize_cache import atomic_torch_save
from train_miniworld_matched import data_access, atomic_json
from train_miniworld_prior_bridge import SOURCES as BRIDGE_SOURCES, initialize_both, snapshot_sources
from train_miniworld_lora import (capture_rng, restore_rng, optimizer_for,
    verify_trainable_set, verify_resume, validate_schedule)
from evaluate_miniworld_lora import validate_candidate
from measure_miniworld_perceptual import load_metric
from run_miniworld_expanded import sample_order


RGB_WEIGHT = .5
PERCEPTUAL_WEIGHT = 1.0
LOSS_KIND = "image_strong"


SOURCES = tuple(dict.fromkeys((*BRIDGE_SOURCES,
    "scripts/train_miniworld_image_strong.py", "scripts/miniworld_image_auxiliary_training.py",
    "scripts/evaluate_miniworld_lora.py", "scripts/measure_miniworld_perceptual.py")))



def weight_decision(data_run):
    """Bind the already-viewed development/gradient evidence, never preregistration."""
    root = Path(data_run).resolve()
    path = root / "image-supervision-decision-2048.json"
    value = json.loads(path.read_text())
    choice = value["next_experiment"]
    if (value["schema"], value["status"], value["test_evaluated"], value["overall_passed"],
            choice["run"], choice["rgb_weight"], choice["perceptual_weight"], choice["flow_weight"],
            choice["global_update_interval"]) != (
            "miniworld-image-supervision-decision-v1", "continue_optimization", False, False,
            "image-strong", RGB_WEIGHT, PERCEPTUAL_WEIGHT, 1.0, [1024, 2048]):
        raise ValueError("Fixed strong-image decision contract differs")
    if "not preregistered" not in choice["selection"]:
        raise ValueError("Must disclose data-dependent development selection")
    for relative, digest in value["evidence"].items():
        evidence = (root / relative).resolve()
        if not evidence.is_relative_to(root) or sha256(evidence) != digest:
            raise ValueError("Weight-choice evidence changed: " + relative)
    return {"path": str(path), "sha256": sha256(path), "selection": choice["selection"],
        "classification": "data-dependent development experiment; not preregistered",
        "flow_weight": 1.0, "rgb_weight": RGB_WEIGHT, "perceptual_weight": PERCEPTUAL_WEIGHT,
        "global_update_interval": [1024, 2048], "evidence_sha256": value["evidence"]}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--data-run", type=Path, required=True)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--prior-cache", type=Path, required=True)
    p.add_argument("--until-step", type=int, choices=(2048,), default=2048)
    p.add_argument("--resume", type=Path)
    p.add_argument("--metadata-only", action="store_true")
    return p


def validate_parent(parent):
    c = parent["config"]
    if (parent["step"], c["schema"], c["loss_kind"], c["rho"], c["seed"],
            c["windows"], c["lora_rank"], c["lora_alpha"], c["units_per_meter"], c["task_policy"]) != (
            1024, "miniworld-static-prior-bridge-lora-v1", "bridge", .5, 17,
            1024, 8, 8., .01, "alternating"):
        raise ValueError("Auxiliary study must inherit the fixed bridge1024 parent")
    if c["updates"] != 4096 or c["checkpoints"] != [1024, 2048, 4096]:
        raise ValueError("Parent has a different control schedule")
    moments = parent["optimizer"]["state"]
    if not moments or any(int(v["step"]) != 1024 for v in moments.values()):
        raise ValueError("Parent must retain complete step1024 Adam history")


def config_for(args, inv, metric_identity):
    parent = torch.load(args.parent, map_location="cpu", weights_only=True)
    validate_parent(parent)
    held_out_days = {row["recording_day"] for row in inv["data_rows"].values()
                     if row["eval_partition"] in ("dev", "test")}
    candidate = validate_candidate(args.parent, 1024, args.parent.parent.parent,
                                   inv, held_out_days, sha256(BASE))
    ids = sorted(sid for sid, row in inv["data_rows"].items() if row["eval_partition"] == "train")
    if len(ids) != 1024:
        raise ValueError("Require the original 1024 training windows")
    prior_inv = static_prior_inventory(args.prior_cache, inv, ids)
    expected_prior = {"directory": str(args.prior_cache.resolve()),
        "index_sha256": prior_inv["index_sha256"], "identity_sha256": prior_inv["identity_sha256"]}
    if parent["config"]["static_prior_cache"] != expected_prior:
        raise ValueError("Auxiliary and control must read the identical static priors")
    config = copy.deepcopy(parent["config"])
    config.update(schema="miniworld-bridge-image-strong-v1", loss_kind="image_strong",
        checkpoints=[1024, 2048, 4096], code_sha256={name: sha256(ROOT / name) for name in SOURCES},
        loss="Original bridge flow MSE + .5 multiscale RGB Charbonnier + 1.0 LPIPS-Squeeze",
        auxiliary={"rgb_weight": RGB_WEIGHT, "perceptual_weight": PERCEPTUAL_WEIGHT,
            "frames": "Only four raw frames decoded from the active future latent; slot1 RGB1..4, slot2 RGB5..8",
            "clean_estimate": "x_hat = x_t + rho*s*predicted_v_t",
            "prefix": "Observed seed and teacher-forced past label latent under no_grad; no future label enters model condition",
            "decoder": "Frozen original FP32 Wan weights/scale and FP32 differentiable decoding; autocast disabled",
            "vae_sha256": sha256(VAE), "perceptual": metric_identity,
            "evaluation_note": "Training uses the LPIPS-Squeeze backbone also used in evaluation; dev remains for selection and sealed test is untouched"},
        warm_start={"path": str(args.parent.resolve()), "sha256": candidate["sha256"],
            "training_provenance": candidate["training_provenance"],
            "parameters": "UVE adapter AND attention LoRA", "optimizer": "inherit step1024 Adam exactly, paired with flow-only continuation",
            "rng": "restore parent's Python/NumPy/Torch CPU/CUDA states after all model initialization",
            "parent_lora_configuration": parent["lora_configuration"]},
        continuation_global_step=1024, experiment_selection=weight_decision(args.data_run))
    return config, ids, parent, prior_inv


def inherit_parent(uve, lora, optimizer, parent):
    initialize_both(uve, lora, parent)
    optimizer.load_state_dict(parent["optimizer"])
    restore_rng(parent)


def main():
    args = parser().parse_args()
    # The metric is constructed on CPU; metadata-only mode never initializes CUDA.
    metric, metric_identity = load_metric(ROOT / ".deps/miniworld")
    metric_identity = {**metric_identity, "device": "cuda", "training_compute": "FP32 forward with gradients to input only"}
    inv, get = data_access(args.data_run, "optimize")
    config, ids, parent, prior_inv = config_for(args, inv, metric_identity)
    if args.metadata_only:
        print(json.dumps({"status": "passed", "training_windows": len(ids), "parent_step": parent["step"],
            "parent_sha256": config["warm_start"]["sha256"], "cuda_initialized": torch.cuda.is_initialized(),
            "optimizer_policy": config["warm_start"]["optimizer"]}), flush=True)
        return
    setup()
    args.run.mkdir(parents=True, exist_ok=True)
    plan = args.run / "experiment-plan.json"
    if plan.exists():
        if not args.resume or json.loads(plan.read_text())["config"] != config:
            raise ValueError("Existing auxiliary plan requires an identical explicit resume")
    else:
        if args.resume: raise ValueError("Resume requires the original auxiliary plan")
        atomic_json(plan, {"config": config, "created_utc": datetime.now(timezone.utc).isoformat(),
            "command": shlex.join([sys.executable, *sys.argv]),
            "control": "Original bridge1024 resumed to the same global step without auxiliary losses",
            "inference_contract": "Unchanged rho=.5 warm start,8 steps,CFG1,FP32 decoder; no extra inference model"})
    snapshot_sources(args.run, config)
    torch.manual_seed(17); np.random.seed(17); random.seed(17)
    model, model_info = load_model(3, 256, 448, checkpointing=True)
    uve = inject_uve_conditioner(model); lora = inject_attention_lora(model, rank=8, alpha=8.)
    parameters = verify_trainable_set(model.net, uve, lora)
    optimizer = optimizer_for(uve, lora)
    from miniworld.vae.wan22_vae import Wan2_2_VAE
    vae = Wan2_2_VAE(vae_pth=str(VAE), dtype=torch.float32, device="cuda")
    vae.model.eval().requires_grad_(False)
    metric.to("cuda").eval().requires_grad_(False)
    if any(p.requires_grad for p in (*vae.model.parameters(), *metric.parameters())):
        raise RuntimeError("Auxiliary decoder and perceptual model must remain frozen")
    out = args.run / "training"; out.mkdir(exist_ok=True)
    start = 1024

    def state_at(step):
        return {"adapter": uve.state_dict(), "lora": lora.state_dict(),
            "lora_configuration": lora.configuration(), "optimizer": optimizer.state_dict(),
            "config": config, "model_info": model_info, "plan_sha256": sha256(plan),
            "step": step, "epoch": step / len(ids), "resume_start_step": start,
            "parent_step": 1024, "rng_policy": "Same global step/sample/noise/task as flow-only continuation; restored parent Adam/RNG",
            **capture_rng()}

    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        verify_resume(state, config, sha256(plan), lora.configuration())
        inherit_parent(uve, lora, optimizer, state); start = state["step"]
    else:
        inherit_parent(uve, lora, optimizer, parent)
        init_path = out / "initialization.pt"
        if init_path.exists(): raise FileExistsError("Initialization evidence already exists")
        atomic_torch_save(init_path, state_at(start))
    until = validate_schedule(config["updates"], config["checkpoints"], args.until_step, start)
    log_path = out / f"steps-{start}-{until}.jsonl"
    if log_path.exists() or any((out / f"checkpoint-{s}.pt").exists() for s in config["checkpoints"] if start < s <= until):
        raise FileExistsError("Training interval already exists")
    del parent
    model.net.train(); torch.cuda.synchronize(); started = time.perf_counter(); torch.cuda.reset_peak_memory_stats()
    with log_path.open("x") as log:
        for step in range(start, until):
            sid = sample_order(ids, step, 17); sample = get(sid)
            if sample["partition"] != "train": raise ValueError("Nontraining data reached auxiliary optimizer")
            prior = load_static_prior(args.prior_cache, prior_inv, sid)
            condition, _ = condition_for_motion(sample, rollout_frames=3, units_per_meter=.01)
            optimizer.zero_grad(set_to_none=True)
            loss, diagnostics = bridge_image_flow_loss(model.net, sample, condition, 18 + step,
                step=step, static_prior=prior, vae=vae, perceptual=metric, rho=.5,
                timestep_shift=model.timestep_shift, rgb_weight=RGB_WEIGHT, perceptual_weight=PERCEPTUAL_WEIGHT)
            if not torch.isfinite(loss): raise RuntimeError("Nonfinite image auxiliary loss")
            loss.backward(); norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            optimizer.step()
            row = {**diagnostics, "step": step + 1, "sample_id": sid, "context_tasks": [step % 2],
                "loss_kind": "image_strong", "rho": .5, "noise_seed": 18 + step,
                "loss": float(loss.detach()), "gradient_norm": float(norm),
                "elapsed_seconds": time.perf_counter() - started}
            log.write(json.dumps(row) + "\n"); log.flush()
            if step == start or (step + 1) % 25 == 0:
                status = {"stage": "training", "completed": step + 1, "total": config["updates"],
                    "resume_start_step": start, "last": row}
                atomic_json(args.run / "progress.json", status); print(json.dumps(status), flush=True)
            if step + 1 in config["checkpoints"]:
                atomic_torch_save(out / f"checkpoint-{step + 1}.pt", state_at(step + 1))
    torch.cuda.synchronize()
    atomic_json(out / f"report-{start}-{until}.json", {"config": config, "environment": environment(),
        "completed_step": until, "resume_start_step": start, "elapsed_seconds": time.perf_counter() - started,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "uve_parameters": sum(p.numel() for p in uve.parameters()), "lora_parameters": lora.parameter_count(),
        "initialization_sha256": sha256(out / "initialization.pt"),
        "checkpoints": [{"step": s, "sha256": sha256(out / f"checkpoint-{s}.pt")}
            for s in config["checkpoints"] if start < s <= until]})
    atomic_json(args.run / "progress.json", {"stage": "training_complete" if until == config["updates"] else "checkpoint_ready",
        "completed": until, "total": config["updates"]})


if __name__ == "__main__": main()
