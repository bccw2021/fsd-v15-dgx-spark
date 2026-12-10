"""Contingent deterministic residual training, separate from rectified flow.

This entry point does not select an experiment. A root-owned decision file
and a successful, source-matched GPU preflight are required before training.
Metadata mode can report pending evidence without starting CUDA. Start from
B1024, inherit its Adam/RNG, and make exactly 1024 additional updates.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shlex
import sys
import time

import torch

from miniworld_runtime import ROOT, VAE, setup, environment, sha256, load_model
from miniworld_conditioned import inject_uve_conditioner
from miniworld_lora import inject_attention_lora
from miniworld_motion_condition import condition_for_motion
from miniworld_deterministic_residual import deterministic_residual_loss, LOSS_KIND
from prepare_miniworld_static_prior_cache import load_static_prior
from prepare_miniworld_optimize_cache import atomic_torch_save
from train_miniworld_matched import data_access, atomic_json
from train_miniworld_image_auxiliary import (
    SOURCES as ANCESTRY_SOURCES, config_for as ancestry_config, inherit_parent)
from train_miniworld_prior_bridge import snapshot_sources
from train_miniworld_lora import (
    capture_rng, optimizer_for, verify_trainable_set, verify_resume)
from preflight_miniworld_deterministic_residual import state_digest, SOURCES as PREFLIGHT_SOURCES
from preflight_miniworld_image_auxiliary import frozen_signature, check_frozen
from measure_miniworld_perceptual import load_metric
from run_miniworld_expanded import sample_order

RGB_WEIGHT, PERCEPTUAL_WEIGHT = .5, 1.
START, END = 1024, 2048
SOURCES = tuple(dict.fromkeys((*ANCESTRY_SOURCES,
    "scripts/train_miniworld_deterministic_residual.py",
    "scripts/miniworld_deterministic_residual.py",
    "scripts/preflight_miniworld_deterministic_residual.py",
    "scripts/preflight_miniworld_image_auxiliary.py")))


def decision_for(data_run, *, allow_pending=False):
    root = Path(data_run).resolve()
    path = root / "deterministic-residual-decision.json"
    if not path.exists() and allow_pending:
        return {"status": "pending_decision_and_gpu_preflight", "path": str(path)}
    value = json.loads(path.read_text())
    expected = ("miniworld-deterministic-residual-decision-v1", "selected_for_training",
                False, False, "deterministic-residual", [START, END], .5, .5, 1.)
    actual = (value["schema"], value["status"], value["test_evaluated"],
              value["overall_passed"], value["run"], value["global_update_interval"],
              value["time"], value["rgb_weight"], value["perceptual_weight"])
    if actual != expected or "not preregistered" not in value["selection"]:
        raise ValueError("Residual decision does not match the fixed development experiment")
    evidence = value["evidence"]
    preflight_key = "deterministic-residual-preflight/results.json"
    plan_key = "deterministic-residual-preflight/plan.json"
    if not {preflight_key, plan_key}.issubset(evidence):
        raise ValueError("Decision must bind the completed GPU preflight and its plan")
    for relative, digest in evidence.items():
        item = (root / relative).resolve()
        if not item.is_relative_to(root) or sha256(item) != digest:
            raise ValueError("Decision evidence changed: " + relative)
    preflight = json.loads((root / preflight_key).read_text())
    plan = json.loads((root / plan_key).read_text())
    if (preflight["schema"] != "miniworld-deterministic-residual-preflight-v1"
            or preflight["status"] != "passed" or not preflight["training_only"]
            or not preflight["no_checkpoint_saved"]
            or not preflight["frozen_all_parameters_buffers_scale_unchanged"]
            or preflight["plan_sha256"] != sha256(root / plan_key)):
        raise ValueError("A successful disposable training-only GPU preflight is required")
    if set(plan["code_sha256"]) != set(PREFLIGHT_SOURCES):
        raise ValueError("GPU preflight source inventory differs")
    for name, digest in plan["code_sha256"].items():
        if sha256(ROOT / name) != digest:
            raise ValueError("GPU preflight source changed: " + name)
    if (plan["schema"] != "miniworld-deterministic-residual-preflight-plan-v1"
            or Path(plan["data_run"]).resolve() != root or plan["training_windows"] != 1024
            or preflight["flow_parity_applicable"] is not False
            or preflight["frozen_before_sha256"] != preflight["frozen_after_sha256"]
            or len(preflight["rows"]) != 2 or len(plan["steps"]) != 2):
        raise ValueError("GPU preflight must cover the fixed two training tasks")
    for step, task, row in zip((START, START+1), plan["steps"], preflight["rows"]):
        if (task["global_step"], task["current_slot"], row["global_step"], row["current_slot"],
                row["sample_id"], row["loss_kind"], row["time"], row["rgb_weight"], row["perceptual_weight"]) != (
                step, step%2+1, step, step%2+1, task["sample_id"], LOSS_KIND, .5, RGB_WEIGHT, PERCEPTUAL_WEIGHT):
            raise ValueError("GPU preflight used different tasks or objective")
        if (row["gaussian_noise_used"] is not False or row["teacher_prefix"] is not False
                or row["actual_generated_prefix_detached"] is not True
                or row["dit_and_vae_prefix_equal"] is not True or row["flow_parity_applicable"] is not False
                or row["actual_forward_grad_modes"] != ([True] if step%2 == 0 else [False, True])
                or row["generated_identity_max_abs_error"] != 0
                or row["frozen_parameters_unchanged"] is not True):
            raise ValueError("GPU preflight failed the deterministic generated-prefix contract")
        costs = [row[k] for k in ("forward_seconds", "backward_seconds", "instrumented_step_seconds",
                                 "peak_cuda_allocated_bytes", "peak_cuda_reserved_bytes")]
        if any(not math.isfinite(x) or x <= 0 for x in costs):
            raise ValueError("GPU preflight needs actual finite CUDA measurements")
        for group in ("uve", "lora"):
            if (row[group]["all_gradients_finite"] is not True or not math.isfinite(row[group]["gradient_l1"])
                    or row[group]["gradient_l1"] <= 0
                    or row["trainable_before_sha256"][group] == row["trainable_after_sha256"][group]):
                raise ValueError("GPU preflight did not update both trainable groups")
    initialization_path = root/"deterministic-residual-preflight/initialization.json"
    if sha256(initialization_path) != preflight["initialization_sha256"]:
        raise ValueError("GPU preflight initialization evidence changed")
    initialization = json.loads(initialization_path.read_text())
    if initialization["actual_equals_parent"] is not True:
        raise ValueError("GPU preflight did not inherit the complete parent state")
    objective = plan["objective"]
    return {"status": "ready", "path": str(path), "sha256": sha256(path),
            "selection": value["selection"], "evidence_sha256": evidence,
            "preflight_parent_sha256": plan["parent"]["sha256"],
            "preflight_initialization_sha256": preflight["initialization_sha256"],
            "preflight_state_sha256": initialization["state_sha256"],
            "preflight_sample_ids": [row["sample_id"] for row in plan["steps"]],
            "preflight_contract": {"manifest_sha256": plan["manifest_sha256"],
                "cache_index_sha256": plan["cache_index_sha256"], "static_prior_cache": plan["static_prior_cache"],
                "base_sha256": plan["base_sha256"], "vae_sha256": plan["vae_sha256"],
                **{key: objective[key] for key in ("kind", "time", "rgb_weight", "perceptual_weight", "perceptual")}}}


def config_for(args, inv, metric_identity):
    # Only reuse fixed ancestry, train-split, and causal-static-prior validation.
    config, ids, parent, priors = ancestry_config(args, inv, metric_identity)
    decision = decision_for(args.data_run, allow_pending=args.metadata_only)
    if Path(args.run).resolve() != Path(args.data_run).resolve()/"deterministic-residual":
        raise ValueError("Use the fixed decision-bound deterministic-residual run directory")
    if decision["status"] == "ready":
        if decision["preflight_parent_sha256"] != config["warm_start"]["sha256"]:
            raise ValueError("Formal training and preflight must use the same B1024 parent")
        expected = {key: config[key] for key in ("manifest_sha256", "cache_index_sha256", "static_prior_cache", "base_sha256")}
        expected.update(vae_sha256=sha256(VAE), kind=LOSS_KIND, time=.5,
            rgb_weight=RGB_WEIGHT, perceptual_weight=PERCEPTUAL_WEIGHT, perceptual=metric_identity)
        state_keys = ("adapter", "lora", "optimizer", "torch_rng_state", "cuda_rng_state", "python_rng_state", "numpy_rng_state")
        if (decision["preflight_contract"] != expected
                or decision["preflight_sample_ids"] != [sample_order(ids, step, 17) for step in (START, START+1)]
                or decision["preflight_state_sha256"] != {key: state_digest(parent[key]) for key in state_keys}):
            raise ValueError("Preflight data, objective, selected tasks or complete parent state differs")
    config.pop("auxiliary")
    config.pop("rho")
    config.pop("flow")
    config.update(schema="miniworld-deterministic-residual-training-v1", loss_kind=LOSS_KIND,
        updates=END, checkpoints=[END], continuation_global_step=START,
        new_updates=END-START, code_sha256={name: sha256(ROOT/name) for name in SOURCES},
        loss="MSE(v,2*(Y-P)) + .5 multiscale RGB Charbonnier + 1.0 LPIPS-Squeeze",
        time_distribution="Fixed time .5; no time draw or Gaussian draw",
        training_tasks="global_step%2; independent observed seed; own generated detached slot1 for task1",
        residual={"time": .5, "prediction": "G=P+.5*v",
            "velocity_weight": 1., "rgb_weight": RGB_WEIGHT,
            "perceptual_weight": PERCEPTUAL_WEIGHT,
            "velocity_loss_scale": "Four times clean-latent MSE, modulo FP32 rounding; not flow matching",
            "prefix": "Generated slot1 detached for slot2 in both DiT and VAE from the first update",
            "gaussian_noise_used": False, "teacher_prefix": False,
            "training_forwards": "One DiT forward for slot1; two for slot2 with no_grad generated prefix",
            "inference": "Exactly two deterministic full-prefix DiT calls; original FP32 streaming VAE",
            "labels": "Only active target latent and its four future RGB frames are read as labels",
            "decoder": "Frozen original FP32 Wan weights and scale; FP32 differentiable active decode",
            "vae_sha256": sha256(VAE), "perceptual": metric_identity,
            "evaluation_note": "Training and evaluation use LPIPS-Squeeze; development selection is not held-out success"},
        experiment_selection=decision)
    config["warm_start"]["optimizer"] = "Inherit B1024 Adam exactly; objective changes to deterministic residual prediction"
    config["warm_start"]["rng"] = "Restore all parent RNG states after initialization; no Gaussian sampling in this objective"
    return config, ids, parent, priors


def continuation_schedule(config, until, start):
    """START is initialization, not a newly scheduled output checkpoint."""
    if (config["updates"], config["checkpoints"], until) != (END, [END], END):
        raise ValueError("Residual branch has only the fixed final2048 output checkpoint")
    if start != START:
        raise ValueError("Resume only the initial1024 state; final2048 is complete and intermediate checkpoints are undeclared")
    return END


def validate_residual_resume(state, config, plan_hash, lora_configuration):
    verify_resume(state, config, plan_hash, lora_configuration)
    if (state["parent_step"] != START or state["resume_start_step"] != START
            or state["step"] not in (START, END) or not state["optimizer"]["state"]
            or any(int(value["step"]) != state["step"] for value in state["optimizer"]["state"].values())):
        raise ValueError("Residual resume state has a different boundary or incomplete Adam history")
    continuation_schedule(config, END, state["step"])


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "data-run", "parent", "prior-cache"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument("--until-step", type=int, choices=(END,), default=END)
    p.add_argument("--metadata-only", action="store_true")
    return p


def main():
    args = parser().parse_args()
    metric, identity = load_metric(ROOT/".deps/miniworld")
    identity = {**identity, "device": "cuda", "training_compute": "FP32 forward with gradients to input only"}
    inv, get = data_access(args.data_run, "optimize")
    config, ids, parent, priors = config_for(args, inv, identity)
    if args.metadata_only:
        print(json.dumps({"status": "metadata_validated", "training_readiness": config["experiment_selection"]["status"],
            "cuda_initialized": torch.cuda.is_initialized(), "windows": len(ids),
            "parent_sha256": config["warm_start"]["sha256"], "global_update_interval": [START, END],
            "new_updates": END-START, "loss_kind": LOSS_KIND, "config": config}), flush=True)
        return
    if config["experiment_selection"]["status"] != "ready":
        raise ValueError("Training is not selected and preflight-validated")
    setup(); args.run.mkdir(parents=True, exist_ok=True)
    plan = args.run/"experiment-plan.json"
    if plan.exists():
        if not args.resume or json.loads(plan.read_text())["config"] != config:
            raise ValueError("Existing plan requires an identical explicit resume")
    else:
        if args.resume: raise ValueError("Resume requires the original plan")
        atomic_json(plan, {"config": config, "created_utc": datetime.now(timezone.utc).isoformat(),
            "command": shlex.join([sys.executable,*sys.argv]),
            "comparison_limit": "Same parent, Adam, data and update count as bridge continuation; a different deterministic objective and inference algorithm"})
    snapshot_sources(args.run, config)
    model, info = load_model(3, 256, 448, checkpointing=True)
    uve = inject_uve_conditioner(model); lora = inject_attention_lora(model, rank=8, alpha=8.)
    parameters = verify_trainable_set(model.net, uve, lora); optimizer = optimizer_for(uve, lora)
    from miniworld.vae.wan22_vae import Wan2_2_VAE
    vae = Wan2_2_VAE(vae_pth=str(VAE), dtype=torch.float32, device="cuda")
    vae.model.eval().requires_grad_(False); metric.to("cuda").eval().requires_grad_(False)
    out = args.run/"training"; out.mkdir(exist_ok=True)
    start = START

    def state_at(step):
        return {"adapter": uve.state_dict(), "lora": lora.state_dict(),
            "lora_configuration": lora.configuration(), "optimizer": optimizer.state_dict(),
            "config": config, "model_info": info, "plan_sha256": sha256(plan),
            "step": step, "epoch": step/len(ids), "objective_epochs": (step-START)/len(ids),
            "resume_start_step": start, "parent_step": START,
            "rng_policy": "Parent RNG restored; sample_order(ids,global_step,17); alternating active slot; no Gaussian draws",
            **capture_rng()}

    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        validate_residual_resume(state, config, sha256(plan), lora.configuration())
        inherit_parent(uve, lora, optimizer, state); start = state["step"]
    else:
        inherit_parent(uve, lora, optimizer, parent)
        actual = {"adapter": uve.state_dict(), "lora": lora.state_dict(),
                  "optimizer": optimizer.state_dict(), **capture_rng()}
        hashes = {key: state_digest(value) for key, value in actual.items()}
        if any(hashes[key] != state_digest(parent[key]) for key in actual):
            raise RuntimeError("Initial parameters, Adam or RNG differ from B1024")
        if (out/"initialization.pt").exists(): raise FileExistsError("Initialization evidence exists")
        atomic_torch_save(out/"initialization.pt", state_at(start))
        atomic_json(out/"initialization-identity.json", {"actual_equals_parent": True, "state_sha256": hashes})
        del actual
    until = continuation_schedule(config, args.until_step, start)
    log_path = out/f"steps-{start}-{until}.jsonl"
    if log_path.exists() or (out/f"checkpoint-{until}.pt").exists():
        raise FileExistsError("Training interval already exists")
    del parent
    model.net.train(); modules = (("base",model.net),("vae",vae.model),("lpips",metric))
    frozen = frozen_signature(modules)
    torch.cuda.synchronize(); began = time.perf_counter(); torch.cuda.reset_peak_memory_stats()
    with log_path.open("x") as log:
        for step in range(start, until):
            sid = sample_order(ids,step,17); sample = get(sid)
            if sample["partition"] != "train": raise ValueError("Nontraining data reached optimizer")
            prior = load_static_prior(args.prior_cache, priors, sid)
            condition, _ = condition_for_motion(sample, rollout_frames=3, units_per_meter=.01)
            optimizer.zero_grad(set_to_none=True)
            loss, diagnostics = deterministic_residual_loss(model.net, sample, condition,
                step=step, static_prior=prior, vae=vae, perceptual=metric,
                time=.5, rgb_weight=RGB_WEIGHT, perceptual_weight=PERCEPTUAL_WEIGHT)
            loss.backward(); norm = torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
            optimizer.step()
            row = {**diagnostics, "step": step+1, "sample_id": sid, "context_tasks": [step%2],
                "loss": float(loss.detach()), "gradient_norm": float(norm),
                "elapsed_seconds": time.perf_counter()-began}
            log.write(json.dumps(row)+"\n"); log.flush()
            if step == start or (step+1)%25 == 0:
                check_frozen(modules,frozen)
                status = {"stage":"training", "completed":step+1, "total":END,
                    "new_completed":step+1-START, "new_total":END-START, "resume_start_step":start, "last":row}
                atomic_json(args.run/"progress.json",status); print(json.dumps(status),flush=True)
            if step+1 in config["checkpoints"]:
                atomic_torch_save(out/f"checkpoint-{step+1}.pt",state_at(step+1))
    torch.cuda.synchronize(); check_frozen(modules,frozen)
    for name,digest in config["code_sha256"].items():
        if sha256(ROOT/name) != digest: raise RuntimeError("Source changed during training: "+name)
    atomic_json(out/f"report-{start}-{until}.json", {"config":config,"environment":environment(),
        "completed_step":until,"resume_start_step":start,"new_updates_completed":until-START,
        "elapsed_seconds":time.perf_counter()-began,"peak_cuda_allocated_bytes":torch.cuda.max_memory_allocated(),
        "uve_parameters":sum(p.numel() for p in uve.parameters()),"lora_parameters":lora.parameter_count(),
        "frozen_parameters_unchanged":True,"test_evaluated":False,
        "initialization_sha256":sha256(out/"initialization.pt"),
        "checkpoints":[{"step":until,"sha256":sha256(out/f"checkpoint-{until}.pt")} ]})
    atomic_json(args.run/"progress.json", {"stage":"training_complete", "completed":until,
        "total":END,"new_completed":until-START,"new_total":END-START})


if __name__ == "__main__": main()
