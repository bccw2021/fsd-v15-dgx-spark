"""Matched 256-update residual2048 continuation: LPIPS1 versus LPIPS4.

Each arm independently inherits the audited residual2048 UVE/LoRA, all Adam
moments and all four RNG states. Global steps2048..2303 use the same epoch2
sample_order(seed17) and alternating task. Only perceptual weight differs;
velocity MSE1, RGB.5, generated detached prefix and FP32 decoder are unchanged.
Development-informed pilot, not preregistered and not final-test authorization.
A same-arm disposable preflight is required before GPU training. Metadata mode
loads only checkpoint/data inventories, never image payloads or a CUDA model.
"""
from __future__ import annotations
import argparse
import copy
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
from prepare_miniworld_static_prior_cache import static_prior_inventory, load_static_prior
from prepare_miniworld_optimize_cache import atomic_torch_save
from train_miniworld_matched import data_access, atomic_json
from train_miniworld_image_auxiliary import inherit_parent
from train_miniworld_prior_bridge import snapshot_sources
from train_miniworld_lora import capture_rng, optimizer_for, verify_trainable_set, verify_resume
from preflight_miniworld_deterministic_residual import state_digest
from preflight_miniworld_image_auxiliary import frozen_signature, check_frozen
from measure_miniworld_perceptual import load_metric
from run_miniworld_expanded import sample_order
from evaluate_miniworld_deterministic_residual import read_candidate, SOURCES as PARENT_SOURCES

START, END = 2048, 2304
RGB_WEIGHT = .5
ARMS = {"control": 1., "perceptual4": 4.}
STATE_KEYS = ("adapter", "lora", "optimizer", "torch_rng_state", "cuda_rng_state", "python_rng_state", "numpy_rng_state")
SOURCES = tuple(dict.fromkeys((*PARENT_SOURCES,
    "scripts/train_miniworld_residual_perceptual_pilot.py",
    "scripts/preflight_miniworld_residual_perceptual_pilot.py")))


def perceptual_weight(arm):
    if arm not in ARMS: raise ValueError("Pilot arm must be control or perceptual4")
    return ARMS[arm]


def chosen_tasks(ids, inv):
    tasks = [{"global_step": step, "sample_id": sample_order(ids, step, 17),
              "current_slot": step % 2 + 1, "gaussian_noise_used": False} for step in (START, START+1)]
    if any(inv["data_rows"][row["sample_id"]]["eval_partition"] != "train" for row in tasks):
        raise ValueError("Preflight may only read the fixed training samples")
    return tasks


def validate_parent(parent):
    c = parent["config"]
    if (parent["step"], c["schema"], c["loss_kind"], c["seed"], c["windows"],
        c["lora_rank"], c["lora_alpha"], c["units_per_meter"], c["task_policy"],
        c["updates"], c["checkpoints"], c["residual"]["time"], c["residual"]["rgb_weight"],
        c["residual"]["perceptual_weight"], c["residual"]["velocity_weight"]) != (
        START, "miniworld-deterministic-residual-training-v1", LOSS_KIND, 17, 1024,
        8, 8., .01, "alternating", START, [START], .5, .5, 1., 1.):
        raise ValueError("Require the audited original deterministic residual2048 parent")
    if (len(parent["optimizer"]["state"]) != 118
        or any(int(v["step"]) != START for v in parent["optimizer"]["state"].values())
        or any(k not in parent for k in STATE_KEYS)):
        raise ValueError("Require all118 Adam states at2048 and all four RNG states")


def preflight_contract(config):
    """Optional later selection file is bound by training, not a self-hash cycle."""
    value = copy.deepcopy(config)
    value.pop("pilot_preflight", None)
    value["experiment_selection"].pop("decision", None)
    return value


def preflight_binding(path, config, parent, ids, inv, *, allow_pending=False):
    path = Path(path).resolve()
    required = ("plan.json", "results.json", "initialization.json")
    missing = [name for name in required if not (path/name).is_file()]
    if missing:
        if allow_pending: return {"status": "pending_gpu_preflight", "directory": str(path), "missing": missing}
        raise FileNotFoundError("Completed same-arm pilot GPU preflight required: " + str(missing))
    plan, result, initial = [json.loads((path/name).read_text()) for name in required]
    expected_contract = preflight_contract(config)
    if (plan["schema"] != "miniworld-residual-perceptual-pilot-preflight-plan-v1"
        or plan["training_contract"] != expected_contract or plan["steps"] != chosen_tasks(ids, inv)
        or plan["code_sha256"] != config["code_sha256"]):
        raise ValueError("Pilot preflight arm/config/tasks/source contract differs")
    if (result["schema"] != "miniworld-residual-perceptual-pilot-preflight-v1"
        or result["status"] != "passed" or result["arm"] != config["arm"]
        or result["plan_sha256"] != sha256(path/"plan.json")
        or result["initialization_sha256"] != sha256(path/"initialization.json")
        or result["training_only"] is not True or result["no_checkpoint_saved"] is not True
        or result["frozen_all_parameters_buffers_scale_unchanged"] is not True
        or result["frozen_before_sha256"] != result["frozen_after_sha256"]
        or result["flow_parity_applicable"] is not False or len(result["rows"]) != 2):
        raise ValueError("Successful complete disposable pilot preflight required")
    expected_hashes = {k:state_digest(parent[k]) for k in STATE_KEYS}
    if initial["actual_equals_parent"] is not True or initial["state_sha256"] != expected_hashes:
        raise ValueError("Preflight did not start from the same complete residual2048 state")
    for task, row in zip(plan["steps"], result["rows"]):
        if any(row[k] != v for k,v in task.items()): raise ValueError("Wrong disposable task")
        if (row["arm"], row["loss_kind"], row["time"], row["rgb_weight"], row["perceptual_weight"]) != (
            config["arm"], LOSS_KIND, .5, RGB_WEIGHT, perceptual_weight(config["arm"])):
            raise ValueError("Preflight objective or arm differs")
        if (row["teacher_prefix"] is not False or row["actual_generated_prefix_detached"] is not True
            or row["dit_and_vae_prefix_equal"] is not True or row["generated_identity_max_abs_error"] != 0
            or row["actual_forward_grad_modes"] != ([True] if task["current_slot"] == 1 else [False, True])
            or row["frozen_parameters_unchanged"] is not True or row["flow_parity_applicable"] is not False):
            raise ValueError("Causal generated-prefix or frozen-state preflight failed")
        expected = row["latent_velocity_loss"] + RGB_WEIGHT*row["rgb_loss"] + perceptual_weight(config["arm"])*row["perceptual_loss"]
        if not math.isclose(row["total_loss"], expected, rel_tol=2e-6, abs_tol=2e-6):
            raise ValueError("Preflight total does not use the actual arm weights")
        for key in ("total_loss", "gradient_norm_before_clip", "forward_seconds", "backward_seconds",
                    "instrumented_step_seconds", "peak_cuda_allocated_bytes", "peak_cuda_reserved_bytes"):
            if not math.isfinite(row[key]) or row[key] <= 0: raise ValueError("Missing finite real GPU step evidence")
        for group in ("uve", "lora"):
            if (row[group]["all_gradients_finite"] is not True or not math.isfinite(row[group]["gradient_l1"])
                or row[group]["gradient_l1"] <= 0
                or row["trainable_before_sha256"][group] == row["trainable_after_sha256"][group]):
                raise ValueError("Preflight did not update both trainable groups")
        for entry in row["artifacts"].values():
            item = (path/entry["path"]).resolve()
            if not item.is_relative_to(path) or sha256(item) != entry["sha256"]:
                raise ValueError("Preflight actual trace/input artifact changed")
    return {"status": "ready", "directory": str(path),
        "sha256": {name:sha256(path/name) for name in required}, "state_sha256": expected_hashes}


def config_for(args, inv, metric_identity, *, require_preflight=True):
    weight = perceptual_weight(args.arm)
    data_run = Path(args.data_run).resolve()
    expected_parent = data_run/"deterministic-residual/training/checkpoint-2048.pt"
    if Path(args.parent).resolve() != expected_parent: raise ValueError("Use the fixed audited residual2048 parent")
    inherited = read_candidate(expected_parent.parent.parent, data_run, inv)
    parent = inherited["state"]; validate_parent(parent)
    if inherited["config"]["residual"]["perceptual"] != metric_identity:
        raise ValueError("Pilot LPIPS identity/precision differs from the parent")
    ids = sorted(sid for sid,row in inv["data_rows"].items() if row["eval_partition"] == "train")
    if len(ids) != 1024: raise ValueError("Require the same1024 train windows")
    priors = static_prior_inventory(args.prior_cache, inv, ids)
    prior_identity = {"directory": str(Path(args.prior_cache).resolve()),
        "index_sha256": priors["index_sha256"], "identity_sha256": priors["identity_sha256"]}
    if prior_identity != inherited["config"]["static_prior_cache"]:
        raise ValueError("Pilot priors differ from the parent")
    config = copy.deepcopy(inherited["config"])
    decision_path = getattr(args, "decision", None)
    selection = {"selection": "Development-informed LPIPS pilot after reviewing development results; not preregistered",
        "test_evaluated": False, "selection_is_final_test_authorization": False,
        "paired_arms": ARMS, "global_update_interval": [START, END],
        "only_experimental_change": "LPIPS weight1 vs4; same parent optimizer/RNG, RGB.5, velocityMSE1 and sample/task order"}
    if decision_path is not None:
        decision_path = Path(decision_path).resolve(); json.loads(decision_path.read_text())
        selection["decision"] = {"path":str(decision_path), "sha256":sha256(decision_path)}
    config.update(schema="miniworld-residual-perceptual-pilot-training-v1", arm=args.arm,
        updates=END, checkpoints=[END], continuation_global_step=START, new_updates=END-START,
        code_sha256={name:sha256(ROOT/name) for name in SOURCES}, experiment_selection=selection,
        loss=f"MSE(v,2*(Y-P)) + .5 multiscale RGB Charbonnier + {weight} LPIPS-Squeeze",
        parent_training_audit=inherited["training_audit"],
        warm_start={"path":str(expected_parent), "sha256":inherited["candidate"]["sha256"],
            "training_provenance":inherited["candidate"]["training_provenance"],
            "parent_lora_configuration":parent["lora_configuration"],
            "parameters":"Complete residual2048 UVE adapter AND attention LoRA",
            "optimizer":"Inherit all118 step2048 Adam states exactly; no reset or LR change",
            "rng":"Restore Python/NumPy/Torch CPU/CUDA after ALL model/VAE/LPIPS construction"})
    config["residual"]["perceptual_weight"] = weight
    # The preflight records this same contract before binding itself, avoiding
    # circular hashes. A decision is optional, but when provided binds both runs.
    if require_preflight:
        preflight = getattr(args, "preflight", None) or data_run/f"residual-perceptual-pilot-{args.arm}-preflight"
        config["pilot_preflight"] = preflight_binding(preflight, config, parent, ids, inv,
            allow_pending=args.metadata_only)
    return config, ids, parent, priors


def continuation_schedule(config, until, start):
    if (config["updates"], config["checkpoints"], until, start) != (END, [END], END, START):
        raise ValueError("Pilot permits only initialization2048 to final2304, exactly256 updates")
    return END


def validate_pilot_resume(state, config, plan_hash, lora_configuration):
    verify_resume(state, config, plan_hash, lora_configuration)
    if (state["parent_step"], state["resume_start_step"], state["step"], state["arm"]) != (START,START,START,config["arm"]):
        raise ValueError("Resume only own arm initial2048; final2304 is complete")
    if len(state["optimizer"]["state"]) != 118 or any(int(v["step"]) != START for v in state["optimizer"]["state"].values()):
        raise ValueError("Incomplete2048 Adam history")
    continuation_schedule(config, END, state["step"])


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "data-run", "parent", "prior-cache"): p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--arm", choices=tuple(ARMS), required=True)
    p.add_argument("--preflight", type=Path)
    p.add_argument("--decision", type=Path)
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
        print(json.dumps({"status": "metadata_validated", "training_readiness": config["pilot_preflight"]["status"],
            "cuda_initialized": torch.cuda.is_initialized(), "windows": len(ids),
            "parent_sha256": config["warm_start"]["sha256"], "global_update_interval": [START, END],
            "new_updates": END-START, "loss_kind": LOSS_KIND, "arm": args.arm, "config": config}), flush=True)
        return
    if config["pilot_preflight"]["status"] != "ready":
        raise ValueError("Pilot requires its own completed source-matched disposable preflight")
    setup(); args.run.mkdir(parents=True, exist_ok=True)
    plan = args.run/"experiment-plan.json"
    if plan.exists():
        if not args.resume or json.loads(plan.read_text())["config"] != config:
            raise ValueError("Existing plan requires an identical explicit resume")
    else:
        if args.resume: raise ValueError("Resume requires the original plan")
        atomic_json(plan, {"config": config, "created_utc": datetime.now(timezone.utc).isoformat(),
            "command": shlex.join([sys.executable,*sys.argv]),
            "comparison_limit": "Matched residual2048 parent, Adam, RNG, global sample/task order and 256 updates; only LPIPS weight differs between arms"})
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
            "rng_policy": "Exact residual2048 parent RNG; sample_order(ids,global_step,17), epoch2 prefix; no Gaussian/time draws",
            "arm": args.arm,
            **capture_rng()}

    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        validate_pilot_resume(state, config, sha256(plan), lora.configuration())
        inherit_parent(uve, lora, optimizer, state); start = state["step"]
    else:
        inherit_parent(uve, lora, optimizer, parent)
        actual = {"adapter": uve.state_dict(), "lora": lora.state_dict(),
                  "optimizer": optimizer.state_dict(), **capture_rng()}
        hashes = {key: state_digest(value) for key, value in actual.items()}
        if any(hashes[key] != state_digest(parent[key]) for key in actual):
            raise RuntimeError("Initial parameters, Adam or RNG differ from residual2048")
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
                time=.5, rgb_weight=RGB_WEIGHT, perceptual_weight=perceptual_weight(args.arm))
            if not torch.isfinite(loss): raise RuntimeError("Nonfinite pilot loss")
            loss.backward(); norm = torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
            optimizer.step()
            row = {**diagnostics, "step": step+1, "sample_id": sid, "context_tasks": [step%2],
                "loss": float(loss.detach()), "gradient_norm": float(norm), "arm": args.arm,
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
