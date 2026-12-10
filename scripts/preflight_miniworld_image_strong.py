"""Two disposable real training steps for the image-strong branch.

The frozen helper receives RGB weight .5 and LPIPS weight 1.0.
Only the first two continuation samples (global steps 1024 and 1025) are read,
both from train. This uses the new trainer's exact validated parent, optimizer
and RNG initialization. Updates happen only in memory; no checkpoint is saved.
The output records gradient health, exact flow-loss parity and measured CUDA
memory/time. Run explicitly on the root-controlled GPU after other work ends.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import sys
import time
import traceback

import torch

from miniworld_runtime import ROOT, VAE, setup, environment, sha256, load_model
from miniworld_conditioned import inject_uve_conditioner
from miniworld_lora import inject_attention_lora
from miniworld_motion_condition import condition_for_motion
from miniworld_prior_bridge_training import prior_bridge_flow_loss
from miniworld_image_auxiliary_training import bridge_image_flow_loss
from prepare_miniworld_static_prior_cache import load_static_prior, tensor_sha
from train_miniworld_matched import data_access, atomic_json
from train_miniworld_image_strong import SOURCES, config_for, inherit_parent
from train_miniworld_lora import optimizer_for, verify_trainable_set
from measure_miniworld_perceptual import load_metric
from run_miniworld_expanded import sample_order


STEPS = (1024, 1025)


def gradient_summary(parameters, name):
    parameters = list(parameters)
    if not parameters or any(p.grad is None or not torch.isfinite(p.grad).all() for p in parameters):
        raise RuntimeError(f"{name} missing or nonfinite gradients")
    l1 = sum(float(p.grad.detach().abs().sum()) for p in parameters)
    if l1 <= 0:
        raise RuntimeError(f"{name} has no gradient signal")
    return {"parameters": sum(p.numel() for p in parameters), "gradient_l1": l1,
            "gradient_max_abs": max(float(p.grad.detach().abs().max()) for p in parameters),
            "all_gradients_finite": True}


def frozen_signature(modules):
    return tuple((name, id(value), value._version) for prefix, module in modules
                 for name, value in ((prefix + "." + n, p) for n, p in module.named_parameters())
                 if not value.requires_grad)


def check_frozen(modules, before):
    if frozen_signature(modules) != before:
        raise RuntimeError("A frozen parameter changed during disposable update")
    if any(value.grad is not None for _, module in modules for value in module.parameters()
           if not value.requires_grad):
        raise RuntimeError("A frozen parameter acquired gradients")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-run", type=Path, required=True)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--prior-cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--metadata-only", action="store_true")
    return p


def main():
    args = parser().parse_args()
    # config_for shares the exact metadata guards used by the actual trainer.
    # This dummy run path is never created and no source plan is modified.
    args.run = args.out / "unused-training-run"
    metric, identity = load_metric(ROOT / ".deps/miniworld")
    identity = {**identity, "device": "cuda", "training_compute": "FP32 forward with gradients to input only"}
    inv, get = data_access(args.data_run, "optimize")
    config, ids, parent, prior_inv = config_for(args, inv, identity)
    if (config["schema"], config["loss_kind"], config["auxiliary"]["rgb_weight"],
            config["auxiliary"]["perceptual_weight"]) != (
            "miniworld-bridge-image-strong-v1", "image_strong", .5, 1.0):
        raise ValueError("Strong-image preflight must match the declared .5 RGB / 1.0 LPIPS configuration")
    chosen = [{"global_step": step, "sample_id": sample_order(ids, step, 17),
               "noise_seed": 18 + step, "current_slot": step % 2 + 1} for step in STEPS]
    for row in chosen:
        if inv["data_rows"][row["sample_id"]]["eval_partition"] != "train":
            raise ValueError("Preflight may only read training samples")
    if args.metadata_only:
        print(json.dumps({"status": "passed", "cuda_initialized": torch.cuda.is_initialized(),
            "training_windows": len(ids), "chosen": chosen,
            "parent_sha256": config["warm_start"]["sha256"]}), flush=True)
        return
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("Use a new empty preflight output directory")
    args.out.mkdir(parents=True, exist_ok=True)
    sources = dict(config["code_sha256"])
    sources["scripts/preflight_miniworld_image_strong.py"] = sha256(Path(__file__))
    plan = {"schema": "miniworld-image-strong-preflight-plan-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": shlex.join([sys.executable, *sys.argv]), "config": config,
        "code_sha256": sources, "steps": chosen,
        "policy": "Two consecutive in-memory updates; no saved model, no development or test payloads",
        "checks": ["original flow value parity before each update", "finite nonzero UVE and LoRA gradients",
                   "frozen base/VAE/LPIPS retain versions and have no gradients", "Adam step1024 inherited",
                   "finite total/image losses", "both causal decoding tasks", "peak CUDA allocated/reserved bytes"]}
    atomic_json(args.out / "plan.json", plan)
    rows = []
    try:
        setup()
        model, info = load_model(3, 256, 448, checkpointing=True)
        uve = inject_uve_conditioner(model); lora = inject_attention_lora(model, rank=8, alpha=8.)
        parameters = verify_trainable_set(model.net, uve, lora)
        optimizer = optimizer_for(uve, lora)
        from miniworld.vae.wan22_vae import Wan2_2_VAE
        vae = Wan2_2_VAE(vae_pth=str(VAE), dtype=torch.float32, device="cuda")
        vae.model.eval().requires_grad_(False); metric.to("cuda").eval().requires_grad_(False)
        inherit_parent(uve, lora, optimizer, parent)
        if any(int(v["step"]) != 1024 for v in optimizer.state.values()):
            raise RuntimeError("Parent optimizer was not restored exactly")
        del parent
        model.net.train()
        modules = (("base", model.net), ("vae", vae.model), ("lpips", metric))
        frozen = frozen_signature(modules)
        torch.cuda.synchronize()
        for task in chosen:
            step, sid = task["global_step"], task["sample_id"]
            sample = get(sid)
            if sample["partition"] != "train": raise ValueError("Nontraining sample reached preflight")
            prior = load_static_prior(args.prior_cache, prior_inv, sid)
            condition, _ = condition_for_motion(sample, rollout_frames=3, units_per_meter=.01)
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            loss, diagnostics = bridge_image_flow_loss(model.net, sample, condition, 18 + step, step=step,
                static_prior=prior, vae=vae, perceptual=metric, rho=.5,
                timestep_shift=model.timestep_shift, rgb_weight=.5, perceptual_weight=1.0)
            torch.cuda.synchronize(); forward_end = time.perf_counter()
            loss.backward()
            torch.cuda.synchronize(); backward_end = time.perf_counter()
            uve_grad = gradient_summary(uve.parameters(), "UVE")
            lora_grad = gradient_summary(lora.parameters(), "LoRA")
            check_frozen(modules, frozen)
            # Scalar parity uses the unchanged current weights and the exact
            # same local flow seed. No extra optimizer update is performed.
            with torch.no_grad():
                control = prior_bridge_flow_loss(model.net, sample, condition, 18 + step, step=step,
                    mode="bridge", static_prior=prior, rho=.5, timestep_shift=model.timestep_shift)
            parity_error = abs(float(control) - diagnostics["flow_loss"])
            if parity_error > 1e-6:
                raise RuntimeError(f"Image branch changed flow objective: {parity_error}")
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            optimizer.step(); torch.cuda.synchronize(); completed = time.perf_counter()
            check_frozen(modules, frozen)
            if any(int(v["step"]) != step + 1 for v in optimizer.state.values()):
                raise RuntimeError("Disposable Adam update has an unexpected step")
            row = {**task, **diagnostics, "total_loss": float(loss.detach()),
                "flow_control_loss": float(control), "flow_parity_absolute_error": parity_error,
                "uve": uve_grad, "lora": lora_grad, "gradient_norm_before_clip": float(norm),
                "forward_seconds": forward_end - started, "backward_seconds": backward_end - forward_end,
                "checks_and_optimizer_seconds": completed - backward_end,
                "total_step_seconds": completed - started,
                "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
                "condition_sha256": tensor_sha(condition), "prior_sha256": tensor_sha(prior),
                "observed_seed_sha256": tensor_sha(sample["initial_latent"]),
                "source_cache_sha256": inv["cache_rows"][sid]["sha256"],
                "frozen_parameters_unchanged": True}
            rows.append(row)
            atomic_json(args.out / "progress.json", {"status": "running", "completed": len(rows), "rows": rows})
            print(json.dumps(row), flush=True)
            del loss, control, condition, prior, sample
        for name, digest in sources.items():
            if sha256(ROOT / name) != digest: raise RuntimeError(f"Source changed during preflight: {name}")
        result = {"schema": "miniworld-image-strong-preflight-v1", "status": "passed",
            "plan_sha256": sha256(args.out / "plan.json"), "rows": rows, "environment": environment(),
            "model_info": info, "training_only": True, "no_checkpoint_saved": True,
            "weight_dtype": "torch.float32", "scale_dtype": "torch.float32",
            "decoder_compute": "FP32 autocast disabled", "lpips_compute": "FP32 autocast disabled",
            "completed_utc": datetime.now(timezone.utc).isoformat()}
        atomic_json(args.out / "results.json", result)
        print(json.dumps({"status": "passed", "output": str(args.out), "completed": len(rows)}), flush=True)
    except Exception as error:
        atomic_json(args.out / "results.json", {"schema": "miniworld-image-strong-preflight-v1",
            "status": "failed", "plan_sha256": sha256(args.out / "plan.json"), "rows": rows,
            "error_type": type(error).__name__, "error": str(error), "traceback": traceback.format_exc(),
            "cuda_initialized": torch.cuda.is_initialized(), "no_checkpoint_saved": True})
        raise


if __name__ == "__main__": main()
