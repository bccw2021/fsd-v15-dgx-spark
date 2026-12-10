"""Two disposable B1024 updates for the independent deterministic residual branch.

Only fixed train tasks global1024/1025 are read. The objective is velocity MSE
(mathematically 4*clean-latent MSE) + .5 RGB + 1 LPIPS, not flow matching.
P is the current-RGB static prior; slot2 uses one actual no_grad generated G1
for both DiT and VAE context. No extra model forward is made for diagnostics.
Run on the root-controlled GPU only when explicitly scheduled. Metadata mode
and unit tests are CPU-only. No model checkpoint is written.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import sys
import time
import traceback

import numpy as np
import torch

import miniworld_deterministic_residual as residual
from miniworld_runtime import ROOT, VAE, setup, environment, sha256, load_model
from miniworld_conditioned import inject_uve_conditioner
from miniworld_lora import inject_attention_lora
from miniworld_motion_condition import condition_for_motion
from prepare_miniworld_static_prior_cache import load_static_prior, tensor_sha
from train_miniworld_matched import data_access, atomic_json
from train_miniworld_image_auxiliary import SOURCES as TRAIN_SOURCES, config_for, inherit_parent
from train_miniworld_lora import optimizer_for, verify_trainable_set, capture_rng
from preflight_miniworld_image_auxiliary import gradient_summary, frozen_signature, check_frozen
from measure_miniworld_perceptual import load_metric
from run_miniworld_expanded import sample_order
from evaluate_miniworld_lora import atomic_npz

STEPS = (1024, 1025)
RGB_WEIGHT, PERCEPTUAL_WEIGHT = .5, 1.
SOURCES = tuple(dict.fromkeys((*TRAIN_SOURCES,
    "scripts/preflight_miniworld_deterministic_residual.py",
    "scripts/miniworld_deterministic_residual.py",
    "scripts/preflight_miniworld_image_auxiliary.py", "scripts/evaluate_miniworld_lora.py")))


def state_digest(value):
    """Device-independent exact typed digest, including BF16 tensor bytes."""
    digest = hashlib.sha256()
    def visit(item):
        if isinstance(item, torch.Tensor):
            digest.update(json.dumps(["tensor", str(item.dtype), list(item.shape)]).encode())
            digest.update(item.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
        elif isinstance(item, dict):
            digest.update(b"dict{")
            for key in sorted(item, key=lambda k: (type(k).__name__, str(k))): visit(key); visit(item[key])
            digest.update(b"}")
        elif isinstance(item, (tuple, list)):
            digest.update(type(item).__name__.encode() + b"[")
            for child in item: visit(child)
            digest.update(b"]")
        else:
            digest.update(json.dumps([type(item).__name__, item], allow_nan=False).encode())
    visit(value)
    return digest.hexdigest()


def frozen_state(modules, scale):
    """Hash every frozen parameter and registered buffer, plus original VAE scale."""
    rows = {}
    for prefix, module in modules:
        for kind, values in (("parameter", module.named_parameters()), ("buffer", module.named_buffers())):
            for name, value in values:
                if kind == "parameter" and value.requires_grad: continue
                rows[f"{prefix}.{kind}.{name}"] = state_digest(value)
    rows.update({f"vae.scale.{i}": state_digest(value) for i, value in enumerate(scale)})
    return {"sha256": state_digest(rows), "tensors": rows}


@contextmanager
def capture_residual_trace():
    """Observe real calls only; keep detached tensors and restore globals finally."""
    original_forward = residual.forward_causal_prefix
    original_predict = residual.predict_active_residual
    original_decode = residual.decode_active_future
    trace = {"forwards": []}
    def forward(net, x, frame_t, condition):
        trace["forwards"].append({"x": x.detach(), "time": frame_t.detach(),
            "condition": condition.detach(), "grad_enabled": torch.is_grad_enabled(),
            "inference_mode": torch.is_inference_mode_enabled()})
        return original_forward(net, x, frame_t, condition)
    def predict(*args, **kwargs):
        if "generated" in trace: raise RuntimeError("Expected one active prediction call")
        result = original_predict(*args, **kwargs)
        generated, prefix, velocity, _ = result
        trace.update(generated=generated.detach(), prefix=prefix.detach(), velocity=velocity.detach(),
                     prefix_requires_grad=prefix.requires_grad, prefix_is_inference=prefix.is_inference())
        return result
    def decode(vae, observed, prefix, generated):
        if "decoder" in trace: raise RuntimeError("Expected one active decode call")
        trace["decoder"] = {"observed": observed.detach(), "prefix": prefix.detach(),
            "generated": generated.detach(), "prefix_requires_grad": prefix.requires_grad}
        return original_decode(vae, observed, prefix, generated)
    residual.forward_causal_prefix, residual.predict_active_residual, residual.decode_active_future = forward, predict, decode
    try: yield trace
    finally:
        residual.forward_causal_prefix = original_forward
        residual.predict_active_residual = original_predict
        residual.decode_active_future = original_decode


@torch.no_grad()
def check_trace(trace, sample, condition, prior, step, metrics, total):
    """Verify actual generated prefix and new objective, without a control forward."""
    current = step % 2 + 1
    calls = trace["forwards"]
    if len(calls) != current or len(trace) != 7:
        raise RuntimeError("Wrong number of actual residual model/decode calls")
    if ([row["grad_enabled"] for row in calls] != ([True] if current == 1 else [False, True])
            or any(row["inference_mode"] for row in calls)
            or trace["prefix_requires_grad"] or trace["prefix_is_inference"]):
        raise RuntimeError("Generated past must be an ordinary detached no_grad tensor")
    device = trace["generated"].device
    seed = sample["initial_latent"].detach().to(device=device, dtype=torch.float32)
    p = prior.detach().to(device=device, dtype=torch.float32)
    c = condition.detach().to(device=device, dtype=torch.float32)
    for index, call in enumerate(calls, start=1):
        expected_prefix = trace["prefix"] if index == 2 else seed[:, :, :0]
        expected = torch.cat((seed, expected_prefix, p[:, :, index:index+1]), dim=2)
        times = expected.new_zeros(expected.shape[0], index+1); times[:, -1] = .5
        if not (torch.equal(call["x"], expected) and torch.equal(call["time"], times)
                and torch.equal(call["condition"], c[:, :index+1])):
            raise RuntimeError("DiT actual inputs differ from causal seed/generated-prefix/P/condition")
    decoder = trace["decoder"]
    if (decoder["prefix_requires_grad"] or not torch.equal(decoder["observed"], seed)
            or not torch.equal(decoder["prefix"], trace["prefix"])
            or not torch.equal(decoder["generated"], trace["generated"])):
        raise RuntimeError("VAE and DiT must share the same actual generated prefix")
    generated, velocity = trace["generated"], trace["velocity"]
    current_prior = p[:, :, current:current+1]
    identity_error = float((generated - (current_prior + .5*velocity)).abs().max())
    if identity_error != 0: raise RuntimeError("G=P+.5*v arithmetic changed")
    target = sample["target_latents"][:, :, current:current+1].detach().to(device=device, dtype=torch.float32)
    velocity_mse = (velocity - 2*(target-current_prior)).square().mean()
    latent_mse = (generated-target).square().mean()
    if not torch.isclose(velocity_mse, 4*latent_mse, rtol=2e-5, atol=2e-6):
        raise RuntimeError("New velocity objective is inconsistent with four times clean-latent MSE")
    expected_total = float(velocity_mse) + RGB_WEIGHT*metrics["rgb_loss"] + PERCEPTUAL_WEIGHT*metrics["perceptual_loss"]
    if (not np.isclose(float(velocity_mse), metrics["latent_velocity_loss"], rtol=1e-6, atol=1e-6)
            or not np.isclose(float(total), expected_total, rtol=2e-6, atol=2e-6)
            or metrics["rgb_weight"] != RGB_WEIGHT or metrics["perceptual_weight"] != PERCEPTUAL_WEIGHT
            or metrics["teacher_prefix"] or metrics["gaussian_noise_used"]):
        raise RuntimeError("Deterministic objective/weights/causal contract changed")
    return {"generated_identity_max_abs_error": identity_error, "clean_latent_mse": float(latent_mse),
        "velocity_vs_four_latent_mse_absolute_error": abs(float(velocity_mse)-4*float(latent_mse)),
        "total_arithmetic_absolute_error": abs(float(total)-expected_total),
        "actual_forward_grad_modes": [row["grad_enabled"] for row in calls],
        "actual_generated_prefix_detached": True, "dit_and_vae_prefix_equal": True,
        "extra_diagnostic_model_forwards": 0, "flow_parity_applicable": False}


def chosen_tasks(ids, inv):
    tasks = [{"global_step": step, "sample_id": sample_order(ids, step, 17),
              "current_slot": step % 2 + 1, "gaussian_noise_used": False} for step in STEPS]
    if any(inv["data_rows"][row["sample_id"]]["eval_partition"] != "train" for row in tasks):
        raise ValueError("Preflight may only read the two fixed training samples")
    return tasks


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data-run", "parent", "prior-cache", "out"): p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--metadata-only", action="store_true")
    return p


def main():
    args = parser().parse_args(); args.run = args.out / "unused-training-run"
    metric, identity = load_metric(ROOT / ".deps/miniworld")
    identity = {**identity, "device": "cuda", "training_compute": "FP32 forward with gradients to input only"}
    inv, get = data_access(args.data_run, "optimize")
    # Reuse only the immutable B1024 ancestry/data/prior validation and state
    # loader. The returned auxiliary objective is NOT this experiment's loss.
    validated, ids, parent, prior_inv = config_for(args, inv, identity)
    chosen = chosen_tasks(ids, inv)
    sources = {name: sha256(ROOT/name) for name in SOURCES}
    if args.metadata_only:
        print(json.dumps({"status": "passed", "cuda_initialized": torch.cuda.is_initialized(),
            "training_windows": len(ids), "chosen": chosen, "loss_kind": residual.LOSS_KIND,
            "parent_sha256": validated["warm_start"]["sha256"], "time": .5,
            "rgb_weight": RGB_WEIGHT, "perceptual_weight": PERCEPTUAL_WEIGHT,
            "flow_parity_applicable": False, "code_sha256": sources}), flush=True)
        return
    if args.out.exists() and any(args.out.iterdir()): raise FileExistsError("Use a new empty preflight directory")
    args.out.mkdir(parents=True, exist_ok=True)
    plan = {"schema": "miniworld-deterministic-residual-preflight-plan-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(), "command": shlex.join([sys.executable, *sys.argv]),
        "data_run": str(args.data_run.resolve()), "manifest_sha256": inv["manifest_sha256"],
        "cache_index_sha256": inv["cache_index_sha256"], "training_windows": len(ids), "steps": chosen,
        "parent": {k: validated["warm_start"][k] for k in ("path", "sha256", "training_provenance", "parent_lora_configuration")},
        "initialization": "Exact B1024 UVE,LoRA,Adam and Python/NumPy/Torch/CUDA RNG; two consecutive disposable updates",
        "base_sha256": validated["base_sha256"], "vae_sha256": sha256(VAE),
        "static_prior_cache": validated["static_prior_cache"], "code_sha256": sources,
        "objective": {"kind": residual.LOSS_KIND, "time": .5, "prediction": "G=P+.5*v",
            "velocity_loss": "MSE(v,2*(Y_current-P_current)) = 4*MSE(G,Y_current), modulo FP32 rounding; not flow matching",
            "rgb_weight": RGB_WEIGHT, "perceptual_weight": PERCEPTUAL_WEIGHT, "perceptual": identity,
            "prefix": "Slot2 generates G1 exactly once under no_grad, detaches it, and uses it for both DiT and VAE",
            "prior": "Frozen FP32 encoding of only current RGB repeated nine times; independent observed seed retained",
            "condition": "Latest observed UVE and causal CAN constant-speed .01 pose; no future observations",
            "decoder": "Original frozen FP32 Wan weights/scale, FP32 differentiable active decode, autocast disabled",
            "note": "Training uses evaluation LPIPS-Squeeze backbone; training loss does not demonstrate held-out success"},
        "policy": "Only two train payloads; no development/test payloads; no saved model checkpoint",
        "timing_scope": "Instrumented in-memory training step, excludes data/condition preparation and artifact IO; not inference latency"}
    atomic_json(args.out/"plan.json", plan); rows = []
    try:
        setup(); model, info = load_model(3, 256, 448, checkpointing=True)
        uve = inject_uve_conditioner(model); lora = inject_attention_lora(model, rank=8, alpha=8.)
        parameters = verify_trainable_set(model.net, uve, lora); optimizer = optimizer_for(uve, lora)
        from miniworld.vae.wan22_vae import Wan2_2_VAE
        vae = Wan2_2_VAE(vae_pth=str(VAE), dtype=torch.float32, device="cuda")
        vae.model.eval().requires_grad_(False); metric.to("cuda").eval().requires_grad_(False)
        inherit_parent(uve, lora, optimizer, parent)
        initialization = {"adapter": uve.state_dict(), "lora": lora.state_dict(),
                          "optimizer": optimizer.state_dict(), **capture_rng()}
        initialization_hashes = {key: state_digest(value) for key, value in initialization.items()}
        if any(initialization_hashes[key] != state_digest(parent[key]) for key in initialization):
            raise RuntimeError("Actual UVE/LoRA/Adam/RNG initialization differs from B1024")
        if not optimizer.state or any(int(v["step"]) != 1024 for v in optimizer.state.values()):
            raise RuntimeError("Parent optimizer was not restored at 1024")
        del parent, initialization
        model.net.train(); modules = (("base", model.net), ("vae", vae.model), ("lpips", metric))
        versions = frozen_signature(modules); before = frozen_state(modules, vae.scale)
        atomic_json(args.out/"initialization.json", {"actual_equals_parent": True,
            "state_sha256": initialization_hashes, "frozen_before": before})
        for task in chosen:
            step, sid = task["global_step"], task["sample_id"]
            sample = get(sid)
            if sample["partition"] != "train": raise ValueError("Nontraining sample reached preflight")
            prior = load_static_prior(args.prior_cache, prior_inv, sid)
            condition, motion = condition_for_motion(sample, rollout_frames=3, units_per_meter=.01)
            optimizer.zero_grad(set_to_none=True)
            trainable_before = {"uve": state_digest(uve.state_dict()), "lora": state_digest(lora.state_dict())}
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); started = time.perf_counter()
            with capture_residual_trace() as trace:
                loss, diagnostics = residual.deterministic_residual_loss(model.net, sample, condition, step=step,
                    static_prior=prior, vae=vae, perceptual=metric, time=.5,
                    rgb_weight=RGB_WEIGHT, perceptual_weight=PERCEPTUAL_WEIGHT)
            torch.cuda.synchronize(); forward_end = time.perf_counter()
            loss.backward(); torch.cuda.synchronize(); backward_end = time.perf_counter()
            uve_grad = gradient_summary(uve.parameters(), "UVE"); lora_grad = gradient_summary(lora.parameters(), "LoRA")
            check_frozen(modules, versions)
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            optimizer.step(); torch.cuda.synchronize(); completed = time.perf_counter()
            peak_allocated, peak_reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
            check_frozen(modules, versions)
            if any(int(v["step"]) != step+1 for v in optimizer.state.values()): raise RuntimeError("Unexpected Adam update count")
            trainable_after = {"uve": state_digest(uve.state_dict()), "lora": state_digest(lora.state_dict())}
            if any(trainable_before[k] == trainable_after[k] for k in trainable_before):
                raise RuntimeError("A trainable group did not change after the disposable update")
            checks = check_trace(trace, sample, condition, prior, step, diagnostics, loss.detach())
            inputs = {"observed_seed": sample["initial_latent"], "static_prior": prior,
                      "condition": condition, "observed_rgb": sample["rgb"][0]}
            outputs = {key: trace[key] for key in ("generated", "prefix", "velocity")}
            for index, call in enumerate(trace["forwards"], start=1):
                outputs.update({f"actual_dit_{index}_{key}": call[key] for key in ("x", "time", "condition")})
            artifact_hashes = {}
            for kind, values in (("inputs", inputs), ("outputs", outputs)):
                path = args.out/f"{sid}__{kind}.npz"
                atomic_npz(path, **{key: value.detach().cpu().numpy() for key, value in values.items()})
                artifact_hashes[kind] = {"path": path.name, "sha256": sha256(path),
                    "tensor_sha256": {key: tensor_sha(value) for key, value in values.items()}}
            row = {**task, **diagnostics, **checks, "total_loss": float(loss.detach()),
                "uve": uve_grad, "lora": lora_grad, "gradient_norm_before_clip": float(norm),
                "trainable_before_sha256": trainable_before, "trainable_after_sha256": trainable_after,
                "forward_seconds": forward_end-started, "backward_seconds": backward_end-forward_end,
                "gradient_checks_and_optimizer_seconds": completed-backward_end,
                "instrumented_step_seconds": completed-started, "peak_cuda_allocated_bytes": peak_allocated,
                "peak_cuda_reserved_bytes": peak_reserved, "source_cache_sha256": inv["cache_rows"][sid]["sha256"],
                "motion": motion, "artifacts": artifact_hashes, "frozen_parameters_unchanged": True}
            rows.append(row); atomic_json(args.out/"progress.json", {"status": "running", "completed": len(rows), "rows": rows})
            print(json.dumps(row), flush=True)
            del loss, condition, prior, sample, trace, inputs, outputs
        after = frozen_state(modules, vae.scale)
        if after != before: raise RuntimeError("A frozen parameter, buffer or VAE scale changed")
        for name, digest in sources.items():
            if sha256(ROOT/name) != digest: raise RuntimeError(f"Source changed during preflight: {name}")
        result = {"schema": "miniworld-deterministic-residual-preflight-v1", "status": "passed",
            "plan_sha256": sha256(args.out/"plan.json"), "rows": rows, "environment": environment(),
            "model_info": info, "initialization_sha256": sha256(args.out/"initialization.json"),
            "frozen_before_sha256": before["sha256"], "frozen_after_sha256": after["sha256"],
            "frozen_all_parameters_buffers_scale_unchanged": True, "training_only": True,
            "no_checkpoint_saved": True, "flow_parity_applicable": False,
            "completed_utc": datetime.now(timezone.utc).isoformat()}
        atomic_json(args.out/"results.json", result)
        print(json.dumps({"status": "passed", "output": str(args.out), "completed": len(rows)}), flush=True)
    except Exception as error:
        atomic_json(args.out/"results.json", {"schema": "miniworld-deterministic-residual-preflight-v1",
            "status": "failed", "plan_sha256": sha256(args.out/"plan.json"), "rows": rows,
            "error_type": type(error).__name__, "error": str(error), "traceback": traceback.format_exc(),
            "cuda_initialized": torch.cuda.is_initialized(), "no_checkpoint_saved": True})
        raise


if __name__ == "__main__": main()
