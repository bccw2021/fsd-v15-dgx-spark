"""Four old-dev windows: change only pose-condition matmul precision.

This is an inference-domain diagnostic, not retraining or an independent test.
All learned-model and FP32 VAE work retains the original backend flags. Only
condition construction temporarily changes CUDA matmul precision to IEEE.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import sys
import time

import numpy as np
import torch

from miniworld_runtime import ROOT, BASE, VAE, setup, sha256, environment
from miniworld_lora import LoRALinear, inject_attention_lora
from miniworld_motion_condition import condition_for_motion
from evaluate_miniworld_motion import MotionEngine, contact
from evaluate_miniworld_expanded import score_prediction, tensor_digest
from evaluate_miniworld_lora import atomic_npz, validate_candidate
from evaluate_miniworld_lora_ablations import (
    SOURCES as ABLATION_SOURCES, observed_input, condition_hashes, noise_for,
    generate_arm, sample_provenance,
)
from evaluate_miniworld_lora_olddev import OLD_RUN, olddev_rows, assert_olddev_disjoint
from prepare_miniworld_optimize_cache import inventory as training_inventory
from run_miniworld_motion import inventory as old_inventory, load_samples as old_load_samples
from train_miniworld_lora import checkpoint_training_info, assert_days_disjoint
from train_miniworld_matched import atomic_json
from summarize_miniworld_expanded import route_bootstrap

MODELS = ("frozen_base", "incumbent1000", "lora500")
PRECISIONS = ("default_cuda", "condition_ieee")
FIXED_IDS = ("02a4a0f0a246603a-000", "04d037eeb0329d0d-000",
             "3c79b8efa2775cef-000", "d30b1e6d7e596009-000")
METRICS = ("lpips", "ssim", "psnr_db")
SOURCES = tuple(dict.fromkeys((*ABLATION_SOURCES,
    "scripts/evaluate_miniworld_lora_olddev.py", "scripts/evaluate_miniworld_condition_precision.py")))


def backend_flags():
    """Do not mix the legacy allow_tf32 API with the new precision API."""
    return {"global_fp32_precision": torch.backends.fp32_precision,
            "cuda_matmul_fp32_precision": torch.backends.cuda.matmul.fp32_precision,
            "cudnn_conv_fp32_precision": torch.backends.cudnn.conv.fp32_precision,
            "NVIDIA_TF32_OVERRIDE": os.environ.get("NVIDIA_TF32_OVERRIDE")}


def set_matmul_precision(value):
    torch.backends.cuda.matmul.fp32_precision = value


@contextmanager
def condition_precision(mode):
    if mode not in PRECISIONS:
        raise ValueError("Unknown condition precision")
    original = backend_flags()
    try:
        if mode == "condition_ieee":
            set_matmul_precision("ieee")
        expected = {**original, "cuda_matmul_fp32_precision":
                    "ieee" if mode == "condition_ieee" else original["cuda_matmul_fp32_precision"]}
        if backend_flags() != expected:
            raise RuntimeError("Condition precision context changed unrelated flags")
        yield expected
    finally:
        set_matmul_precision(original["cuda_matmul_fp32_precision"])
        if backend_flags() != original:
            raise RuntimeError("Condition precision flags were not fully restored")


def select_old_windows(inv, reference_plan):
    rows = olddev_rows(inv)
    first = {}
    for sid, row in sorted(rows.items()):
        first.setdefault(row["route"], sid)
    chosen = tuple(sorted(first.values()))
    records = reference_plan.get("samples", [])
    if chosen != FIXED_IDS or tuple(r["sample_id"] for r in records) != FIXED_IDS:
        raise ValueError("Require diagnostics-v2's four fixed first old-dev windows")
    if len(records) != 4 or any(r["partition"] != "dev" or r["route"] != rows[r["sample_id"]]["route"] for r in records):
        raise ValueError("Diagnostic reference identity differs from old development")
    return {sid: rows[sid] for sid in chosen}


def check_condition_pair(pair):
    if set(pair) != set(PRECISIONS):
        raise ValueError("Both condition precision arms are required")
    a, b = (pair[k] for k in PRECISIONS)
    if tuple(a.shape) != (1, 3, 1105, 16, 28) or b.shape != a.shape:
        raise ValueError("Expected identical packed condition shapes")
    if a.dtype != torch.float32 or b.dtype != torch.float32 or a.device != b.device:
        raise ValueError("Conditions must share FP32 dtype and device")
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("Nonfinite condition")
    if not torch.equal(a[:, :, 720:], b[:, :, 720:]):
        raise ValueError("Precision control changed UVE or validity channels")
    error = (a[:, :, :720].double() - b[:, :, :720].double()).abs()
    bands = []
    for k in range(15):
        columns = [p * 180 + offset + axis * 15 + k
                   for p in range(4) for offset in (0, 45, 90, 135) for axis in range(3)]
        band = error[:, :, columns]
        bands.append({"frequency_index": k, "max_abs": float(band.max()), "mean_abs": float(band.mean())})
    return {"only_pose_channels_may_change": True, "uve_exact": True, "validity_exact": True,
            "pose_exact": bool(torch.equal(a[:, :, :720], b[:, :, :720])),
            "pose_max_abs": float(error.max()), "pose_mean_abs": float(error.mean()),
            "frequency_bands": bands}


def build_pair(sample, device="cuda"):
    source = observed_input(sample)
    original = backend_flags()
    pair, records = {}, {}
    for mode in PRECISIONS:
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        started = time.perf_counter()
        with condition_precision(mode) as flags, torch.autocast("cuda", enabled=False):
            condition, metadata = condition_for_motion(source, rollout_frames=3, fps=10.,
                units_per_meter=.01, feature_mode="correct", device=device)
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
        pair[mode] = condition
        records[mode] = {"condition_seconds": time.perf_counter() - started,
                         "construction_backend_flags": flags, "condition_metadata": metadata,
                         **condition_hashes(condition)}
    if backend_flags() != original:
        raise RuntimeError("Condition building leaked changed backend flags")
    if records[PRECISIONS[0]]["condition_metadata"] != records[PRECISIONS[1]]["condition_metadata"]:
        raise ValueError("Precision arms changed condition metadata")
    return pair, records, check_condition_pair(pair)


def model_condition(pair, model, precision):
    if model not in MODELS or precision not in PRECISIONS:
        raise ValueError("Unknown model/precision arm")
    value = pair[precision]
    return value[:, :, :720].contiguous() if model == "frozen_base" else value


def run_schedule(samples, prepare_model, execute):
    if tuple(s["sample_id"] for s in samples) != FIXED_IDS or any(s["partition"] != "dev" for s in samples):
        raise ValueError("Schedule accepts only the four fixed old-development samples")
    for model in MODELS:
        prepare_model(model)
        for index, sample in enumerate(samples):
            # Paired arms alternate order across windows, identically for each model.
            for precision in PRECISIONS[::1 if index % 2 == 0 else -1]:
                execute(sample, model, precision)


def summarize(rows):
    expected = {(sid, model, precision) for sid in FIXED_IDS for model in MODELS for precision in PRECISIONS}
    actual = [(r["sample_id"], r["model"], r["precision"]) for r in rows]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Incomplete/duplicate 24-row precision comparison")
    lookup = {key: row for key, row in zip(actual, rows)}
    for sid in FIXED_IDS:
        selected = [r for r in rows if r["sample_id"] == sid]
        if len({r["route"] for r in selected}) != 1 or len({r["noise_sha256"] for r in selected}) != 1:
            raise ValueError("Paired sample identity or noise changed")
        if any(r["partition"] != "dev" or r["cohort"] != "olddev4_fixed" or r["evaluated_frame_indices"] != list(range(1, 9)) for r in selected):
            raise ValueError("Wrong evaluation scope")
        if any(not np.isfinite(r[m]) for r in selected for m in METRICS):
            raise ValueError("Nonfinite quality metric")
    if len({r["route"] for r in rows}) != 4:
        raise ValueError("Require four distinct routes")
    means, paired = {}, {}
    for model in MODELS:
        means[model] = {precision: {m: float(np.mean([lookup[sid, model, precision][m] for sid in FIXED_IDS]))
                                   for m in METRICS} for precision in PRECISIONS}
        paired[model] = {}
        for metric in METRICS:
            deltas = {lookup[sid, model, PRECISIONS[0]]["route"]:
                      lookup[sid, model, PRECISIONS[1]][metric] - lookup[sid, model, PRECISIONS[0]][metric]
                      for sid in FIXED_IDS}
            paired[model][metric] = {**route_bootstrap(list(deltas.values()), samples=10000, seed=17), "per_route": deltas}
    return {"summary": means, "condition_ieee_minus_default_cuda": paired,
            "bootstrap": {"replicates": 10000, "seed": 17, "unit": "paired route"},
            "scope": "Four previously seen old-development windows, one per route; diagnostic only, not a quality gate",
            "overall_passed": False, "test_evaluated": False, "newdev_evaluated": False}


def preflight(args):
    inv = old_inventory(OLD_RUN)
    reference = args.data_run / "diagnostics-v2/plan.json"
    selected = select_old_windows(inv, json.loads(reference.read_text()))
    new_inv = training_inventory(args.data_run, partitions={"train"})  # Metadata only; no new-dev/test payload access.
    base_hash = sha256(BASE)
    candidate = validate_candidate(args.run / "training/checkpoint-500.pt", 500, args.run,
        new_inv, {r["recording_day"] for r in selected.values()}, base_hash)
    config = json.loads((args.run / "experiment-plan.json").read_text())["config"]
    if (config["loss_kind"], config["units_per_meter"], config["lora_rank"], config["lora_alpha"]) != ("original", .01, 8, 8.):
        raise ValueError("Require the original-loss rank-8 LoRA500 candidate")
    ancestry = assert_olddev_disjoint(candidate, olddev_rows(inv))
    incumbent_path = OLD_RUN / "training/checkpoint-1000.pt"
    incumbent = checkpoint_training_info(incumbent_path, base_hash)
    assert_days_disjoint(incumbent["training_recording_days"], {r["recording_day"] for r in olddev_rows(inv).values()})
    # Narrow inventory BEFORE invoking the old loader; exactly four payloads can be opened.
    samples = old_load_samples(OLD_RUN, {**inv, "data_rows": selected}, {"dev"})
    if tuple(s["sample_id"] for s in samples) != FIXED_IDS:
        raise ValueError("Old sample loader coverage changed")
    return inv, samples, {"candidate": candidate, "candidate_ancestry_disjointness": ancestry,
        "incumbent": incumbent, "incumbent_path": str(incumbent_path), "incumbent_sha256": sha256(incumbent_path),
        "base_sha256": base_hash, "vae_sha256": sha256(VAE),
        "new_training_manifest_sha256": new_inv["manifest_sha256"], "new_training_cache_index_sha256": new_inv["cache_index_sha256"],
        "reference_plan": str(reference), "reference_plan_sha256": sha256(reference)}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True, help="Original-loss LoRA run; checkpoint 500 is fixed")
    p.add_argument("--data-run", type=Path, required=True, help="Optimization run; training metadata and diagnostics-v2 plan only")
    p.add_argument("--out", type=Path, required=True)
    return p


@torch.inference_mode()
def main():
    args = parser().parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("Choose an empty new diagnostic directory")
    setup()
    inv, samples, provenance = preflight(args)
    original = backend_flags()
    if original["cuda_matmul_fp32_precision"] != "tf32" or original["NVIDIA_TF32_OVERRIDE"] == "0":
        raise ValueError("This diagnostic requires the observed default TF32 matmul context")
    records = [sample_provenance(s, inv) for s in samples]
    plan = {"schema": "miniworld-olddev-condition-precision-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": shlex.join([sys.executable, *sys.argv]), "cohort": "olddev4_fixed", "samples": records,
        "models": list(MODELS), "precisions": list(PRECISIONS), "scale": .01, "sampling_steps": 8, "cfg": 1.,
        "noise_seed": 17, "vae_dtype": "float32", "metric_frames": list(range(1, 9)),
        "old_manifest_sha256": inv["manifest_sha256"], "old_cache_index_sha256": inv["cache_index_sha256"],
        "provenance": provenance, "original_backend_flags": original,
        "precision_policy": "Only condition construction changes CUDA matmul tf32 to ieee; restore all backend flags before model/decoder inference",
        "model_policy": "Frozen base gets only 720 motion-pose channels at scale .01; incumbent/LoRA get the identical pose plus observed UVE/validity. Finish base and incumbent before LoRA injection.",
        "input_policy": "One shared Gaussian tensor and independently encoded current-frame seed per window; only observed fields can reach condition/sampler",
        "condition_reuse": "Construct each precision condition once per window, reuse across weights; report its full construction cost separately for every row",
        "warmup": "One default-condition 8-step rollout per weight configuration on the first fixed old-dev window; excluded from measured rows",
        "timing_scope": "Synchronized 8-step sampler plus FP32 streaming decode; condition construction separate; metrics/I/O excluded",
        "limitations": "Inference precision domain diagnostic only; no claim about original RE10K training backend precision or independent quality success",
        "code_sha256": {name: sha256(ROOT / name) for name in SOURCES}}
    args.out.mkdir(parents=True, exist_ok=True); atomic_json(args.out / "plan.json", plan)
    engine = MotionEngine(inv); engine.vae.dtype = torch.float32; engine.scale = .01
    if any(p.dtype != torch.float32 for p in engine.vae.model.parameters()):
        raise ValueError("Require original FP32 VAE weights")
    engine.register("motion", Path(provenance["incumbent_path"]), 1000, OLD_RUN)
    incumbent_state = engine.states["motion"]
    controlled, diagnostics, input_files = {}, {}, []
    for sample in samples:
        sid = sample["sample_id"]
        pair, condition_records, diagnostic = build_pair(sample)
        noise, noise_seed = noise_for(sample)
        controlled[sid] = (pair, condition_records, noise, noise_seed, tensor_digest(noise))
        diagnostics[sid] = diagnostic
        path = args.out / "inputs" / f"{sid}.npz"
        atomic_npz(path, **{mode: value.cpu().numpy() for mode, value in pair.items()},
                   gaussian_noise=noise.cpu().numpy(), initial_latent=sample["initial_latent"].numpy())
        input_files.append({"sample_id": sid, "file": str(path.relative_to(args.out)), "sha256": sha256(path),
                            "noise_seed": noise_seed, "noise_sha256": tensor_digest(noise), "conditions": condition_records})
        atomic_npz(args.out / "raw" / f"{sid}__truth.npz", truth=sample["rgb"].numpy())
    atomic_json(args.out / "conditions.json", {"samples": input_files, "diagnostics": diagnostics})
    rows, warmups = [], {}
    lora_installed = False

    def prepare_model(model):
        nonlocal lora_installed
        if backend_flags() != original:
            raise RuntimeError("Inference precision differs from original")
        if model != "lora500":
            if lora_installed or any(isinstance(m, LoRALinear) for m in engine.model.modules()):
                raise ValueError("Baseline contaminated by installed LoRA")
            engine.states["motion"] = incumbent_state
        else:
            candidate = provenance["candidate"]
            if sha256(candidate["path"]) != candidate["sha256"]:
                raise ValueError("Candidate changed before loading")
            cfg = candidate["lora_configuration"]
            lora = inject_attention_lora(engine.model, rank=cfg["rank"], alpha=cfg["alpha"])
            if lora.configuration() != cfg:
                raise ValueError("Installed LoRA contract differs")
            state = torch.load(candidate["path"], map_location="cpu", weights_only=True)
            lora.load_state_dict(state["lora"], strict=True)
            engine.states["motion"] = state["adapter"]; lora_installed = True
        engine.active = None; engine.model.eval()
        sample = samples[0]; pair, condition_records, noise, _, noise_hash = controlled[sample["sample_id"]]
        _, _, warmups[model] = generate_arm(engine, observed_input(sample), model_condition(pair, model, PRECISIONS[0]), noise)
        if tensor_digest(noise) != noise_hash or any(condition_hashes(pair[p]) != {k: condition_records[p][k] for k in condition_hashes(pair[p])} for p in PRECISIONS):
            raise RuntimeError("Warmup mutated controlled conditions/noise")

    with (args.out / "rows.jsonl").open("x") as log:
        def execute(sample, model, precision):
            sid = sample["sample_id"]; pair, condition_records, noise, noise_seed, noise_hash = controlled[sid]
            condition = model_condition(pair, model, precision)
            hashes = condition_hashes(condition)
            expected = condition_records[precision]
            if tensor_digest(noise) != noise_hash or hashes["pose_sha256"] != expected["pose_sha256"]:
                raise RuntimeError("Prepared noise/pose changed before inference")
            if model != "frozen_base" and hashes["condition_sha256"] != expected["condition_sha256"]:
                raise RuntimeError("Prepared UVE condition changed before inference")
            if backend_flags() != original:
                raise RuntimeError("Condition-only precision change escaped into inference")
            prediction, latents, timing = generate_arm(engine, observed_input(sample), condition, noise)
            if backend_flags() != original or condition_hashes(condition) != hashes or tensor_digest(noise) != noise_hash:
                raise RuntimeError("Inference mutated controlled backend flags/condition/noise")
            mode = model + "__" + precision
            path = args.out / "raw" / f"{sid}__{mode}.npz"
            atomic_npz(path, prediction=prediction, latents=latents.numpy())
            row = {**{k: sample[k] for k in ("sample_id", "route", "partition", "split", "recording_day")},
                "cohort": "olddev4_fixed", "model": model, "precision": precision, "mode": mode,
                **score_prediction(engine.metric, prediction, sample["rgb"].numpy()), **timing, **hashes,
                "noise_seed": noise_seed, "noise_sha256": noise_hash, "observed_seed_sha256": tensor_digest(sample["initial_latent"]),
                "condition_seconds": condition_records[precision]["condition_seconds"],
                "condition_metadata": {**condition_records[precision]["condition_metadata"], "feature_mode": "none" if model == "frozen_base" else "correct"},
                "construction_backend_flags": condition_records[precision]["construction_backend_flags"],
                "inference_backend_flags": original, "raw_file": str(path.relative_to(args.out)), "raw_sha256": sha256(path)}
            rows.append(row); log.write(json.dumps(row) + "\n"); log.flush()
            progress = {"completed_rows": len(rows), "total_rows": 24, "last": {k: row[k] for k in ("sample_id", "mode", "lpips", "ssim")}}
            atomic_json(args.out / "progress.json", progress); print(json.dumps(progress), flush=True)
        run_schedule(samples, prepare_model, execute)
    previews = []
    for sample in samples:
        sid = sample["sample_id"]; arrays = {"truth": sample["rgb"].numpy()}
        for model in MODELS:
            for precision in PRECISIONS:
                mode = model + "__" + precision
                with np.load(args.out / "raw" / f"{sid}__{mode}.npz", allow_pickle=False) as data:
                    arrays[mode] = data["prediction"]
        path = args.out / f"{sid}-contact.png"; contact(path, arrays)
        previews.append({"sample_id": sid, "file": path.name, "sha256": sha256(path)})
    for name, digest in plan["code_sha256"].items():
        if sha256(ROOT / name) != digest:
            raise ValueError("Evaluation source changed: " + name)
    for path, digest in ((provenance["candidate"]["path"], provenance["candidate"]["sha256"]),
                         (provenance["incumbent_path"], provenance["incumbent_sha256"]),
                         (BASE, provenance["base_sha256"]), (VAE, provenance["vae_sha256"])):
        if sha256(path) != digest:
            raise ValueError("Model weights changed during diagnostic")
    if backend_flags() != original:
        raise RuntimeError("Original backend flags not preserved")
    atomic_json(args.out / "results.json", {"status": "complete", "plan": plan, "plan_sha256": sha256(args.out / "plan.json"),
        **summarize(rows), "rows": rows, "condition_diagnostics": diagnostics, "input_files": input_files,
        "previews": previews, "warmups": warmups, "metric": engine.metric_identity, "environment": environment()})
    atomic_json(args.out / "progress.json", {"stage": "complete", "completed_rows": 24, "total_rows": 24,
        "overall_passed": False, "test_evaluated": False, "newdev_evaluated": False})


if __name__ == "__main__":
    main()
