"""Paired new-dev-only causal static-prior starts; no test access or success gate.

Only one current RGB observation is sent to the prior encoder. The future video
is used solely by metrics after prediction. Reused reference timings are
historical; additional static-prior encoding is measured once per window and
charged in full to each stand-alone low-noise inference alternative.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import sys
import time

import numpy as np
import torch

from miniworld_runtime import ROOT, BASE, VAE, environment, setup, sha256
from miniworld_lora import inject_attention_lora
from miniworld_causal_warm_start import encode_observed_static_prior, sample_causal_warm_start
from evaluate_miniworld_lora import BASELINES, EVAL_SOURCES, atomic_npz, validate_candidate
from evaluate_miniworld_lora_extension import validate_reference, safe_raw, copy_verified
from evaluate_miniworld_lora_ablations import (newdev_ids, require_dev, observed_input,
    build_condition, condition_hashes, noise_for, sample_provenance)
from evaluate_miniworld_lora_speed import numerical_comparison, stream_timing
from evaluate_miniworld_motion import MotionEngine, contact
from evaluate_miniworld_expanded import score_prediction, tensor_digest
from prepare_miniworld_optimize_cache import inventory, load_sample
from train_miniworld_lora import checkpoint_training_info
from train_miniworld_matched import atomic_json
from summarize_miniworld_expanded import route_bootstrap

START_TIMES = (.25, .5, .75, 1.)
LOW_TIMES = START_TIMES[:-1]
PRIOR_MODE = "static_prior_decode"
METRICS = ("lpips", "ssim", "psnr_db")
SOURCES = tuple(dict.fromkeys((*EVAL_SOURCES,
    "scripts/evaluate_miniworld_lora_extension.py", "scripts/evaluate_miniworld_lora_ablations.py",
    "scripts/evaluate_miniworld_lora_speed.py", "scripts/summarize_miniworld_expanded.py",
    "scripts/miniworld_causal_warm_start.py", "scripts/miniworld_sequential_fast.py",
    "scripts/evaluate_miniworld_lora_warm_start.py")))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--data-run", type=Path, required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--scale", type=float, choices=(.01, 0.), required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    return p


def read_reference(directory, run, inv, sample_ids, incumbent, candidate, scale):
    """Bind an audited main reference, including its same-checkpoint t=1 arm."""
    reference = validate_reference(directory, run, inv, sample_ids, incumbent)
    directory = Path(reference["directory"])
    results = json.loads((directory / "results.json").read_text())
    audit = json.loads((directory / "audit.json").read_text())
    plan = results["plan"]
    if scale not in plan["scales"] or not any(row["step"] == candidate["step"]
            and row["sha256"] == candidate["sha256"] for row in plan["checkpoints"]):
        raise ValueError("Reference does not contain the requested checkpoint and scale")
    mode = f"lora{candidate['step']}_scale{float(scale)}"
    selected = [row for row in results["rows"] if row["mode"] == mode]
    if sorted(row["sample_id"] for row in selected) != sorted(sample_ids):
        raise ValueError("Same-checkpoint reference is incomplete or duplicate")
    baselines = {(row["sample_id"], row["mode"]): row for row in reference["baseline_rows"]}
    files = {(row["sample_id"], row["mode"]): row for row in results["raw_files"]}
    selected_map = {}
    for row in selected:
        sid = row["sample_id"]; source = inv["data_rows"][sid]
        if row["partition"] != "dev" or any(row[key] != source[key] for key in ("route", "recording_day")):
            raise ValueError("Reference candidate is not the same new-development window")
        if row["evaluated_frame_indices"] != list(range(1, 9)):
            raise ValueError("Reference metrics must exclude frame zero")
        if row["noise_sha256"] != baselines[sid, "incumbent"]["noise_sha256"]:
            raise ValueError("Reference candidate Gaussian noise differs from its baseline")
        if row["condition_metadata"]["units_per_meter"] != scale or row["condition_metadata"]["feature_mode"] != "correct":
            raise ValueError("Reference candidate condition differs")
        raw = files[sid, mode]; path = safe_raw(directory, row["raw_file"])
        if (raw["file"] != row["raw_file"] or sha256(path) != row["raw_sha256"]
                or raw["sha256"] != row["raw_sha256"]
                or audit["raw_artifact_sha256"].get(row["raw_file"]) != row["raw_sha256"]):
            raise ValueError("Same-checkpoint reference raw bytes differ from audit")
        selected_map[sid] = copy.deepcopy(row)
        reference["raw_files"].append({"file": row["raw_file"], "sha256": row["raw_sha256"]})
    reference.update(candidate_mode=mode, candidate_rows=selected_map)
    return reference


def current_rgb(sample):
    """The sole RGB observation passed to inference is index zero, never a clip."""
    require_dev(sample)
    frame = sample["rgb"][0]
    if not isinstance(frame, torch.Tensor) or frame.dtype != torch.uint8 or tuple(frame.shape) != (256, 448, 3):
        raise ValueError("Expected one current uint8 256x448 RGB observation")
    return frame.detach().clone()


def prior_contract(prior, seed):
    expected = (1, 48, 3, 16, 28)
    if tuple(prior.shape) != expected or tuple(seed.shape) != (1, 48, 1, 16, 28):
        raise ValueError("Static prior or independent observed seed shape differs")
    if prior.dtype != torch.float32 or seed.dtype != torch.float32 or not torch.isfinite(prior).all():
        raise ValueError("Static prior and cached seed must retain finite FP32 values")
    error = float((prior[:, :, :1] - seed).abs().max())
    if not np.isfinite(error) or error > .02:
        raise ValueError(f"Static prior violated seed causality: maximum latent error {error}")
    return {"prior_sha256": tensor_digest(prior), "observed_seed_sha256": tensor_digest(seed),
        "prior_seed_max_abs_error": error, "seed_causality_tolerance": .02,
        "seed_source": "Independent cached encoding of the current observation, never replaced by prior frame zero"}


def initialization_hashes(seed, noise, prior, t0):
    if t0 not in START_TIMES:
        raise ValueError("Only the fixed four start-noise times are permitted")
    if t0 != 1. and prior is None:
        raise ValueError("Low noise time requires the observed static prior")
    mixed = noise.detach().clone().to(seed.dtype) if t0 == 1. else (
        (1 - t0) * prior.detach().to(seed.dtype) + t0 * noise.detach().to(seed.dtype))
    before = tensor_digest(mixed)
    mixed[:, :, :1] = seed
    return {"mixed_initialization_sha256_before_seed_clamp": before,
        "mixed_initialization_sha256_after_seed_clamp": tensor_digest(mixed),
        "noise_sha256": tensor_digest(noise), "observed_seed_sha256": tensor_digest(seed),
        "prior_sha256": None if prior is None else tensor_digest(prior)}


def require_exact_reference(pred, latents, reference, sid):
    row = reference["candidate_rows"][sid]
    path = safe_raw(reference["directory"], row["raw_file"])
    if sha256(path) != row["raw_sha256"]:
        raise ValueError("Reference candidate changed before parity check")
    with np.load(path, allow_pickle=False) as values:
        comparison = numerical_comparison(pred, latents, values["prediction"], values["latents"])
    if not comparison["rgb_exact"] or not comparison["latent_exact"]:
        raise ValueError("t0=1 GPU reference parity failed: " + json.dumps(comparison))
    return comparison


def run_controls(samples, *, verify_reference, encode_prior, decode_prior, generate_low, record):
    """Parity must succeed before a single static prior or low-t0 arm is run."""
    if not samples:
        raise ValueError("Empty development cohort")
    for sample in samples:
        require_dev(sample)
    parity = verify_reference(samples[0])
    if parity.get("rgb_exact") is not True or parity.get("latent_exact") is not True:
        raise ValueError("Exact original-reference parity is required before low-noise evaluation")
    for sample in samples:
        prior, metadata = encode_prior(sample)
        record(sample, PRIOR_MODE, *decode_prior(sample, prior, metadata))
        for t0 in LOW_TIMES:
            record(sample, f"t0_{t0}", *generate_low(sample, prior, metadata, t0))
    return parity


def convert_output(pieces, latents):
    rgb = torch.cat(pieces, dim=2)[0].permute(1, 2, 3, 0).clamp(-1, 1)
    if not torch.isfinite(rgb).all() or not torch.isfinite(latents).all():
        raise ValueError("Nonfinite warm-start generation")
    prediction = ((rgb + 1) * 127.5).round().byte().cpu().numpy()
    latent_array = latents.detach().float().cpu().numpy()
    if prediction.shape != (9, 256, 448, 3) or latent_array.shape != (1, 48, 3, 16, 28):
        raise ValueError("Unmodified nine-frame RGB/three-latent output required")
    return prediction, latent_array


@torch.inference_mode()
def generate_warm(engine, source, condition, noise, prior, t0):
    """Only an allowlisted observation dictionary enters the sampler."""
    source = observed_input(source)
    if engine.vae.dtype != torch.float32:
        raise ValueError("Warm-start controls require FP32 VAE decoding")
    from miniworld.vae.codec import StreamingVAEDecoder
    seed = source["initial_latent"].to("cuda")
    hashes = initialization_hashes(seed, noise, prior, t0)
    condition_before = condition_hashes(condition)
    decoder = StreamingVAEDecoder(engine.vae)
    pieces, chunks, ready, sampler_chunks = [], [], [], []

    def on_chunk(latent, record):
        torch.cuda.synchronize(); began = time.perf_counter()
        with torch.autocast("cuda", enabled=False):
            pieces.append(decoder.step(latent.float()))
        torch.cuda.synchronize(); now = time.perf_counter()
        chunks.append(now - began); ready.append(now - started); sampler_chunks.append(record["chunk_seconds"])

    decoder.begin(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    started = time.perf_counter()
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = sample_causal_warm_start(engine.model.net, seed, condition,
                gaussian_noise=noise, static_prior=prior, start_noise_time=t0, steps=8,
                cfg_scale=1., chunk_size=2, timestep_shift=engine.model.timestep_shift, on_chunk=on_chunk)
    finally:
        decoder.end()
    torch.cuda.synchronize(); elapsed = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated()
    prediction, latent_array = convert_output(pieces, result.latents)
    if hashes != initialization_hashes(seed, noise, prior, t0) or condition_before != condition_hashes(condition):
        raise ValueError("Warm-start sampler changed fixed inference inputs")
    if not torch.equal(result.latents[:, :, :1], seed):
        raise ValueError("Sampler replaced the independent observed seed")
    return prediction, latent_array, {**stream_timing(elapsed, chunks, ready, sampler_chunks),
        **hashes, **condition_before, "peak_cuda_allocated_bytes": peak,
        "start_noise_time": t0, "sampling_steps": 8, "cfg": 1., "vae_dtype": "float32", "sampler": result.metadata}


@torch.inference_mode()
def decode_static_prior(engine, prior):
    from miniworld.vae.codec import StreamingVAEDecoder
    if engine.vae.dtype != torch.float32:
        raise ValueError("Static prior control requires FP32 decoding")
    decoder = StreamingVAEDecoder(engine.vae); pieces, chunks, ready = [], [], []
    digest = tensor_digest(prior)
    decoder.begin(); torch.cuda.synchronize(); started = time.perf_counter()
    try:
        for start, end in ((0, 2), (2, 3)):
            torch.cuda.synchronize(); began = time.perf_counter()
            with torch.autocast("cuda", enabled=False):
                pieces.append(decoder.step(prior[:, :, start:end].float()))
            torch.cuda.synchronize(); now = time.perf_counter()
            chunks.append(now - began); ready.append(now - started)
    finally:
        decoder.end()
    torch.cuda.synchronize(); elapsed = time.perf_counter() - started
    pred, latent_array = convert_output(pieces, prior)
    if tensor_digest(prior) != digest:
        raise ValueError("Static decoder mutated the prior")
    return pred, latent_array, {**stream_timing(elapsed, chunks, ready, [0., 0.]),
        "prior_sha256": digest, "sampling_steps": 0, "cfg": None, "vae_dtype": "float32",
        "initialization": "Direct decode of the unmodified encoded static prior, including its own first latent"}


def summarize(rows, samples, reference_mode):
    modes = (*BASELINES, reference_mode, PRIOR_MODE, *(f"t0_{t0}" for t0 in LOW_TIMES))
    lookup = {(row["sample_id"], row["mode"]): row for row in rows}
    expected = {(sample["sample_id"], mode) for sample in samples for mode in modes}
    if len(lookup) != len(rows) or set(lookup) != expected:
        raise ValueError("Missing, extra or duplicate paired warm-start rows")
    identities = {sample["sample_id"]: sample for sample in samples}
    for row in rows:
        require_dev(row)
        if any(row[key] != identities[row["sample_id"]][key] for key in ("route", "recording_day")):
            raise ValueError("Warm-start row changed cohort identity")
        if row["evaluated_frame_indices"] != list(range(1, 9)) or any(not np.isfinite(row[key]) for key in METRICS):
            raise ValueError("Metrics require finite future frames 1..8 only")
        if row["mode"] in (PRIOR_MODE, *(f"t0_{t0}" for t0 in LOW_TIMES)):
            timing_keys = ("generation_seconds", "prior_encode_seconds", "condition_seconds",
                "standalone_inference_seconds_including_prior_encode")
            if any(not np.isfinite(row[key]) or row[key] < 0 for key in timing_keys):
                raise ValueError("New inference costs must be finite and nonnegative")
            charged = row["prior_encode_seconds"] + row["condition_seconds"] + row["generation_seconds"]
            if abs(charged - row["standalone_inference_seconds_including_prior_encode"]) > 1e-9:
                raise ValueError("Each alternative must charge its complete prior encoding cost")
            if row["prior_seed_max_abs_error"] > .02:
                raise ValueError("Prior seed causality bound was exceeded")
            if row["mode"] != PRIOR_MODE and (row["sampling_steps"], row["cfg"], row["vae_dtype"],
                    row["start_noise_time"]) != (8, 1., "float32", float(row["mode"][3:])):
                raise ValueError("Fixed low-noise sampling contract changed")
    for sid in identities:
        lows = [lookup[sid, f"t0_{t0}"] for t0 in LOW_TIMES]
        for key in ("noise_sha256", "condition_sha256", "prior_sha256", "observed_seed_sha256"):
            if len({row[key] for row in lows}) != 1 or lows[0][key] is None:
                raise ValueError("Low-noise arms changed their paired inference inputs")
        if lows[0]["noise_sha256"] != lookup[sid, reference_mode]["noise_sha256"]:
            raise ValueError("Low-noise arms differ from reference Gaussian")
        if lows[0]["prior_sha256"] != lookup[sid, PRIOR_MODE]["prior_sha256"]:
            raise ValueError("Static control and low-noise arms used different priors")
    routes = sorted({sample["route"] for sample in samples})
    route_means = {mode: {route: {metric: float(np.mean([r[metric] for r in rows
        if r["route"] == route and r["mode"] == mode])) for metric in METRICS} for route in routes} for mode in modes}
    means = {mode: {metric: float(np.mean([route_means[mode][route][metric] for route in routes]))
        for metric in METRICS} for mode in modes}
    comparisons = {}
    for mode in (PRIOR_MODE, *(f"t0_{t0}" for t0 in LOW_TIMES)):
        comparisons[mode] = {}
        for other in (*BASELINES, reference_mode, *(() if mode == PRIOR_MODE else (PRIOR_MODE,))):
            comparisons[mode][other] = {metric: {**route_bootstrap([
                route_means[mode][route][metric] - route_means[other][route][metric] for route in routes],
                samples=10000, seed=17), "per_route": {route: route_means[mode][route][metric] - route_means[other][route][metric]
                for route in routes}} for metric in METRICS}
    timings = {}
    for mode in (PRIOR_MODE, *(f"t0_{t0}" for t0 in LOW_TIMES)):
        selected = [row for row in rows if row["mode"] == mode]
        keys = ("generation_seconds", "prior_encode_seconds", "condition_seconds",
                "standalone_inference_seconds_including_prior_encode")
        timings[mode] = {key: {"p50": float(np.median([r[key] for r in selected])),
            "p95": float(np.percentile([r[key] for r in selected], 95)),
            "max": float(max(r[key] for r in selected))} for key in keys}
    return {"summary": means, "per_route": route_means, "paired_differences": comparisons,
        "timing_seconds": timings, "bootstrap_draws": 10000, "bootstrap_seed": 17,
        "aggregation": "Future frames 1..8 per window, paired windows within four equally weighted routes",
        "limitations": "Four-route development bootstrap only. Reused reference timings are historical and have a different RGB conversion boundary; no cross-session speed claim.",
        "test_evaluated": False, "overall_passed": False}


@torch.inference_mode()
def main():
    args = parser().parse_args()
    if args.step <= 0:
        raise ValueError("Positive checkpoint step required")
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("Preserve earlier artifacts; choose a fresh output directory")
    setup(); inv = inventory(args.data_run, partitions={"dev"})
    sample_ids = newdev_ids(inv, json.loads(Path(inv["manifest_path"]).read_text()))
    candidate = validate_candidate(args.run / f"training/checkpoint-{args.step}.pt", args.step,
        args.run, inv, {inv["data_rows"][sid]["recording_day"] for sid in sample_ids}, sha256(BASE))
    incumbent = checkpoint_training_info(ROOT / "runs/miniworld-motion-20261207/training/checkpoint-1000.pt", sha256(BASE))
    reference = read_reference(args.reference, args.run, inv, sample_ids, incumbent, candidate, args.scale)
    if sha256(VAE) != inv["cache_index"]["identity"]["vae_sha256"]:
        raise ValueError("Frozen VAE differs from cached data")
    samples = [load_sample(args.data_run, inv, sid) for sid in sample_ids]
    provenance = [sample_provenance(sample, inv) for sample in samples]
    preview_ids = [next(s["sample_id"] for s in samples if s["route"] == route)
        for route in sorted({sample["route"] for sample in samples})]
    plan = {"schema": "miniworld-lora-causal-warm-start-dev-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": shlex.join([sys.executable, *sys.argv]), "cohort": "newdev32", "samples": provenance,
        "manifest_sha256": inv["manifest_sha256"], "cache_index_sha256": inv["cache_index_sha256"],
        "candidate": candidate, "scale": args.scale, "start_noise_times": list(START_TIMES),
        "sampling_steps": 8, "cfg": 1., "vae_dtype": "float32", "seed": 17, "metric_frames": list(range(1, 9)),
        "reference": {key: reference[key] for key in ("directory", "audit_sha256", "plan_sha256", "results_sha256", "rows_sha256", "candidate_mode")},
        "reference_policy": "Reuse full baseline and same-checkpoint t0=1 rows/raw bytes; their times are historical. First sorted dev window must regenerate t0=1 with exact latent/RGB parity before any prior encoding.",
        "prior_policy": "Only current RGB repeated nine times, encoded once per window in original FP32 VAE before decoder.begin. Independent cached seed remains clamped; prior seed max error <= .02. Future labels never enter inference.",
        "query_policy": "Actual query offsets remain 0,.1,...,.8 seconds at every t0; noise time is not camera time",
        "timing_scope": "New generation synchronized sampler+FP32 streaming decode, excluding RGB concatenation/conversion/CPU transfer, metrics and I/O. Prior encode and condition costs recorded separately and each charged in full to stand-alone low-t0 inference; evaluation reuses one encode across three alternatives.",
        "preview_ids": preview_ids, "bootstrap_draws": 10000, "bootstrap_seed": 17,
        "code_sha256": {name: sha256(ROOT / name) for name in SOURCES}}
    args.out.mkdir(parents=True, exist_ok=True); atomic_json(args.out / "plan.json", plan)
    for raw in reference["raw_files"]:
        copy_verified(safe_raw(reference["directory"], raw["file"]), args.out / raw["file"], raw["sha256"])
    rows = []
    for original in [*reference["baseline_rows"], *reference["candidate_rows"].values()]:
        row = copy.deepcopy(original); row.setdefault("split", "val")
        row.update(measurement_origin="copied_from_audited_reference", generation_timing_is_current_run=False,
            reference_provenance=plan["reference"])
        if row["mode"] == reference["candidate_mode"]:
            row["start_noise_time"] = 1.
        rows.append(row)
    engine = MotionEngine(inv); engine.vae.dtype = torch.float32
    if engine.metric_identity != reference["metric"]:
        raise ValueError("Metric identity differs from audited reference")
    cfg = candidate["lora_configuration"]
    lora = inject_attention_lora(engine.model, rank=cfg["rank"], alpha=cfg["alpha"])
    if lora.configuration() != cfg or sha256(candidate["path"]) != candidate["sha256"]:
        raise ValueError("Candidate/installed LoRA changed")
    state = torch.load(candidate["path"], map_location="cpu", weights_only=True)
    lora.load_state_dict(state["lora"], strict=True)
    engine.states["motion"] = state["adapter"]; engine.active = None
    engine.activate("motion"); engine.model.eval()
    prepared = {}; encoder_records = []; parity_records = []

    def inputs(sample):
        sid = sample["sample_id"]
        if sid not in prepared:
            source = observed_input(sample)
            torch.cuda.synchronize(); began = time.perf_counter()
            condition, meta = build_condition(source, "correct", args.scale)
            torch.cuda.synchronize(); condition_seconds = time.perf_counter() - began
            if meta["query_offsets_s"] != [i/10 for i in range(9)]:
                raise ValueError("Camera query time changed with noise time")
            noise, noise_seed = noise_for(source)
            if tensor_digest(noise) != reference["candidate_rows"][sid]["noise_sha256"]:
                raise ValueError("Fixed Gaussian differs from audited reference")
            prepared[sid] = (source, condition, noise, {"condition_seconds": condition_seconds,
                "condition_metadata": meta, "noise_seed": noise_seed, **condition_hashes(condition)})
        return prepared[sid]

    def verify(sample):
        source, condition, noise, meta = inputs(sample)
        pred, latents, timing = generate_warm(engine, source, condition, noise, None, 1.)
        comparison = require_exact_reference(pred, latents, reference, sample["sample_id"])
        path = args.out / "parity-t1-first-window.npz"; atomic_npz(path, prediction=pred, latents=latents)
        record = {"sample_id": sample["sample_id"], **comparison, **meta, **timing,
            "role": "First-use exactness gate, excluded from measured low-t0 rows", "raw_file": path.name, "raw_sha256": sha256(path)}
        parity_records.append(record); atomic_json(args.out / "parity.json", record)
        return comparison

    def encode(sample):
        source, _, _, condition_meta = inputs(sample)
        observed = current_rgb(sample)
        torch.cuda.synchronize(); began = time.perf_counter()
        with torch.autocast("cuda", enabled=False):
            prior, prior_meta = encode_observed_static_prior(engine.vae, observed)
        torch.cuda.synchronize(); elapsed = time.perf_counter() - began
        prior_meta.update(prior_contract(prior, source["initial_latent"].to("cuda")))
        prior_meta.update(sample_id=sample["sample_id"], prior_encode_seconds=elapsed,
            encode_count_for_window=1, **condition_meta)
        path = args.out / "priors" / f"{sample['sample_id']}.npz"
        atomic_npz(path, static_prior=prior.detach().cpu().numpy())
        prior_meta.update(prior_file=str(path.relative_to(args.out)), prior_file_sha256=sha256(path))
        encoder_records.append(prior_meta); atomic_json(args.out / "prior-encodings.json", encoder_records)
        return prior, prior_meta

    def static(sample, prior, meta):
        pred, latents, timing = decode_static_prior(engine, prior)
        return pred, latents, {**meta, **timing,
            "condition_seconds": 0., "condition_used": False,
            "standalone_inference_seconds_including_prior_encode": meta["prior_encode_seconds"] + timing["generation_seconds"]}

    def low(sample, prior, meta, t0):
        source, condition, noise, condition_meta = inputs(sample)
        pred, latents, timing = generate_warm(engine, source, condition, noise, prior, t0)
        return pred, latents, {**meta, **condition_meta, **timing, "condition_used": True,
            "standalone_inference_seconds_including_prior_encode": meta["prior_encode_seconds"] + condition_meta["condition_seconds"] + timing["generation_seconds"]}

    with (args.out / "rows.jsonl").open("x") as log:
        for row in rows:
            log.write(json.dumps(row) + "\n")
        log.flush()

        def record(sample, mode, prediction, latents, timing):
            path = args.out / "raw" / f"{sample['sample_id']}__{mode}.npz"
            atomic_npz(path, prediction=prediction, latents=latents)
            row = {**{key: sample[key] for key in ("sample_id", "route", "recording_day", "partition", "split")},
                "mode": mode, **score_prediction(engine.metric, prediction, sample["rgb"].numpy()), **timing,
                "measurement_origin": "generated_in_this_warm_start_evaluation", "generation_timing_is_current_run": True,
                "raw_file": str(path.relative_to(args.out)), "raw_sha256": sha256(path)}
            rows.append(row); log.write(json.dumps(row) + "\n"); log.flush()
            progress = {"rows": len(rows), "expected_rows": 256, "reused_rows": 128,
                "last": {key: row[key] for key in ("sample_id", "mode", "lpips", "ssim")}}
            atomic_json(args.out / "progress.json", progress); print(json.dumps(progress), flush=True)
            if mode == "t0_0.75":
                del prepared[sample["sample_id"]]

        run_controls(samples, verify_reference=verify, encode_prior=encode,
            decode_prior=static, generate_low=low, record=record)
    summary = summarize(rows, samples, reference["candidate_mode"])
    for sid in preview_ids:
        with np.load(args.out / "raw" / f"{sid}__truth.npz", allow_pickle=False) as values:
            arrays = {"truth": values["truth"].copy()}
        for mode in ("repeat_current", reference["candidate_mode"], PRIOR_MODE, *(f"t0_{t0}" for t0 in LOW_TIMES)):
            with np.load(args.out / "raw" / f"{sid}__{mode}.npz", allow_pickle=False) as values:
                arrays[mode] = values["prediction"].copy()
        contact(args.out / f"{sid}-contact.png", arrays)
    atomic_json(args.out / "results.json", {"plan": plan, "rows": rows, **summary,
        "parity": parity_records, "prior_encodings": encoder_records,
        "metric": engine.metric_identity, "environment": environment(),
        "raw_files": [{"file": row["raw_file"], "sha256": row["raw_sha256"],
            "sample_id": row["sample_id"], "mode": row["mode"]} for row in rows],
        "reference_timings_are_historical": True, "selection_is_final_test_authorization": False})
    print(json.dumps(summary["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
