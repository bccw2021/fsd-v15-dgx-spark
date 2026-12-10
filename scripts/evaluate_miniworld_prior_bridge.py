"""Audited warm-reference versus paired low-t/bridge adaptation on newdev32.

This is a development diagnostic, never a final test gate. The 256 historical
warm rows are copied byte-for-byte at the raw-artifact level; only 64 new rows
are generated. Each arm is charged the complete newly measured prior encoding
and condition cost, although the evaluation shares those inputs per window.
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

from miniworld_runtime import ROOT, BASE, VAE, setup, environment, sha256
from miniworld_lora import inject_attention_lora
from miniworld_causal_warm_start import encode_observed_static_prior
from evaluate_miniworld_lora import validate_candidate, atomic_npz
from evaluate_miniworld_lora_extension import copy_verified
from evaluate_miniworld_lora_ablations import (newdev_ids, require_dev, observed_input,
    build_condition, condition_hashes, noise_for, sample_provenance)
from evaluate_miniworld_lora_warm_start import (SOURCES as WARM_SOURCES, current_rgb,
    prior_contract, initialization_hashes, generate_warm)
from evaluate_miniworld_motion import MotionEngine, contact
from evaluate_miniworld_expanded import score_prediction, tensor_digest
from prepare_miniworld_optimize_cache import inventory, load_sample, canonical_hash
from run_miniworld_expanded import sample_order
from summarize_miniworld_expanded import route_bootstrap
from train_miniworld_matched import atomic_json


ARMS = ("low_t", "bridge")
METRICS = ("lpips", "ssim", "psnr_db")
WARM_MODES = ("repeat_current", "incumbent", "frozen_base", "lora500_scale0.01",
              "static_prior_decode", "t0_0.25", "t0_0.5", "t0_0.75")
AUDIT_CODE = {"audit_code": "scripts/audit_miniworld_warm_start.py",
    "audit_common": "scripts/audit_miniworld_lora_common.py",
    "observation_guard": "scripts/audit_miniworld_matched_evaluation.py"}
SOURCES = tuple(dict.fromkeys((*WARM_SOURCES, *AUDIT_CODE.values(),
    "scripts/evaluate_miniworld_prior_bridge.py", "scripts/train_miniworld_prior_bridge.py",
    "scripts/miniworld_prior_bridge_training.py", "scripts/prepare_miniworld_static_prior_cache.py")))
PAIRED_HASHES = ("noise_sha256", "condition_sha256", "pose_sha256", "uve_sha256", "validity_sha256",
    "prior_sha256", "observed_seed_sha256", "mixed_initialization_sha256_before_seed_clamp",
    "mixed_initialization_sha256_after_seed_clamp")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--low-t-run", type=Path, required=True)
    p.add_argument("--bridge-run", type=Path, required=True)
    p.add_argument("--step", type=int, choices=(1024,), default=1024)
    p.add_argument("--data-run", type=Path, required=True)
    p.add_argument("--warm-reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    return p


def inside(directory, relative):
    directory = Path(directory).resolve(); relative = Path(relative)
    if relative.is_absolute(): raise ValueError("Artifact path must be relative")
    path = (directory / relative).resolve()
    if not path.is_relative_to(directory): raise ValueError("Artifact escapes its declared directory")
    return path


def read_warm_reference(directory, inv, sample_ids):
    """Verify a complete passing warm audit before any GPU/sample loading."""
    directory = Path(directory).resolve(); audit_path = directory / "audit.json"
    if not audit_path.is_file(): raise ValueError("Warm reference requires a completed passing audit")
    audit = json.loads(audit_path.read_text())
    if (audit.get("schema") != "miniworld-warm-start-development-audit-v1"
            or audit.get("status") != "passed" or audit.get("windows") != 32 or audit.get("rows") != 256
            or audit.get("test_images_or_predictions_read") is not False
            or audit.get("same_checkpoint_t1_exact") is not True
            or audit.get("all_mixed_initialization_hashes_recomputed") is not True):
        raise ValueError("Warm audit is incomplete, failed, or outside the declared development contract")
    paths = {key: directory / name for key, name in (("plan", "plan.json"), ("results", "results.json"),
        ("rows", "rows.jsonl"), ("parity", "parity.json"), ("prior_encodings", "prior-encodings.json"))}
    plan = json.loads(paths["plan"].read_text()); results = json.loads(paths["results"].read_text())
    rows = [json.loads(line) for line in paths["rows"].read_text().splitlines() if line.strip()]
    data_run = Path(inv["manifest_path"]).resolve().parent.parent
    expected = {**{key: sha256(path) for key, path in paths.items()},
        "training_plan": sha256(directory.parent / "experiment-plan.json"),
        "manifest": inv["manifest_sha256"], "cache_index": inv["cache_index_sha256"],
        "optimization_contract": sha256(data_run / "optimization-contract.json"),
        "inputs_index": sha256(directory / "input-reconstruction/index.json"),
        **{key: sha256(ROOT / filename) for key, filename in AUDIT_CODE.items()}}
    if any(audit["source_sha256"].get(key) != digest for key, digest in expected.items()):
        raise ValueError("Warm audit source/data/artifact hash binding changed")
    if (results["plan"] != plan or results["rows"] != rows
            or json.loads(paths["prior_encodings"].read_text()) != results["prior_encodings"]):
        raise ValueError("Warm plan/results/rows/prior records disagree")
    if (plan["cohort"], plan["scale"], plan["sampling_steps"], plan["cfg"], plan["vae_dtype"], plan["seed"]) != (
            "newdev32", .01, 8, 1., "float32", 17):
        raise ValueError("Warm reference sampling/cohort contract differs")
    if (plan["manifest_sha256"] != inv["manifest_sha256"] or plan["cache_index_sha256"] != inv["cache_index_sha256"]
            or plan["metric_frames"] != list(range(1, 9))):
        raise ValueError("Warm reference data or evaluated frames differ")
    if set(plan["code_sha256"]) != set(WARM_SOURCES):
        raise ValueError("Warm reference source inventory is incomplete or different")
    for name, digest in plan["code_sha256"].items():
        if sha256(ROOT / name) != digest: raise ValueError("Frozen warm reference source changed: " + name)
    if sorted(row["sample_id"] for row in plan["samples"]) != sorted(sample_ids):
        raise ValueError("Warm reference does not contain precisely the 32 new-dev windows")
    for record in plan["samples"]:
        sid = record["sample_id"]; source, cached = inv["data_rows"][sid], inv["cache_rows"][sid]
        require_dev(record)
        if (any(record[key] != source[key] for key in ("route", "recording_day", "split"))
                or record["source_sha256"] != source["sha256"] or record["cache_sha256"] != cached["sha256"]):
            raise ValueError("Warm window identity or source cache differs")
    # Read partition/date metadata only; no sealed-test payload is opened.
    dev_days = {row["recording_day"] for row in inv["data_rows"].values() if row["eval_partition"] in ("dev", "test")}
    parent = validate_candidate(Path(plan["candidate"]["path"]), 500, directory.parent, inv, dev_days, sha256(BASE))
    if parent != plan["candidate"]: raise ValueError("Warm parent checkpoint or full ancestry changed")
    lookup = {(row["sample_id"], row["mode"]): row for row in rows}
    expected_rows = {(sid, mode) for sid in sample_ids for mode in WARM_MODES}
    if len(rows) != 256 or len(lookup) != len(rows) or set(lookup) != expected_rows:
        raise ValueError("Warm reference must contain all 256 unique rows")
    expected_raw = {f"raw/{sid}__{mode}.npz" for sid in sample_ids for mode in ("truth", *WARM_MODES)}
    if set(audit["raw_artifact_sha256"]) != expected_raw | {"parity-t1-first-window.npz"}:
        raise ValueError("Warm audited raw evidence inventory differs")
    if sha256(directory / "parity-t1-first-window.npz") != audit["raw_artifact_sha256"]["parity-t1-first-window.npz"]:
        raise ValueError("Warm t1 parity raw evidence changed after audit")
    raw_files = []
    for sid in sample_ids:
        for mode in ("truth", *WARM_MODES):
            relative = f"raw/{sid}__{mode}.npz"; path = inside(directory, relative)
            digest = audit["raw_artifact_sha256"].get(relative)
            if digest is None or sha256(path) != digest: raise ValueError("Warm raw artifact changed")
            if mode != "truth":
                row = lookup[sid, mode]; require_dev(row)
                if (row["raw_file"] != relative or row["raw_sha256"] != digest
                        or row["evaluated_frame_indices"] != list(range(1, 9))
                        or any(not np.isfinite(row[key]) for key in METRICS)
                        or any(row[key] != inv["data_rows"][sid][key] for key in ("route", "recording_day"))):
                    raise ValueError("Warm row/raw/window identity differs")
            raw_files.append({"file": relative, "sha256": digest})
    encodings = {row["sample_id"]: row for row in results["prior_encodings"]}
    if len(encodings) != 32 or set(encodings) != set(sample_ids): raise ValueError("Warm prior inventory incomplete")
    if set(audit["prior_artifact_sha256"]) != {f"priors/{sid}.npz" for sid in sample_ids}:
        raise ValueError("Warm audited prior evidence inventory differs")
    for sid, record in encodings.items():
        relative = f"priors/{sid}.npz"
        if (record["prior_file"] != relative or audit["prior_artifact_sha256"].get(relative) != record["prior_file_sha256"]
                or sha256(inside(directory, relative)) != record["prior_file_sha256"]):
            raise ValueError("Warm prior artifact changed")
        raw_files.append({"file": relative, "sha256": record["prior_file_sha256"]})
    if set(audit["input_reconstruction_artifact_sha256"]) != {f"tensors/{sid}.npz" for sid in sample_ids}:
        raise ValueError("Warm audited input evidence inventory differs")
    for relative, digest in audit["input_reconstruction_artifact_sha256"].items():
        if sha256(inside(directory / "input-reconstruction", relative)) != digest:
            raise ValueError("Audited warm input reconstruction changed")
    return {"directory": str(directory), "audit_sha256": sha256(audit_path),
        **{key + "_sha256": sha256(path) for key, path in paths.items()},
        "parent": parent, "rows": rows, "lookup": lookup, "prior_encodings": encodings,
        "raw_files": raw_files, "metric": results["metric"], "samples": plan["samples"],
        "preview_ids": plan["preview_ids"], "source_sha256": expected}


def same_state(left, right):
    if set(left) != set(right): return False
    return all(torch.equal(value, right[key]) if isinstance(value, torch.Tensor)
               else value == right[key] for key, value in left.items())


def validate_pair(low_t_run, bridge_run, step, inv, sample_ids, reference):
    """Bind both learned checkpoints to identical parent/data/update controls."""
    if step != 1024: raise ValueError("Only the predeclared 1024-update A/B comparison is supported")
    dev_days = {row["recording_day"] for row in inv["data_rows"].values() if row["eval_partition"] in ("dev", "test")}
    train_ids = sorted(sid for sid, row in inv["data_rows"].items() if row["eval_partition"] == "train")
    if len(train_ids) != 1024: raise ValueError("Require the exact 1024-window training set")
    parent = torch.load(reference["parent"]["path"], map_location="cpu", weights_only=True)
    candidates, states, configs, provenance = {}, {}, {}, {}
    for mode, run in zip(ARMS, (low_t_run, bridge_run)):
        run = Path(run).resolve(); path = run / f"training/checkpoint-{step}.pt"
        candidate = validate_candidate(path, step, run, inv, dev_days, sha256(BASE))
        state = torch.load(path, map_location="cpu", weights_only=True); config = state["config"]
        if (config["schema"], config["loss_kind"], config["rho"], config["task_policy"], config["seed"],
                config["windows"], config["units_per_meter"], config["lora_rank"], config["lora_alpha"]) != (
                "miniworld-static-prior-bridge-lora-v1", mode, .5, "alternating", 17, 1024, .01, 8, 8.):
            raise ValueError("A/B candidate training controls differ")
        if config["updates"] != 4096 or config["checkpoints"] != [1024, 2048, 4096]:
            raise ValueError("A/B predeclared schedule differs")
        if (config["warm_start"]["sha256"] != reference["parent"]["sha256"]
                or Path(config["warm_start"]["path"]).resolve() != Path(reference["parent"]["path"]).resolve()
                or config["warm_start"]["parameters"] != "UVE adapter AND attention LoRA"):
            raise ValueError("A/B did not start from the same warm-reference parent500")
        init_path = run / "training/initialization.pt"
        initial = torch.load(init_path, map_location="cpu", weights_only=True)
        if (initial["step"] != 0 or initial["parent_step"] != 500 or initial["config"] != config
                or initial["plan_sha256"] != sha256(run / "experiment-plan.json")
                or initial["optimizer"]["state"] != {} or not same_state(initial["adapter"], parent["adapter"])
                or not same_state(initial["lora"], parent["lora"])):
            raise ValueError("Initialization does not prove both parent states and optimizer reset")
        sidecar = config["static_prior_cache"]
        if mode == "low_t":
            if sidecar is not None: raise ValueError("low_t training must not consume a prior cache")
        else:
            index_path = Path(sidecar["directory"]) / "index.json"
            index = json.loads(index_path.read_text())
            if (sha256(index_path) != sidecar["index_sha256"] or index["status"] != "complete"
                    or index["identity_sha256"] != sidecar["identity_sha256"]
                    or canonical_hash(index["identity"]) != sidecar["identity_sha256"]):
                raise ValueError("Bridge training sidecar identity changed")
        log_path = run / "training/steps-0-1024.jsonl"
        logs = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
        if len(logs) != step: raise ValueError("Incomplete 1024-update training evidence")
        for index, row in enumerate(logs):
            if (row["step"], row["sample_id"], row["context_tasks"], row["noise_seed"], row["loss_kind"], row["rho"]) != (
                    index + 1, sample_order(train_ids, index, 17), [index % 2], 18 + index, mode, .5):
                raise ValueError("A/B sample order, task schedule or noise seed differs")
            if not np.isfinite(row["loss"]) or not np.isfinite(row["gradient_norm"]):
                raise ValueError("Nonfinite training evidence")
        candidates[mode], states[mode], configs[mode] = candidate, state, config
        provenance[mode] = {"initialization_sha256": sha256(init_path), "training_log_sha256": sha256(log_path),
            "steps": step, "parent_step": 500, "initial_optimizer_empty": True,
            "UVE_and_LoRA_match_parent": True, "same_sample_order_task_and_noise_policy": True}
    exempt = {"loss_kind", "flow", "static_prior_cache"}
    if ({key: value for key, value in configs["low_t"].items() if key not in exempt}
            != {key: value for key, value in configs["bridge"].items() if key not in exempt}):
        raise ValueError("A/B differ in controls other than the declared flow path and prior cache")
    return candidates, states, provenance


def reused_rows(reference):
    rows = copy.deepcopy(reference["rows"])
    identity = {key: reference[key] for key in ("directory", "audit_sha256", "plan_sha256", "results_sha256", "rows_sha256")}
    for row in rows:
        row.update(measurement_origin="copied_from_audited_warm_reference", generation_timing_is_current_run=False,
                   reference_provenance=identity)
    return rows


def verify_prior_exact(prior, reference, sid):
    record = reference["prior_encodings"][sid]
    path = inside(reference["directory"], record["prior_file"])
    if sha256(path) != record["prior_file_sha256"]: raise ValueError("Warm prior changed before numerical comparison")
    with np.load(path, allow_pickle=False) as values:
        expected = torch.from_numpy(values["static_prior"].copy())
    if prior.dtype != torch.float32 or not torch.equal(prior.detach().cpu(), expected):
        raise ValueError("New FP32 static prior is not bitwise equal to the audited warm prior")
    if tensor_digest(prior) != record["prior_sha256"]: raise ValueError("New prior tensor hash differs")
    return {"prior_matches_warm_bitwise": True, "reference_prior_file_sha256": record["prior_file_sha256"]}


def validate_paired_inputs(metadata, reference_row):
    if any(metadata.get(key) is None or metadata.get(key) != reference_row.get(key) for key in PAIRED_HASHES):
        raise ValueError("A/B inference inputs differ from audited warm t0=.5")


def run_pair(samples, *, prepare, install, predict, record):
    """Only observed fields are passed to prediction, never teacher labels."""
    for sample in samples: require_dev(sample)
    if not samples: raise ValueError("Empty development cohort")
    for sample in samples:
        source = observed_input(sample)
        condition, noise, prior, metadata = prepare(sample)
        for mode in ARMS:
            install(mode)
            prediction, latents, timing = predict(source, condition, noise, prior)
            charged = metadata["prior_encode_seconds"] + metadata["condition_seconds"] + timing["generation_seconds"]
            record(sample, mode, prediction, latents, {**metadata, **timing,
                "standalone_inference_seconds_including_prior_encode": charged})


def summarize(rows, samples, step):
    new_modes = tuple(f"{arm}{step}_rho0.5" for arm in ARMS); modes = (*WARM_MODES, *new_modes)
    lookup = {(r["sample_id"], r["mode"]): r for r in rows}
    expected = {(s["sample_id"], mode) for s in samples for mode in modes}
    if len(rows) != len(lookup) or set(lookup) != expected: raise ValueError("Missing/extra/duplicate paired A/B rows")
    identities = {sample["sample_id"]: sample for sample in samples}
    for row in rows:
        require_dev(row)
        if (any(row[key] != identities[row["sample_id"]][key] for key in ("route", "recording_day"))
                or row["evaluated_frame_indices"] != list(range(1, 9)) or any(not np.isfinite(row[k]) for k in METRICS)):
            raise ValueError("A/B row cohort or metric contract differs")
        if row["mode"] in new_modes:
            if (row["sampling_steps"], row["cfg"], row["vae_dtype"], row["start_noise_time"]) != (8, 1., "float32", .5):
                raise ValueError("Fixed A/B generation contract differs")
            costs = [row[k] for k in ("prior_encode_seconds", "condition_seconds", "generation_seconds")]
            if (any(not np.isfinite(x) or x < 0 for x in costs)
                    or abs(sum(costs) - row["standalone_inference_seconds_including_prior_encode"]) > 1e-9):
                raise ValueError("Each arm must charge its complete current prior encoding cost")
            validate_paired_inputs(row, lookup[row["sample_id"], "t0_0.5"])
    routes = sorted({sample["route"] for sample in samples})
    per_route = {mode: {route: {metric: float(np.mean([r[metric] for r in rows if r["route"] == route and r["mode"] == mode]))
        for metric in METRICS} for route in routes} for mode in modes}
    means = {mode: {metric: float(np.mean([per_route[mode][route][metric] for route in routes]))
        for metric in METRICS} for mode in modes}
    comparisons = {mode: {other: {metric: {**route_bootstrap([
        per_route[mode][route][metric] - per_route[other][route][metric] for route in routes], samples=10000, seed=17),
        "per_route": {route: per_route[mode][route][metric] - per_route[other][route][metric] for route in routes}}
        for metric in METRICS} for other in modes if other != mode} for mode in new_modes}
    timing_keys = ("generation_seconds", "prior_encode_seconds", "condition_seconds", "standalone_inference_seconds_including_prior_encode")
    timings = {mode: {key: {"p50": float(np.median([r[key] for r in rows if r["mode"] == mode])),
        "p95": float(np.percentile([r[key] for r in rows if r["mode"] == mode], 95)),
        "max": float(max(r[key] for r in rows if r["mode"] == mode))} for key in timing_keys} for mode in new_modes}
    return {"summary": means, "per_route": per_route, "paired_differences": comparisons, "timing_seconds": timings,
        "bootstrap_draws": 10000, "bootstrap_seed": 17, "aggregation": "Future1..8 per window; four equally weighted routes",
        "reference_timings_are_historical": True, "test_evaluated": False, "overall_passed": False,
        "limitations": "Development tuning only. Four-route bootstrap; no final-test authorization. Historical warm timing is not a controlled speed comparison. Current timing excludes existing UVE/seed encoding, RGB conversion/CPU transfer, metric work and I/O."}


@torch.inference_mode()
def main():
    args = parser().parse_args()
    if args.out.exists() and any(args.out.iterdir()): raise FileExistsError("Use a fresh evaluation directory")
    inv = inventory(args.data_run, partitions={"dev"})
    ids = newdev_ids(inv, json.loads(Path(inv["manifest_path"]).read_text()))
    reference = read_warm_reference(args.warm_reference, inv, ids)
    candidates, states, training_provenance = validate_pair(args.low_t_run, args.bridge_run, args.step, inv, ids, reference)
    if sha256(VAE) != inv["cache_index"]["identity"]["vae_sha256"]: raise ValueError("Original VAE weight identity differs")
    samples = [load_sample(args.data_run, inv, sid) for sid in ids]
    provenance = [sample_provenance(sample, inv) for sample in samples]
    if provenance != reference["samples"]: raise ValueError("Observed sample provenance differs from warm reference")
    previews = [next(s["sample_id"] for s in samples if s["route"] == route) for route in sorted({s["route"] for s in samples})]
    if previews != reference["preview_ids"]: raise ValueError("Fixed first-window previews changed")
    identity = {key: reference[key] for key in ("directory", "audit_sha256", "plan_sha256", "results_sha256", "rows_sha256")}
    plan = {"schema": "miniworld-prior-bridge-development-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": shlex.join([sys.executable, *sys.argv]), "cohort": "newdev32", "samples": provenance,
        "manifest_sha256": inv["manifest_sha256"], "cache_index_sha256": inv["cache_index_sha256"],
        "candidates": candidates, "training_provenance": training_provenance, "warm_reference": identity,
        "warm_reference_source_sha256": reference["source_sha256"], "reused_rows": 256, "new_rows": 64,
        "sampling_steps": 8, "cfg": 1., "vae_dtype": "float32", "rho": .5, "scale": .01, "seed": 17,
        "metric_frames": list(range(1, 9)), "preview_ids": previews, "bootstrap_draws": 10000, "bootstrap_seed": 17,
        "prior_policy": "One newly encoded current RGB repeated9 FP32 prior per window; bitwise match to audited warm prior before use; both arms charged its full encode cost",
        "inference_policy": "Independent observed seed and generated KV prefixes; target future frames/latents never reach sampler",
        "timing_scope": "Synchronized sampling plus FP32 streaming decode; prior encode and condition charged in full per arm. Excludes UVE/seed encode, RGB conversion/CPU transfer, metrics and I/O; all 256 reused times are historical.",
        "code_sha256": {name: sha256(ROOT / name) for name in SOURCES}}
    args.out.mkdir(parents=True, exist_ok=True); atomic_json(args.out / "plan.json", plan)
    for raw in reference["raw_files"]:
        copy_verified(inside(reference["directory"], raw["file"]), args.out / raw["file"], raw["sha256"])
    for sample in samples:
        with np.load(args.out / "raw" / f"{sample['sample_id']}__truth.npz", allow_pickle=False) as values:
            if not np.array_equal(values["truth"], sample["rgb"].numpy()): raise ValueError("Copied metric truth differs")
    setup(); engine = MotionEngine(inv); engine.vae.dtype = torch.float32
    if engine.metric_identity != reference["metric"]: raise ValueError("Metric implementation/weights differ from warm reference")
    cfg = candidates["low_t"]["lora_configuration"]
    lora = inject_attention_lora(engine.model, rank=cfg["rank"], alpha=cfg["alpha"])
    if lora.configuration() != cfg: raise ValueError("Installed LoRA contract differs")
    rows = reused_rows(reference); encoder_records = []; input_files = []

    def install(mode):
        if sha256(candidates[mode]["path"]) != candidates[mode]["sha256"]: raise ValueError("Candidate changed during evaluation")
        lora.load_state_dict(states[mode]["lora"], strict=True)
        engine.states["motion"] = states[mode]["adapter"]; engine.active = None
        engine.activate("motion"); engine.model.eval()

    def prepare(sample):
        sid = sample["sample_id"]; source = observed_input(sample); seed = source["initial_latent"].to("cuda")
        torch.cuda.synchronize(); began = time.perf_counter()
        condition, condition_meta = build_condition(source, "correct", .01)
        torch.cuda.synchronize(); condition_seconds = time.perf_counter() - began
        noise, noise_seed = noise_for(source)
        if condition_meta["query_offsets_s"] != [i/10 for i in range(9)]: raise ValueError("Physical query times changed")
        frame = current_rgb(sample)
        torch.cuda.synchronize(); began = time.perf_counter()
        with torch.autocast("cuda", enabled=False): prior, metadata = encode_observed_static_prior(engine.vae, frame)
        torch.cuda.synchronize(); encode_seconds = time.perf_counter() - began
        metadata.update(prior_contract(prior, seed), **verify_prior_exact(prior, reference, sid))
        metadata.update(sample_id=sid, prior_encode_seconds=encode_seconds, encode_count_for_window=1,
            condition_seconds=condition_seconds, condition_metadata=condition_meta, noise_seed=noise_seed,
            **condition_hashes(condition), **initialization_hashes(seed, noise, prior, .5))
        validate_paired_inputs(metadata, reference["lookup"][sid, "t0_0.5"])
        if metadata["observed_rgb_sha256"] != reference["prior_encodings"][sid]["observed_rgb_sha256"]:
            raise ValueError("Current RGB differs from audited prior observation")
        path = args.out / "reencoded-priors" / f"{sid}.npz"
        atomic_npz(path, static_prior=prior.detach().cpu().numpy())
        metadata.update(prior_file=str(path.relative_to(args.out)), prior_file_sha256=sha256(path))
        inputs = args.out / "inputs" / f"{sid}.npz"
        atomic_npz(inputs, condition=condition.float().cpu().numpy(), gaussian_noise=noise.float().cpu().numpy(),
            initial_latent=seed.float().cpu().numpy(), observed_rgb=frame.numpy())
        input_files.append({"sample_id": sid, "file": str(inputs.relative_to(args.out)), "sha256": sha256(inputs)})
        encoder_records.append(dict(metadata)); atomic_json(args.out / "prior-encodings.json", encoder_records)
        atomic_json(args.out / "input-files.json", input_files)
        return condition, noise, prior, metadata

    with (args.out / "rows.jsonl").open("x") as log:
        for row in rows: log.write(json.dumps(row) + "\n")
        log.flush()

        def record(sample, arm, prediction, latents, timing):
            mode = f"{arm}{args.step}_rho0.5"; sid = sample["sample_id"]
            validate_paired_inputs(timing, reference["lookup"][sid, "t0_0.5"])
            path = args.out / "raw" / f"{sid}__{mode}.npz"; atomic_npz(path, prediction=prediction, latents=latents)
            row = {**{key: sample[key] for key in ("sample_id", "route", "recording_day", "partition", "split")},
                "mode": mode, **score_prediction(engine.metric, prediction, sample["rgb"].numpy()), **timing,
                "candidate_sha256": candidates[arm]["sha256"], "measurement_origin": "generated_in_this_prior_bridge_evaluation",
                "generation_timing_is_current_run": True, "raw_file": str(path.relative_to(args.out)), "raw_sha256": sha256(path)}
            rows.append(row); log.write(json.dumps(row) + "\n"); log.flush()
            progress = {"rows": len(rows), "expected_rows": 320, "reused_rows": 256,
                "last": {key: row[key] for key in ("sample_id", "mode", "lpips", "ssim")}}
            atomic_json(args.out / "progress.json", progress); print(json.dumps(progress), flush=True)

        run_pair(samples, prepare=prepare, install=install,
            predict=lambda source, condition, noise, prior: generate_warm(engine, source, condition, noise, prior, .5), record=record)
    summary = summarize(rows, samples, args.step)
    for sid in previews:
        with np.load(args.out / "raw" / f"{sid}__truth.npz", allow_pickle=False) as values: arrays = {"truth": values["truth"].copy()}
        for mode in ("repeat_current", "lora500_scale0.01", "static_prior_decode", "t0_0.5", *(f"{arm}{args.step}_rho0.5" for arm in ARMS)):
            with np.load(args.out / "raw" / f"{sid}__{mode}.npz", allow_pickle=False) as values: arrays[mode] = values["prediction"].copy()
        contact(args.out / f"{sid}-contact.png", arrays)
    atomic_json(args.out / "results.json", {"plan": plan, "rows": rows, **summary,
        "prior_encodings": encoder_records, "input_files": input_files, "metric": engine.metric_identity,
        "environment": environment(), "raw_files": [{"sample_id": r["sample_id"], "mode": r["mode"],
            "file": r["raw_file"], "sha256": r["raw_sha256"]} for r in rows],
        "selection_is_final_test_authorization": False})
    atomic_json(args.out / "progress.json", {"stage": "complete", "rows": 320, "reused_rows": 256, "new_rows": 64})
    print(json.dumps(summary["summary"], indent=2), flush=True)


if __name__ == "__main__": main()
