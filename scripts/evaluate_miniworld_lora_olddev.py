"""Old-dev16 robustness check for a selected new-data LoRA checkpoint.

The candidate is validated against its optimization training data first. Old
development dates must be disjoint from every checkpoint ancestor's training
dates. Audited historical baseline pixels are reused; their historical timing
is not treated as a contemporaneous performance comparison. No test release.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shlex
import sys
import time

import numpy as np
import torch

from miniworld_runtime import ROOT, BASE, VAE, environment, setup, sha256
from miniworld_lora import inject_attention_lora
from miniworld_motion_condition import causal_current_speed
from evaluate_miniworld_motion import MotionEngine, contact
from evaluate_miniworld_expanded import score_prediction, sample_seed, tensor_digest
from evaluate_miniworld_lora import atomic_npz, validate_candidate
from evaluate_miniworld_lora_ablations import SOURCES as ABLATION_SOURCES, newdev_ids, build_condition, condition_hashes, noise_for, generate_arm, sample_provenance
from prepare_miniworld_optimize_cache import inventory as new_inventory
from run_miniworld_motion import inventory as old_inventory, load_samples as old_load_samples
from train_miniworld_lora import assert_days_disjoint
from train_miniworld_matched import atomic_json
from summarize_miniworld_expanded import route_bootstrap

OLD_RUN = ROOT / "runs/miniworld-motion-20261207"
BASELINES = ("repeat_current", "incumbent", "frozen_base")
MODES = (*BASELINES, "candidate")
METRICS = ("lpips", "ssim", "psnr_db")
SOURCES = tuple(dict.fromkeys((*ABLATION_SOURCES, "scripts/evaluate_miniworld_lora_olddev.py")))


def olddev_rows(inv):
    rows = {sid: row for sid, row in inv["data_rows"].items() if row["eval_partition"] == "dev"}
    counts = Counter(row["route"] for row in rows.values())
    if len(rows) != 16 or len(counts) != 4 or set(counts.values()) != {4} or len({r["recording_day"] for r in rows.values()}) != 4:
        raise ValueError("Require complete olddev16: four windows per route, four routes/days")
    if any(row["split"] != "val" for row in rows.values()):
        raise ValueError("Old development must have val source split")
    return rows


def assert_olddev_disjoint(candidate, rows):
    """The history comes from recursive validate_candidate, not a new claim."""
    days = candidate["training_provenance"]["training_recording_days"]
    if not days:
        raise ValueError("Candidate has no verified training ancestry")
    development = {r["recording_day"] for r in rows.values()}
    assert_days_disjoint(days, development)
    return {"candidate_and_ancestor_training_days": sorted(days), "olddev_days": sorted(development),
        "intersection": [], "verified_by": "recursive checkpoint_training_info followed by explicit date disjointness assertion"}


def speed_group(speed):
    if not np.isfinite(speed) or speed < 0:
        raise ValueError("Invalid observed speed")
    return "stopped_le_0.1mps" if speed <= .1 else ("low_speed_0.1_to_5mps" if speed <= 5. else "moving_gt_5mps")


def baseline_row_contract(row, sample, mode):
    if row["mode"] != mode or row["partition"] != "dev" or any(row[k] != sample[k] for k in ("sample_id", "route", "recording_day", "partition")):
        raise ValueError("Reused baseline sample identity differs")
    if row["evaluated_frame_indices"] != list(range(1, 9)) or any(not np.isfinite(row[m]) for m in METRICS):
        raise ValueError("Baseline metric scope or finite-value contract differs")
    if mode == "repeat_current":
        return
    if not re.fullmatch(r"[0-9a-f]{64}", row.get("noise_sha256", "")):
        raise ValueError("Baseline is missing its Gaussian-noise hash")
    metadata = row["condition_metadata"]
    expected = ("correct", .01) if mode == "incumbent" else ("none", 0.)
    if (metadata["feature_mode"], metadata["units_per_meter"]) != expected:
        raise ValueError("Historical baseline conditioning semantics changed")
    if metadata["cutoff_timestamp_s"] != sample["cutoff_timestamp_s"] or metadata["speed_mps"] != causal_current_speed(sample)["speed_mps"]:
        raise ValueError("Baseline did not use the same observed speed/cutoff")
    if mode == "incumbent" and (row["steps"] != 8 or row["cfg"] != 1.):
        raise ValueError("Historical incumbent must use 8 steps and CFG 1")
    if mode == "frozen_base":
        if row["sampler"]["steps_per_chunk"] != 8 or row["sampler"]["cfg_scale"] != 1. or row["noise_seed"] != sample_seed(sample["sample_id"], 17):
            raise ValueError("Historical frozen baseline sampler/noise seed differs")


def load_baselines(directory, inv, samples):
    """Verify audit-bound artifacts, source identity and noise before reuse."""
    directory = Path(directory)
    report = json.loads((directory / "results.json").read_text())
    audit = json.loads((directory / "audit.json").read_text())
    plan = json.loads((directory / "plan.json").read_text())
    if audit["status"] != "passed" or audit["windows"] != 16 or not audit["paired_noise_all_windows"]:
        raise ValueError("Require the passed, complete historical baseline audit")
    for name, filename in (("results", "results.json"), ("plan", "plan.json"), ("rows", "rows.jsonl")):
        if sha256(directory / filename) != audit["source_sha256"][name]:
            raise ValueError("Audited baseline metadata changed: " + filename)
    if report["plan"] != plan or plan["manifest_sha256"] != inv["manifest_sha256"] or plan["cache_index_sha256"] != inv["cache_index_sha256"]:
        raise ValueError("Baseline original manifest/cache identity differs")
    if (plan["sampling_steps"], plan["cfg"], plan["seed"], plan["metric_frames"]) != (8, 1., 17, list(range(1, 9))):
        raise ValueError("Historical baseline sampling/metric contract differs")
    for path, digest in plan["code_sha256"].items():
        if sha256(ROOT / path) != digest:
            raise ValueError("Historical baseline source changed: " + path)
    expected = {s["sample_id"]: {k: s[k] for k in ("sample_id", "route", "recording_day", "partition")} for s in samples}
    if len(plan["samples"]) != len(expected) or {s["sample_id"]: s for s in plan["samples"]} != expected:
        raise ValueError("Baseline sample coverage or identity differs")
    selected = [r for r in report["rows"] if r["mode"] in BASELINES]
    lookup = {(row["sample_id"], row["mode"]): row for row in selected}
    if len(lookup) != len(selected) or set(lookup) != {(sid, mode) for sid in expected for mode in BASELINES}:
        raise ValueError("Missing or duplicate baseline rows")
    arrays, frame_hashes = {}, {}
    for sample in samples:
        sid = sample["sample_id"]
        if sample["source_sha256"] != inv["data_rows"][sid]["sha256"]:
            raise ValueError("Old-dev source NPZ identity differs")
        path = directory / f"{sid}-frames.npz"
        digest = sha256(path)
        if digest != audit["frame_artifact_sha256"][path.name]:
            raise ValueError("Audited baseline pixels changed: " + sid)
        with np.load(path, allow_pickle=False) as data:
            if not np.array_equal(data["truth"], sample["rgb"].numpy()):
                raise ValueError("Baseline target RGB differs from verified old-dev cache")
            arrays[sid] = {mode: data[mode].copy() for mode in BASELINES}
        for mode in BASELINES:
            baseline_row_contract(lookup[sid, mode], sample, mode)
            if arrays[sid][mode].shape != (9, 256, 448, 3) or arrays[sid][mode].dtype != np.uint8:
                raise ValueError("Baseline pixels must be uint8 RGB [9,256,448,3]")
        if not np.array_equal(arrays[sid]["repeat_current"], np.repeat(sample["rgb"][:1].numpy(), 9, axis=0)):
            raise ValueError("Repeat baseline differs from the recipient observed frame")
        if lookup[sid, "incumbent"]["noise_sha256"] != lookup[sid, "frozen_base"]["noise_sha256"]:
            raise ValueError("Historical baselines used different Gaussian noise")
        frame_hashes[path.name] = digest
    provenance = {"directory": str(directory.resolve()), "results_sha256": sha256(directory / "results.json"),
        "audit_sha256": sha256(directory / "audit.json"), "plan_sha256": sha256(directory / "plan.json"),
        "frame_artifact_sha256": frame_hashes, "metric": report["metric"],
        "historical_timings_are_contemporaneous": False,
        "reuse_policy": "Reuse audited raw RGB only; rescore with identical metric; verify actual candidate Gaussian noise against stored baseline hashes"}
    return arrays, lookup, provenance


def check_noise(noise_hash, baseline_rows, sid):
    if any(noise_hash != baseline_rows[sid, mode]["noise_sha256"] for mode in ("incumbent", "frozen_base")):
        raise ValueError("Candidate Gaussian noise differs from reused baseline noise")


def metric_comparison(rows, sample_ids):
    selected = [row for row in rows if row["sample_id"] in set(sample_ids)]
    routes = sorted({row["route"] for row in selected})
    if not routes:
        return {"windows": 0, "routes": 0, "summary": {}, "per_route": {}, "paired_differences": {}}
    lookup = {(row["sample_id"], row["mode"]): row for row in selected}
    ids_by_route = {route: sorted({row["sample_id"] for row in selected if row["route"] == route}) for route in routes}
    route_means = {mode: {route: {metric: float(np.mean([lookup[sid, mode][metric] for sid in ids_by_route[route]]))
        for metric in METRICS} for route in routes} for mode in MODES}
    summary = {mode: {metric: float(np.mean([route_means[mode][route][metric] for route in routes]))
        for metric in METRICS} for mode in MODES}
    paired = {}
    for baseline in BASELINES:
        paired["candidate_minus_" + baseline] = {}
        for metric in METRICS:
            deltas = {route: float(np.mean([lookup[sid, "candidate"][metric] - lookup[sid, baseline][metric]
                for sid in ids_by_route[route]])) for route in routes}
            ci = route_bootstrap([deltas[route] for route in routes], samples=10000, seed=17)
            low, high = ci["route_bootstrap_95pct"]
            paired["candidate_minus_" + baseline][metric] = {**ci, "per_route": deltas,
                "candidate_improves_entire_95pct_interval": high < 0 if metric == "lpips" else low > 0}
    return {"windows": len(set(sample_ids)), "routes": len(routes), "summary": summary,
        "per_route": route_means, "paired_differences": paired}


def summarize(rows, samples):
    expected = {(s["sample_id"], mode) for s in samples for mode in MODES}
    if len(rows) != len(expected) or {(r["sample_id"], r["mode"]) for r in rows} != expected:
        raise ValueError("Incomplete or duplicate old-dev comparison rows")
    identities = {s["sample_id"]: s for s in samples}
    for row in rows:
        if row["partition"] != "dev" or row["cohort"] != "olddev16" or any(row[k] != identities[row["sample_id"]][k] for k in ("route", "recording_day", "partition")):
            raise ValueError("Old-dev summary identity mismatch")
        if row["evaluated_frame_indices"] != list(range(1, 9)) or any(not np.isfinite(row[m]) for m in METRICS):
            raise ValueError("Invalid future-only quality metrics")
    for sid in identities:
        generated = [r for r in rows if r["sample_id"] == sid and r["mode"] != "repeat_current"]
        hashes = {r.get("noise_sha256") for r in generated}
        if len(hashes) != 1 or any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value) for value in hashes):
            raise ValueError("Candidate and baseline noise hashes differ")
    groups = defaultdict(list)
    for sample in samples:
        groups[speed_group(causal_current_speed(sample)["speed_mps"])].append(sample["sample_id"])
    return {**metric_comparison(rows, list(identities)),
        "observed_speed_groups": {name: metric_comparison(rows, ids) for name, ids in sorted(groups.items())},
        "aggregation": "Future frames 1..8 per window, paired windows within route, equal route means; 10000 route-bootstrap draws, seed 17",
        "scope": "Reused old development for robustness/tuning; not independent test; do not combine its mean with newdev32",
        "bootstrap_limitation": "Only four complete routes; a speed subgroup may contain fewer routes and is descriptive only",
        "overall_passed": False, "test_evaluated": False}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--data-run", type=Path, required=True, help="New optimization data run used to validate the candidate's training identity")
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--scale", type=float, choices=(.01, 0.), required=True)
    p.add_argument("--out", type=Path, required=True)
    return p


@torch.inference_mode()
def main():
    args = parser().parse_args()
    if args.step <= 0:
        raise ValueError("Checkpoint step must be positive")
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("Preserve existing results; choose an empty output directory")
    setup()
    new_inv = new_inventory(args.data_run, partitions={"dev"})
    new_manifest = json.loads(Path(new_inv["manifest_path"]).read_text())
    new_ids = newdev_ids(new_inv, new_manifest)
    candidate = validate_candidate(args.run / f"training/checkpoint-{args.step}.pt", args.step,
        args.run, new_inv, {new_inv["data_rows"][sid]["recording_day"] for sid in new_ids}, sha256(BASE))
    inv = old_inventory(OLD_RUN)
    metadata = olddev_rows(inv)
    ancestry = assert_olddev_disjoint(candidate, metadata)
    # No old sample pixels/cache are loaded before the full ancestry assertion.
    samples = old_load_samples(OLD_RUN, inv, {"dev"})
    if len(samples) != len(metadata) or {s["sample_id"] for s in samples} != set(metadata):
        raise ValueError("Old-dev loader coverage differs from the validated metadata")
    samples.sort(key=lambda s: s["sample_id"])
    baseline_dir = args.data_run / "matched-pilot/dev-evaluation"
    baseline_arrays, baseline_rows, baseline_provenance = load_baselines(baseline_dir, inv, samples)
    sample_records = {s["sample_id"]: sample_provenance(s, inv) for s in samples}
    first = {}
    for sample in samples:
        first.setdefault(sample["route"], sample["sample_id"])
    previews = [first[route] for route in sorted(first)]
    args.out.mkdir(parents=True, exist_ok=True)
    plan = {"schema": "miniworld-lora-olddev-robustness-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": shlex.join([sys.executable, *sys.argv]), "candidate": candidate, "ancestry_disjointness": ancestry,
        "new_training_manifest_sha256": new_inv["manifest_sha256"], "new_training_cache_index_sha256": new_inv["cache_index_sha256"],
        "olddev_manifest_sha256": inv["manifest_sha256"], "olddev_cache_index_sha256": inv["cache_index_sha256"],
        "samples": list(sample_records.values()), "cohort": "olddev16", "modes": list(MODES), "scale": args.scale,
        "sampling_steps": 8, "cfg": 1., "vae_dtype": "float32", "noise_seed": 17, "metric_frames": list(range(1, 9)),
        "baseline_reuse": baseline_provenance, "fixed_preview_sample_ids": previews,
        "preview_policy": "Lexicographically first sample within each route, fixed before metrics",
        "observed_speed_group_mps": {"stopped": "v <= 0.1", "low_speed": "0.1 < v <= 5", "moving": "v > 5"},
        "speed_group_policy": "Descriptive groups fixed from current past CAN only; no prediction-dependent sample exclusions or image postprocessing",
        "warmup": "One eight-step candidate rollout on first old-dev sample, excluded from scores and timing summaries",
        "timing_scope": "Candidate synchronized sampler+FP32 VAE only; historical baseline times retained separately and not compared as same-session timings",
        "scope": "Old-dev robustness check only; newdev metrics remain separate; no test data or independent success decision",
        "bootstrap": {"unit": "complete route, after paired within-window subtraction", "replicates": 10000, "seed": 17},
        "code_sha256": {name: sha256(ROOT / name) for name in SOURCES}}
    atomic_json(args.out / "plan.json", plan)
    engine = MotionEngine(new_inv); engine.vae.dtype = torch.float32
    if engine.metric_identity != baseline_provenance["metric"] or any(p.dtype != torch.float32 for p in engine.vae.model.parameters()):
        raise ValueError("Metric identity or FP32 VAE contract differs from reused baselines")
    cfg = candidate["lora_configuration"]
    lora = inject_attention_lora(engine.model, rank=cfg["rank"], alpha=cfg["alpha"])
    if lora.configuration() != cfg or sha256(candidate["path"]) != candidate["sha256"]:
        raise ValueError("Candidate changed before LoRA installation")
    state = torch.load(candidate["path"], map_location="cpu", weights_only=True)
    lora.load_state_dict(state["lora"], strict=True)
    engine.states["motion"] = state["adapter"]; engine.active = None; engine.model.eval()
    del state
    condition, _ = build_condition(samples[0], "correct", args.scale)
    noise, _ = noise_for(samples[0]); check_noise(tensor_digest(noise), baseline_rows, samples[0]["sample_id"])
    _, _, warmup = generate_arm(engine, samples[0], condition, noise)
    rows = []
    with (args.out / "rows.jsonl").open("x") as log:
        for sample in samples:
            sid = sample["sample_id"]; observation = causal_current_speed(sample)
            truth = sample["rgb"].numpy()
            atomic_npz(args.out / "raw" / f"{sid}__truth.npz", truth=truth)
            for mode in MODES:
                if mode != "candidate":
                    prediction = baseline_arrays[sid][mode]; old_row = baseline_rows[sid, mode]
                    latents = None
                    timing = {"reused_baseline": True, "noise_sha256": old_row.get("noise_sha256"),
                        "historical_generation_seconds": old_row.get("generation_seconds"),
                        "baseline_mode": mode, "baseline_frames_sha256": baseline_provenance["frame_artifact_sha256"][f"{sid}-frames.npz"]}
                else:
                    torch.cuda.synchronize(); started = time.perf_counter()
                    condition, condition_metadata = build_condition(sample, "correct", args.scale)
                    torch.cuda.synchronize(); prep_seconds = time.perf_counter() - started
                    hashes = condition_hashes(condition)
                    noise, noise_seed = noise_for(sample); noise_hash = tensor_digest(noise)
                    check_noise(noise_hash, baseline_rows, sid)
                    prediction, latents, timing = generate_arm(engine, sample, condition, noise)
                    if tensor_digest(noise) != noise_hash or condition_hashes(condition) != hashes:
                        raise ValueError("Sampler mutated the controlled noise/condition")
                    timing.update(**hashes, condition_metadata=condition_metadata, condition_seconds=prep_seconds,
                        noise_seed=noise_seed, noise_sha256=noise_hash, reused_baseline=False)
                metrics = score_prediction(engine.metric, prediction, truth)
                if mode != "candidate" and any(abs(metrics[m] - baseline_rows[sid, mode][m]) > 1e-7 for m in METRICS):
                    raise ValueError("Recomputed baseline quality differs from audited report")
                path = args.out / "raw" / f"{sid}__{mode}.npz"
                arrays = {"prediction": prediction}
                if latents is not None:
                    arrays["latents"] = latents.numpy()
                atomic_npz(path, **arrays)
                row = {**{k: sample[k] for k in ("sample_id", "route", "partition", "split", "recording_day")},
                    "cohort": "olddev16", "mode": mode, "checkpoint_step": args.step, "candidate_scale": args.scale,
                    "sample_provenance": sample_records[sid], "observed_speed_mps": observation["speed_mps"],
                    "observed_speed_group": speed_group(observation["speed_mps"]), **metrics, **timing,
                    "raw_file": str(path.relative_to(args.out)), "raw_sha256": sha256(path)}
                rows.append(row); log.write(json.dumps(row) + "\n"); log.flush()
                status = {"stage": "olddev_robustness", "completed_rows": len(rows), "total_rows": len(samples) * len(MODES),
                    "last": {k: row[k] for k in ("sample_id", "mode", "lpips", "ssim")}}
                atomic_json(args.out / "progress.json", status); print(json.dumps(status), flush=True)
    summary = summarize(rows, samples)
    preview_records = []
    for sid in previews:
        with np.load(args.out / "raw" / f"{sid}__truth.npz", allow_pickle=False) as data:
            arrays = {"truth": data["truth"]}
        for mode in MODES:
            with np.load(args.out / "raw" / f"{sid}__{mode}.npz", allow_pickle=False) as data:
                arrays[mode] = data["prediction"]
        path = args.out / f"{sid}-contact.png"; contact(path, arrays)
        preview_records.append({"sample_id": sid, "file": path.name, "sha256": sha256(path)})
    for name, digest in plan["code_sha256"].items():
        if sha256(ROOT / name) != digest:
            raise ValueError("Evaluation source changed during run: " + name)
    if sha256(candidate["path"]) != candidate["sha256"]:
        raise ValueError("Candidate checkpoint changed during evaluation")
    atomic_json(args.out / "results.json", {"status": "complete", "plan": plan, "plan_sha256": sha256(args.out / "plan.json"),
        **summary, "rows": rows, "previews": preview_records, "warmup": warmup,
        "environment": environment(), "metric": engine.metric_identity, "vae_sha256": sha256(VAE)})
    atomic_json(args.out / "progress.json", {"stage": "complete", "completed_rows": len(rows), "total_rows": len(rows),
        "overall_passed": False, "test_evaluated": False})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
