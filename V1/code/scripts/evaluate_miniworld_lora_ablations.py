"""Paired causal UVE controls for one LoRA checkpoint on the 32 new-dev windows.

This is a development diagnostic, never a test release or a final quality gate.
It imports the frozen training/evaluation contracts without changing them.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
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
from miniworld_motion_condition import condition_for_motion, causal_current_speed
from miniworld_experiment_condition import deterministic_donors, feature_diagnostics, validate_donor
from evaluate_miniworld_motion import MotionEngine, contact, wrong_speed_sample
from evaluate_miniworld_expanded import score_prediction, sample_seed, tensor_digest
from evaluate_miniworld_lora import EVAL_SOURCES, atomic_npz, validate_candidate
from prepare_miniworld_optimize_cache import inventory, load_sample
from train_miniworld_matched import atomic_json
from summarize_miniworld_expanded import route_bootstrap

MODES = ("correct", "zero_uve", "wrong_uve")
METRICS = ("lpips", "ssim", "psnr_db", "generation_seconds")
SEED = 17
SOURCES = tuple(dict.fromkeys((*EVAL_SOURCES, "scripts/evaluate_miniworld_lora_ablations.py",
    "scripts/summarize_miniworld_expanded.py")))
OBSERVED_FIELDS = ("sample_id", "route", "split", "partition", "recording_day",
    "cutoff_timestamp_s", "history_timestamp_s", "history_speed_timestamp_s",
    "history_speed_mps", "initial_latent", "intrinsic", "uve_features")


def require_dev(sample):
    if sample["partition"] != "dev" or sample["split"] != "val":
        raise ValueError("Only new development samples are accepted")
    if sample.get("eval_partition", "dev") != "dev":
        raise ValueError("Conflicting development partition")


def newdev_ids(inv, manifest):
    """Reject the old dev cohort and expanded/test access before loading any NPZ."""
    if set(inv["partitions"]) != {"dev"}:
        raise ValueError("Inventory access must be restricted to new dev")
    if manifest.get("schema") != "miniworld-optimize-single-camera-v1" or manifest.get("status") != "complete":
        raise ValueError("Expected the complete optimization manifest, not old development")
    selected = {sid: row for sid, row in inv["data_rows"].items() if row["eval_partition"] == "dev"}
    counts = Counter(row["route"] for row in selected.values())
    if len(selected) != 32 or len(counts) != 4 or set(counts.values()) != {8} or len({r["recording_day"] for r in selected.values()}) != 4:
        raise ValueError("Require all 32 new-dev windows, eight per route on four recording days")
    if any(row["split"] != "val" for row in selected.values()):
        raise ValueError("New-dev source split must be val")
    return sorted(selected)


def observed_input(sample):
    """Allowlist inference inputs, excluding all target RGB/latents/future fields."""
    require_dev(sample)
    return {key: sample[key] for key in OBSERVED_FIELDS}


def build_condition(sample, mode, scale, donor=None, device="cuda"):
    if mode not in (*MODES, "wrong_speed") or scale not in (.01, 0.):
        raise ValueError("Use declared ablation modes and scale .01 or 0")
    source = observed_input(sample)
    synthetic = None
    selected_donor = None
    if mode in ("wrong_uve", "wrong_speed"):
        if donor is None:
            raise ValueError("Wrong-condition arms require a fixed different-route donor")
        selected_donor = observed_input(donor)
        validate_donor(source, selected_donor)
        if source["uve_features"].shape != selected_donor["uve_features"].shape:
            raise ValueError("Recipient and donor observed feature shapes must match")
    elif donor is not None:
        raise ValueError("Correct/zero arms cannot consume a donor")
    if mode == "wrong_speed":
        source, synthetic = wrong_speed_sample(source, selected_donor)
    feature_mode = {"correct": "correct", "zero_uve": "zero", "wrong_uve": "wrong", "wrong_speed": "correct"}[mode]
    condition, meta = condition_for_motion(source, rollout_frames=3, fps=10., units_per_meter=scale,
        feature_mode=feature_mode, donor=selected_donor if mode == "wrong_uve" else None, device=device)
    if synthetic is not None:
        meta.update(synthetic)
    return condition, meta


def condition_hashes(condition):
    return {"condition_sha256": tensor_digest(condition), "pose_sha256": tensor_digest(condition[:, :, :720]),
        "uve_sha256": tensor_digest(condition[:, :, 720:1104]), "validity_sha256": tensor_digest(condition[:, :, 1104:]),
        "condition_shape": list(condition.shape), "condition_dtype": str(condition.dtype)}


def check_conditions(conditions):
    """Check controlled tensors before any arm is passed to the model."""
    if set(conditions) not in (set(MODES), set((*MODES, "wrong_speed"))):
        raise ValueError("Incomplete or unknown condition arms")
    correct, zero, wrong = (conditions[mode] for mode in MODES)
    if correct.ndim != 5 or tuple(correct.shape[:3]) != (1, 3, 1105):
        raise ValueError("Expected packed [1,3,1105,H,W] conditions")
    if any(value.shape != correct.shape or not torch.isfinite(value).all() for value in conditions.values()):
        raise ValueError("Condition shapes differ or contain nonfinite values")
    if not torch.equal(correct[:, :, :720], zero[:, :, :720]) or not torch.equal(correct[:, :, :720], wrong[:, :, :720]):
        raise ValueError("Zero/wrong UVE controls changed recipient pose")
    if torch.count_nonzero(zero[:, :, 720:]) or not torch.all(correct[:, :, 1104:] == 1) or not torch.all(wrong[:, :, 1104:] == 1):
        raise ValueError("Zero UVE must disable only feature/validity channels; others require valid UVE")
    if "wrong_speed" in conditions and not torch.equal(correct[:, :, 720:], conditions["wrong_speed"][:, :, 720:]):
        raise ValueError("Wrong-speed arm changed UVE features or validity")
    return {"pose_preserved_for_zero_and_wrong_uve": True, "zero_uve_and_validity_are_zero": True,
        "wrong_uve_changes_feature_values": not torch.equal(correct[:, :, 720:1104], wrong[:, :, 720:1104]),
        "wrong_speed_changes_pose": None if "wrong_speed" not in conditions else not torch.equal(correct[:, :, :720], conditions["wrong_speed"][:, :, :720])}


def noise_for(sample, device="cuda"):
    require_dev(sample)
    seed = sample_seed(sample["sample_id"], SEED)
    shape = (1, 48, 3, *sample["initial_latent"].shape[-2:])
    return torch.randn(shape, generator=torch.Generator(device=device).manual_seed(seed), device=device), seed


def sample_provenance(sample, inv):
    """Record only recipient/donor observations, never future label metadata."""
    require_dev(sample)
    sid = sample["sample_id"]
    return {**{k: sample[k] for k in ("sample_id", "route", "split", "partition", "recording_day", "cutoff_timestamp_s")},
        "source_npz": inv["data_rows"][sid]["file"], "source_sha256": inv["data_rows"][sid]["sha256"],
        "cache_file": inv["cache_rows"][sid]["file"], "cache_sha256": inv["cache_rows"][sid]["sha256"],
        "history_timestamp_s": torch.as_tensor(sample["history_timestamp_s"]).tolist(),
        "history_speed_timestamp_s": torch.as_tensor(sample["history_speed_timestamp_s"]).tolist(),
        "causal_speed": causal_current_speed(sample), "last_observed_uve_sha256": tensor_digest(sample["uve_features"][-1]),
        "observed_seed_sha256": tensor_digest(sample["initial_latent"]), "intrinsic_sha256": tensor_digest(sample["intrinsic"])}


@torch.inference_mode()
def generate_arm(engine, sample, condition, noise):
    """Fixed eight-step sampler and FP32 streaming VAE; no label access."""
    from miniworld_sequential import sample_sequential
    from miniworld.vae.codec import StreamingVAEDecoder
    source = observed_input(sample)
    engine.activate("motion")
    if engine.vae.dtype != torch.float32:
        raise ValueError("Ablations require the frozen FP32 VAE decode contract")
    seed = source["initial_latent"].to("cuda")
    decoder = StreamingVAEDecoder(engine.vae)
    pieces, decode_seconds = [], []

    def on_chunk(latent, record):
        torch.cuda.synchronize(); started = time.perf_counter()
        with torch.autocast("cuda", enabled=False):
            pieces.append(decoder.step(latent.float()))
        torch.cuda.synchronize(); decode_seconds.append(time.perf_counter() - started)

    decoder.begin(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    started = time.perf_counter()
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = sample_sequential(engine.model.net, seed, condition, steps=8, cfg_scale=1., noise=noise,
                timestep_shift=engine.model.timestep_shift, on_chunk=on_chunk)
    finally:
        decoder.end()
    torch.cuda.synchronize(); elapsed = time.perf_counter() - started
    rgb = torch.cat(pieces, dim=2)[0].permute(1, 2, 3, 0).clamp(-1, 1)
    if not torch.isfinite(rgb).all() or not torch.isfinite(result.latents).all():
        raise ValueError("Generated RGB or latent is nonfinite")
    pred = ((rgb + 1) * 127.5).round().byte().cpu().numpy()
    if pred.shape != (9, 256, 448, 3):
        raise ValueError("Expected unmodified nine-frame RGB prediction")
    return pred, result.latents.detach().float().cpu(), {"generation_seconds": elapsed,
        "decode_chunk_seconds": decode_seconds, "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "sampling_steps": 8, "cfg": 1., "vae_dtype": "float32", "sampler": result.metadata}


def validate_rows(rows, samples, modes):
    expected = {(sample["sample_id"], mode) for sample in samples for mode in modes}
    observed = [(row["sample_id"], row["mode"]) for row in rows]
    if len(observed) != len(set(observed)) or set(observed) != expected:
        raise ValueError("Incomplete or duplicate paired new-dev rows")
    by_id = {s["sample_id"]: s for s in samples}
    grouped = defaultdict(dict)
    for row in rows:
        require_dev(row)
        if any(row[k] != by_id[row["sample_id"]][k] for k in ("route", "recording_day", "partition", "split")):
            raise ValueError("Evaluation row identity changed")
        if any(not np.isfinite(row[metric]) for metric in METRICS) or row["generation_seconds"] < 0:
            raise ValueError("Nonfinite metrics or invalid elapsed time")
        if row["evaluated_frame_indices"] != list(range(1, 9)):
            raise ValueError("Quality metrics must use future frames 1 through 8 only")
        grouped[row["sample_id"]][row["mode"]] = row
    for arms in grouped.values():
        for key in ("noise_sha256", "noise_seed", "observed_seed_sha256"):
            values = {row[key] for row in arms.values()}
            if len(values) != 1 or None in values:
                raise ValueError("Paired arms differ in noise or observed seed")
        if len({arms[mode]["pose_sha256"] for mode in MODES}) != 1:
            raise ValueError("Feature ablations changed pose")
        if "wrong_speed" in arms and any(arms["correct"][k] != arms["wrong_speed"][k] for k in ("uve_sha256", "validity_sha256")):
            raise ValueError("Speed ablation changed UVE")


def summarize(rows, samples, modes):
    validate_rows(rows, samples, modes)
    routes = sorted({sample["route"] for sample in samples})
    lookup = {(row["sample_id"], row["mode"]): row for row in rows}
    by_route = {route: sorted(s["sample_id"] for s in samples if s["route"] == route) for route in routes}
    route_means = {mode: {route: {metric: float(np.mean([lookup[sid, mode][metric] for sid in by_route[route]]))
        for metric in METRICS} for route in routes} for mode in modes}
    means = {mode: {metric: float(np.mean([route_means[mode][route][metric] for route in routes]))
        for metric in METRICS} for mode in modes}
    paired = {}
    for other in modes:
        if other == "correct":
            continue
        values = {}
        for metric in METRICS:
            deltas = {route: float(np.mean([lookup[sid, "correct"][metric] - lookup[sid, other][metric]
                for sid in by_route[route]])) for route in routes}
            interval = route_bootstrap([deltas[route] for route in routes], samples=10000, seed=SEED)
            low, high = interval["route_bootstrap_95pct"]
            values[metric] = {**interval, "per_route": deltas,
                "correct_improves_entire_95pct_interval": high < 0 if metric in ("lpips", "generation_seconds") else low > 0}
        paired["correct_minus_" + other] = values
    return {"summary": means, "per_route": route_means, "paired_differences": paired,
        "aggregation": "Future frames 1..8 per window; paired windows within route; four equally weighted complete routes",
        "ci_limitation": "Descriptive development bootstrap of only four routes, 10000 draws with seed 17; no independent-test claim",
        "overall_passed": False, "test_evaluated": False}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--data-run", type=Path, required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--scale", type=float, choices=(.01, 0.), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--include-wrong-speed", action="store_true", help="Also substitute the fixed donor's last past speed, using the existing synthetic wrong-speed semantics")
    return p


@torch.inference_mode()
def main():
    args = parser().parse_args()
    if args.step <= 0:
        raise ValueError("Checkpoint step must be positive")
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("Preserve prior artifacts; choose a fresh output directory")
    setup()
    inv = inventory(args.data_run, partitions={"dev"})
    manifest = json.loads(Path(inv["manifest_path"]).read_text())
    sample_ids = newdev_ids(inv, manifest)
    samples = [load_sample(args.data_run, inv, sid) for sid in sample_ids]
    for sample in samples:
        require_dev(sample)
    candidate = validate_candidate(args.run / f"training/checkpoint-{args.step}.pt", args.step,
        args.run, inv, {sample["recording_day"] for sample in samples}, sha256(BASE))
    by_id = {sample["sample_id"]: sample for sample in samples}
    donors = deterministic_donors(samples, seed=SEED)
    provenance = {sid: sample_provenance(by_id[sid], inv) for sid in sample_ids}
    modes = (*MODES, "wrong_speed") if args.include_wrong_speed else MODES
    first_per_route = {}
    for sample in samples:
        first_per_route.setdefault(sample["route"], sample["sample_id"])
    fixed_previews = [first_per_route[route] for route in sorted(first_per_route)]
    args.out.mkdir(parents=True, exist_ok=True)
    plan = {"schema": "miniworld-lora-newdev-ablations-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": shlex.join([sys.executable, *sys.argv]), "cohort": "newdev32", "partition": "dev",
        "data_run": str(args.data_run.resolve()), "manifest_sha256": inv["manifest_sha256"],
        "cache_index_sha256": inv["cache_index_sha256"], "candidate": candidate, "scale": args.scale,
        "samples": [provenance[sid] for sid in sample_ids], "donors": donors,
        "donor_policy": "Existing deterministic_donors(seed=17): different route in newdev, prefer different recording day; identity metadata only",
        "donor_causality": "Each donor supplies only observations through its own cutoff; wrong condition is an explicitly synthetic pairing, never the recipient future",
        "modes": list(modes), "sampling_steps": 8, "cfg": 1., "vae_dtype": "float32", "seed": SEED,
        "noise_policy": "One per-window Gaussian tensor reused for all modes; mode names never enter its seed",
        "mode_order": "Rotate declared mode order by sorted sample index to reduce timing order bias",
        "zero_policy": "Keep 720 recipient pose channels; set 384 UVE and one validity channel to zero",
        "wrong_uve_policy": "Keep recipient observed seed, intrinsics, speed, pose and validity; replace only last causal UVE with fixed donor",
        "wrong_speed_policy": "Optional existing wrong_speed_sample: substitute donor's last observed speed into recipient observation timeline; explicitly synthetic",
        "fixed_preview_sample_ids": fixed_previews, "preview_rule": "Lexicographically first sample_id within each of the four routes, before scoring",
        "metric_frames": list(range(1, 9)), "aggregation": "Future frames within window; windows within route; equal four-route mean",
        "paired_ci": "Correct minus each control, paired by sample then route; complete-route percentile bootstrap, 10000 draws, seed 17",
        "timing_scope": "Synchronized sampler plus FP32 streaming VAE; excludes UVE/seed encoding, condition preparation, CPU metrics and file I/O",
        "output_policy": "Unmodified model RGB and latent NPZ for every arm/window; no RGB blending, anchoring or repeat gate",
        "quality_scope": "New-development diagnostic only; olddev16 excluded; sealed test64 unopened; never a final success claim",
        "warmup": "One full eight-step correct arm on first new-dev window, excluded from metrics/timing summary",
        "code_sha256": {name: sha256(ROOT / name) for name in SOURCES}}
    atomic_json(args.out / "plan.json", plan)
    engine = MotionEngine(inv); engine.vae.dtype = torch.float32
    if any(parameter.dtype != torch.float32 for parameter in engine.vae.model.parameters()):
        raise ValueError("VAE parameters must remain FP32")
    cfg = candidate["lora_configuration"]
    lora = inject_attention_lora(engine.model, rank=cfg["rank"], alpha=cfg["alpha"])
    if lora.configuration() != cfg or sha256(candidate["path"]) != candidate["sha256"]:
        raise ValueError("Installed LoRA or checkpoint identity changed")
    state = torch.load(candidate["path"], map_location="cpu", weights_only=True)
    lora.load_state_dict(state["lora"], strict=True)
    engine.states["motion"] = state["adapter"]; engine.active = None; engine.model.eval()
    del state
    warm_condition, _ = build_condition(samples[0], "correct", args.scale)
    warm_noise, _ = noise_for(samples[0])
    _, _, warm_timing = generate_arm(engine, samples[0], warm_condition, warm_noise)
    del warm_condition, warm_noise
    rows = []
    with (args.out / "rows.jsonl").open("x") as log:
        for index, sample in enumerate(samples):
            sid = sample["sample_id"]; donor = by_id[donors[sid]]
            conditions, metadata, preparation_seconds = {}, {}, {}
            for mode in modes:
                torch.cuda.synchronize(); started = time.perf_counter()
                conditions[mode], metadata[mode] = build_condition(sample, mode, args.scale,
                    donor=donor if mode in ("wrong_uve", "wrong_speed") else None)
                torch.cuda.synchronize(); preparation_seconds[mode] = time.perf_counter() - started
            controls = check_conditions(conditions)
            hashes = {mode: condition_hashes(conditions[mode]) for mode in modes}
            features = feature_diagnostics(observed_input(sample), observed_input(donor))
            noise, noise_seed = noise_for(sample); noise_hash = tensor_digest(noise)
            atomic_npz(args.out / "raw" / f"{sid}__truth.npz", truth=sample["rgb"].numpy())
            start_mode = index % len(modes)
            for mode in (*modes[start_mode:], *modes[:start_mode]):
                pred, latents, timing = generate_arm(engine, sample, conditions[mode], noise)
                if tensor_digest(noise) != noise_hash or condition_hashes(conditions[mode]) != hashes[mode]:
                    raise ValueError("Sampler mutated fixed noise or condition")
                path = args.out / "raw" / f"{sid}__{mode}.npz"
                atomic_npz(path, prediction=pred, latents=latents.numpy())
                started = time.perf_counter()
                metrics = score_prediction(engine.metric, pred, sample["rgb"].numpy())
                row = {**{k: sample[k] for k in ("sample_id", "route", "split", "partition", "recording_day")},
                    "mode": mode, "cohort": "newdev32", "checkpoint_step": args.step, "scale": args.scale,
                    **metrics, **timing, **hashes[mode], "cpu_metric_seconds": time.perf_counter() - started,
                    "condition_seconds": preparation_seconds[mode], "condition_metadata": metadata[mode],
                    "noise_seed": noise_seed, "noise_sha256": noise_hash,
                    "observed_seed_sha256": provenance[sid]["observed_seed_sha256"], "recipient": provenance[sid],
                    "donor": provenance[donor["sample_id"]] if mode in ("wrong_uve", "wrong_speed") else None,
                    "control_checks": controls, "feature_diagnostics": features,
                    "raw_file": str(path.relative_to(args.out)), "raw_sha256": sha256(path)}
                rows.append(row); log.write(json.dumps(row) + "\n"); log.flush()
                progress = {"stage": "newdev_ablation", "completed_rows": len(rows), "total_rows": len(samples) * len(modes),
                    "last": {k: row[k] for k in ("sample_id", "mode", "lpips", "ssim")}}
                atomic_json(args.out / "progress.json", progress); print(json.dumps(progress), flush=True)
            del conditions, noise
    summary = summarize(rows, samples, modes)
    previews = []
    for sid in fixed_previews:
        with np.load(args.out / "raw" / f"{sid}__truth.npz", allow_pickle=False) as data:
            arrays = {"truth": data["truth"]}
        for mode in modes:
            with np.load(args.out / "raw" / f"{sid}__{mode}.npz", allow_pickle=False) as data:
                arrays[mode] = data["prediction"]
        path = args.out / f"{sid}-contact.png"; contact(path, arrays)
        previews.append({"sample_id": sid, "route": by_id[sid]["route"], "file": path.name, "sha256": sha256(path)})
    for name, digest in plan["code_sha256"].items():
        if sha256(ROOT / name) != digest:
            raise ValueError("Evaluation source changed while running: " + name)
    if sha256(candidate["path"]) != candidate["sha256"]:
        raise ValueError("Checkpoint changed while running")
    atomic_json(args.out / "results.json", {"status": "complete", "plan": plan, "plan_sha256": sha256(args.out / "plan.json"),
        **summary, "rows": rows, "previews": previews, "environment": environment(), "metric": engine.metric_identity,
        "metric_sanity": engine.metric_sanity, "model": engine.model_info, "vae_sha256": sha256(VAE), "warmup": warm_timing})
    atomic_json(args.out / "progress.json", {"stage": "complete", "completed_rows": len(rows), "total_rows": len(rows),
        "overall_passed": False, "test_evaluated": False})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
