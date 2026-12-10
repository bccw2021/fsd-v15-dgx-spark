"""New-development-only LoRA evaluation, with baselines finished before injection."""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import shlex
import sys
import numpy as np
import torch

from miniworld_runtime import ROOT, BASE, setup, environment, sha256
from miniworld_lora import AttentionLoRA, LoRALinear, inject_attention_lora
from train_miniworld_matched import atomic_json
from train_miniworld_lora import SOURCES as TRAIN_SOURCES, checkpoint_training_info, assert_days_disjoint, verify_code
from prepare_miniworld_optimize_cache import inventory, load_sample
from evaluate_miniworld_motion import MotionEngine, contact
from evaluate_miniworld_expanded import score_prediction
from diagnose_miniworld_quality import generate

BASELINES = ("repeat_current", "incumbent", "frozen_base")
EVAL_SOURCES = tuple(dict.fromkeys((*TRAIN_SOURCES, "scripts/evaluate_miniworld_lora.py",
    "scripts/evaluate_miniworld_motion.py", "scripts/evaluate_miniworld_expanded.py",
    "scripts/diagnose_miniworld_quality.py", "scripts/miniworld_sequential.py",
    "scripts/measure_miniworld_perceptual.py", "scripts/run_miniworld_motion.py",
    "scripts/run_miniworld_single.py", "source/MiniWorld/miniworld/vae/codec.py",
    "source/MiniWorld/miniworld/vae/wan22_vae.py")))


def lora_contract(config):
    targets = [f"blocks.{index}.attn.{field}" for index in range(28) for field in ("qkv", "proj")]
    return AttentionLoRA(config["lora_rank"], config["lora_alpha"], targets).configuration()


def validate_candidate(path, step, run, inv, dev_days, expected_base):
    path = Path(path); state = torch.load(path, map_location="cpu", weights_only=True); config = state["config"]
    if state["step"] != step or state["plan_sha256"] != sha256(Path(run) / "experiment-plan.json"):
        raise ValueError("Candidate step or plan identity differs")
    if json.loads((Path(run) / "experiment-plan.json").read_text())["config"] != config:
        raise ValueError("Candidate config differs from its immutable training plan")
    if (config["data_kind"] != "optimize" or config["manifest_sha256"] != inv["manifest_sha256"]
            or config["cache_index_sha256"] != inv["cache_index_sha256"]):
        raise ValueError("Candidate/new-development data identity mismatch")
    if config["base_sha256"] != expected_base:
        raise ValueError("Candidate pretrained base differs")
    verify_code(config)
    expected_lora = lora_contract(config)
    if state["lora_configuration"] != expected_lora or state["lora"]["_extra_state"] != expected_lora:
        raise ValueError("Candidate LoRA rank/alpha/targets/configuration differs")
    history = checkpoint_training_info(path, expected_base)
    assert_days_disjoint(history["training_recording_days"], dev_days)
    return {"path": str(path.resolve()), "sha256": sha256(path), "step": step,
            "lora_configuration": expected_lora, "training_provenance": history}


def run_evaluation_schedule(samples, checkpoints, scales, *, baseline_predict, install_lora,
                            load_candidate, candidate_predict, record):
    """Finish every baseline before any LoRA can be installed or become nonzero."""
    if not samples or any(s["partition"] != "dev" for s in samples):
        raise ValueError("Only nonempty development samples are accepted")
    if not checkpoints or not scales or len(set(scales)) != len(scales) or not set(scales) <= {0., .01}:
        raise ValueError("Supply candidates and distinct predeclared scales 0/.01")
    for sample in samples:
        for mode in BASELINES:
            pred, latents, timing = baseline_predict(sample, mode)
            record(sample, mode, pred, latents, timing)
    install_lora(checkpoints[0])
    for checkpoint in checkpoints:
        load_candidate(checkpoint)
        for scale in scales:
            mode = f"lora{checkpoint['step']}_scale{scale}"
            for sample in samples:
                pred, latents, timing = candidate_predict(sample, scale)
                record(sample, mode, pred, latents, timing)


def atomic_npz(path, **arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as handle:
        np.savez_compressed(handle, **arrays); handle.flush(); os.fsync(handle.fileno())
    os.replace(temp, path)


def summarize(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows: groups[row["mode"]][row["route"]].append(row)
    return {mode: {metric: float(np.mean([np.mean([r[metric] for r in values]) for values in routes.values()]))
                  for metric in ("lpips", "ssim", "psnr_db")}
            for mode, routes in groups.items()}


def validate_row_coverage(rows, sample_ids, modes):
    expected = {(sid, mode) for sid in sample_ids for mode in modes}
    observed = [(row["sample_id"], row["mode"]) for row in rows]
    if len(observed) != len(set(observed)) or set(observed) != expected:
        raise ValueError("Incomplete or duplicate paired development evaluation rows")
    for sid in sample_ids:
        hashes = {row.get("noise_sha256") for row in rows if row["sample_id"] == sid and row["mode"] != "repeat_current"}
        if len(hashes) != 1 or None in hashes:
            raise ValueError("Generated comparisons must share the same per-window Gaussian noise")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--data-run", type=Path, required=True)
    p.add_argument("--data-kind", choices=("optimize",), default="optimize")
    p.add_argument("--steps", type=int, nargs="+", default=[500, 1000])
    p.add_argument("--scales", type=float, choices=(.01, 0.), nargs="+", default=[.01, 0.])
    p.add_argument("--out", type=Path)
    return p


def main():
    args = parser().parse_args(); setup()
    if sorted(set(args.steps)) != args.steps or not args.steps or args.steps[0] <= 0:
        raise ValueError("Candidate steps must be distinct, positive and increasing")
    if len(set(args.scales)) != len(args.scales): raise ValueError("Duplicate scales")
    inv = inventory(args.data_run, partitions={"dev"})
    samples = [load_sample(args.data_run, inv, sid) for sid, row in sorted(inv["data_rows"].items()) if row["eval_partition"] == "dev"]
    if not samples or any(s["partition"] != "dev" for s in samples): raise ValueError("New development only")
    dev_days = {s["recording_day"] for s in samples}; base_hash = sha256(BASE)
    checkpoints = [validate_candidate(args.run / f"training/checkpoint-{step}.pt", step, args.run, inv, dev_days, base_hash) for step in args.steps]
    if any(row["lora_configuration"] != checkpoints[0]["lora_configuration"] for row in checkpoints):
        raise ValueError("All evaluation candidates must share one installed LoRA configuration")
    old = ROOT / "runs/miniworld-motion-20261207"; incumbent_path = old / "training/checkpoint-1000.pt"
    incumbent_history = checkpoint_training_info(incumbent_path, base_hash)
    assert_days_disjoint(incumbent_history["training_recording_days"], dev_days)
    out = args.out or args.run / "dev-evaluation"; out.mkdir(parents=True, exist_ok=True)
    if (out / "plan.json").exists(): raise FileExistsError("Evaluation output already exists; preserve earlier runs")
    plan = {"command": shlex.join([sys.executable, *sys.argv]), "samples": [{k: s[k] for k in ("sample_id", "route", "recording_day", "partition")} for s in samples],
        "manifest_sha256": inv["manifest_sha256"], "cache_index_sha256": inv["cache_index_sha256"], "checkpoints": checkpoints,
        "incumbent": incumbent_history, "scales": args.scales, "sampling_steps": 8, "cfg": 1., "seed": 17,
        "quality_scope": "New development tuning only; test samples remain unopened; no final success claim",
        "metric_frames": list(range(1, 9)), "aggregation": "Future frames within window; windows within route; equal route means",
        "timing_scope": "Synchronized sampler plus FP32 causal VAE decode; excludes UVE, seed encode, condition preparation, CPU metrics and file I/O",
        "baseline_order": "All repeat/incumbent/frozen-base rows finish before LoRA injection; candidates follow",
        "code_sha256": {name: sha256(ROOT / name) for name in EVAL_SOURCES}}
    atomic_json(out / "plan.json", plan)
    from run_miniworld_motion import inventory as old_inventory
    engine = MotionEngine(old_inventory(old)); engine.scale = .01
    engine.register("motion", incumbent_path, 1000, old)
    incumbent = {key: value.clone() for key, value in engine.states["motion"].items()}
    engine.warmup(samples[0]); lora_handle = []; rows = []; saved_files = []
    first_per_route = {}
    for sample in samples:
        first_per_route.setdefault(sample["route"], sample["sample_id"])
        atomic_npz(out / "raw" / f"{sample['sample_id']}__truth.npz", truth=sample["rgb"].numpy())

    def baseline_predict(sample, mode):
        if lora_handle or any(isinstance(module, LoRALinear) for module in engine.model.modules()):
            raise ValueError("Baseline cannot run after attention LoRA injection")
        if mode == "repeat_current":
            return np.repeat(sample["rgb"][:1].numpy(), 9, axis=0), None, {"generation_seconds": 0.}
        if mode == "incumbent":
            engine.states["motion"] = incumbent; engine.active = None
            return generate(engine, sample, 8, 1., .01)
        if mode == "frozen_base": return engine.generate(sample, "static_base")
        raise ValueError("Unknown baseline mode")

    def install_lora(checkpoint):
        cfg = checkpoint["lora_configuration"]
        adapter = inject_attention_lora(engine.model, rank=cfg["rank"], alpha=cfg["alpha"])
        if adapter.configuration() != cfg: raise ValueError("Installed LoRA differs from checkpoint")
        lora_handle.append(adapter); engine.model.eval()

    def load_candidate(checkpoint):
        if sha256(checkpoint["path"]) != checkpoint["sha256"]: raise ValueError("Candidate changed during evaluation")
        state = torch.load(checkpoint["path"], map_location="cpu", weights_only=True)
        lora_handle[0].load_state_dict(state["lora"], strict=True)
        engine.states["motion"] = state["adapter"]; engine.active = None; engine.model.eval()

    def record(sample, mode, pred, latents, timing):
        sid = sample["sample_id"]; arrays = {"prediction": pred}
        if latents is not None: arrays["latents"] = latents.detach().float().cpu().numpy()
        path = out / "raw" / f"{sid}__{mode}.npz"; atomic_npz(path, **arrays)
        row = {**{k: sample[k] for k in ("sample_id", "route", "recording_day", "partition")}, "mode": mode,
               **score_prediction(engine.metric, pred, sample["rgb"].numpy()), **timing,
               "raw_file": str(path.relative_to(out)), "raw_sha256": sha256(path)}
        rows.append(row); saved_files.append({"sample_id": sid, "mode": mode, "file": row["raw_file"], "sha256": row["raw_sha256"]})
        log.write(json.dumps(row) + "\n"); log.flush()
        status = {"completed_rows": len(rows), "last": {k: row[k] for k in ("sample_id", "mode", "lpips", "ssim")}}
        atomic_json(out / "progress.json", status); print(json.dumps(status), flush=True)

    with (out / "rows.jsonl").open("x") as log:
        run_evaluation_schedule(samples, checkpoints, args.scales, baseline_predict=baseline_predict,
            install_lora=install_lora, load_candidate=load_candidate,
            candidate_predict=lambda sample, scale: generate(engine, sample, 8, 1., scale), record=record)
    candidates = [f"lora{checkpoint['step']}_scale{scale}" for checkpoint in checkpoints for scale in args.scales]
    validate_row_coverage(rows, [sample["sample_id"] for sample in samples], [*BASELINES, *candidates])
    summary = summarize(rows)
    chosen = min(candidates, key=lambda name: (summary[name]["lpips"],
        int(name.split("_scale")[0][4:]), float(name.split("_scale")[1])))
    for sid in first_per_route.values():
        arrays = {"truth": np.load(out / "raw" / f"{sid}__truth.npz")["truth"]}
        for mode in (*BASELINES, chosen): arrays[mode] = np.load(out / "raw" / f"{sid}__{mode}.npz")["prediction"]
        contact(out / f"{sid}-contact.png", arrays)
    atomic_json(out / "results.json", {"plan": plan, "summary": summary, "rows": rows,
        "selected_by_dev_lpips": chosen, "selected": summary[chosen], "selection_is_final_test_authorization": False,
        "raw_files": saved_files, "environment": environment(), "metric": engine.metric_identity})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__": main()
