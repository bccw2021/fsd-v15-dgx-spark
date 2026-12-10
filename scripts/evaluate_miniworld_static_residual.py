"""CPU development-only restoration of the observed static-codec residual.

This two-value grid is declared after inspecting weak auxiliary2048 development results.
It is a further tuning experiment, never independent evidence or a new gate.
Only generated RGB, the current observed RGB and decoded current-only static prior enter restoration.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import sys
import time

import numpy as np
import torch

from miniworld_runtime import ROOT, sha256
from train_miniworld_matched import atomic_json
from evaluate_miniworld_lora import atomic_npz
from evaluate_miniworld_expanded import score_prediction
from measure_miniworld_perceptual import load_metric
from summarize_miniworld_expanded import route_bootstrap

BETAS = (.5, 1.)
SOURCE_MODE = "image_auxiliary2048_rho0.5"
STATIC_MODE = "static_prior_decode"
BASELINES = ("repeat_current", "frozen_base", "incumbent", SOURCE_MODE)
METRICS = ("lpips", "ssim", "psnr_db")


def restore_static_residual(generated, current, static_decoded, beta):
    """Restore a current-only codec residual; inputs contain no target frames."""
    if beta not in (0., .5, 1.): raise ValueError("Only fixed diagnostic beta values are supported")
    if (generated.dtype != np.uint8 or static_decoded.dtype != np.uint8
            or current.dtype != np.uint8 or generated.shape != static_decoded.shape
            or generated.ndim != 4 or current.shape != generated.shape[1:]):
        raise ValueError("Expected matching uint8 video and observed frame")
    value = generated.astype(np.float32) + float(beta)*(current.astype(np.float32)[None]-static_decoded.astype(np.float32))
    return np.rint(value.clip(0,255)).astype(np.uint8)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or torch.cuda.is_available():
        raise RuntimeError("Require an explicitly CPU-only environment")
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("Preserve existing evidence")
    result_path, audit_path = args.source / "results.json", args.source / "audit.json"
    result, audit = json.loads(result_path.read_text()), json.loads(audit_path.read_text())
    if audit["status"] != "passed" or sha256(result_path) != audit["source_sha256"]["results"]:
        raise ValueError("Require an unchanged independently audited source")
    samples = result["plan"]["samples"]
    if len(samples) != 32 or any(s["partition"] != "dev" for s in samples):
        raise ValueError("Only the fixed 32 development samples are allowed")
    routes = sorted({s["route"] for s in samples})
    if len(routes) != 4:
        raise ValueError("Expected four development routes")
    lookup = {(r["sample_id"], r["mode"]): r for r in result["rows"]}
    sources = ("scripts/evaluate_miniworld_static_residual.py",
        "scripts/evaluate_miniworld_expanded.py", "scripts/measure_miniworld_perceptual.py",
        "scripts/summarize_miniworld_expanded.py")
    args.out.mkdir(parents=True)
    plan = {"schema": "miniworld-static-codec-residual-dev-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(args.source.resolve()), "results_sha256": sha256(result_path), "audit_sha256": sha256(audit_path),
        "samples": samples, "source_mode": SOURCE_MODE, "betas": BETAS, "static_mode": STATIC_MODE, "stationary_gate": False,
        "formula": "round_to_even(clip(generated+beta*(observed_frame0-static_prior_decoded),0,255)), uint8",
        "development_tuning": "Declared after inspecting weak auxiliary2048 development results; no independent claim",
        "baselines": BASELINES, "metric_frames": list(range(1, 9)), "bootstrap_draws": 10000, "bootstrap_seed": 17,
        "source_sha256": {name: sha256(ROOT / name) for name in sources},
        "command": shlex.join([sys.executable, *sys.argv])}
    atomic_json(args.out / "plan.json", plan)
    metric, identity = load_metric(ROOT / ".deps/miniworld")
    if identity != result["metric"]:
        raise ValueError("Metric backbone or implementation changed")
    rows, raw_hashes = [], {}; started = time.perf_counter()
    def read(relative, field):
        path = args.source / relative
        digest = sha256(path)
        if digest != audit["raw_artifact_sha256"][relative]:
            raise ValueError("Audited raw file changed")
        raw_hashes[relative] = digest
        with np.load(path, allow_pickle=False) as values:
            value = values[field].copy()
        if value.dtype != np.uint8 or value.shape != (9, 256, 448, 3):
            raise ValueError("Unexpected raw RGB schema")
        return value
    with (args.out / "rows.jsonl").open("x") as log:
        for i, sample in enumerate(samples):
            sid = sample["sample_id"]
            truth = read(f"raw/{sid}__truth.npz", "truth")
            generated = read(lookup[sid, SOURCE_MODE]["raw_file"], "prediction")
            repeat = read(lookup[sid, "repeat_current"]["raw_file"], "prediction")
            current = repeat[0]
            if not np.array_equal(current, truth[0]) or not np.array_equal(repeat, np.repeat(current[None], 9, axis=0)):
                raise ValueError("Observed current frame identity changed")
            static = read(lookup[sid, STATIC_MODE]["raw_file"], "prediction")
            if not np.array_equal(restore_static_residual(generated,current,static,0.),generated):
                raise ValueError("Zero residual must reproduce the audited generation")
            if not np.array_equal(restore_static_residual(static,current,static,1.),repeat):
                raise ValueError("Static identity must reproduce only the observed current frame")
            for baseline in BASELINES:
                row = lookup[sid, baseline]
                # Every reference prediction remains bound, even though its metric is reused.
                read(row["raw_file"], "prediction")
                rows.append({**row, "raw_file": str((args.source/row["raw_file"]).resolve()), "measurement_origin": "audited_reference"})
                log.write(json.dumps(rows[-1]) + "\n")
            for beta in BETAS:
                begin = time.perf_counter()
                prediction = restore_static_residual(generated, current, static, beta)
                elapsed = time.perf_counter() - begin
                mode = f"aux2048_static_residual_beta{beta:g}"
                output = args.out / "raw" / f"{sid}__{mode}.npz"
                atomic_npz(output, prediction=prediction)
                row = {**{k: sample[k] for k in ("sample_id", "route", "recording_day", "partition")},
                    "mode": mode, "beta": beta, "stationary_gate": False, "postprocess_seconds": elapsed,
                    **score_prediction(metric, prediction, truth), "raw_file": str(output.relative_to(args.out)),
                    "raw_sha256": sha256(output), "measurement_origin": "current_cpu_static_codec_residual"}
                rows.append(row); log.write(json.dumps(row) + "\n"); log.flush()
            progress = {"stage": "evaluating", "windows": i + 1, "total": 32, "rows": len(rows),
                        "elapsed_seconds": time.perf_counter() - started}
            atomic_json(args.out / "progress.json", progress)
            if (i + 1) % 8 == 0:
                print(json.dumps(progress), flush=True)
    modes = (*BASELINES, *(f"aux2048_static_residual_beta{b:g}" for b in BETAS))
    per_route = {mode: {route: {metric: float(np.mean([r[metric] for r in rows if r["mode"] == mode and r["route"] == route]))
        for metric in METRICS} for route in routes} for mode in modes}
    means = {mode: {metric: float(np.mean([per_route[mode][route][metric] for route in routes])) for metric in METRICS} for mode in modes}
    comparisons = {mode: {baseline: {metric: route_bootstrap([per_route[mode][route][metric] - per_route[baseline][route][metric] for route in routes], samples=10000, seed=17)
        for metric in METRICS} for baseline in BASELINES} for mode in modes if mode not in BASELINES}
    passes = {mode: all(values[b]["lpips"]["route_bootstrap_95pct"][1] < 0 and values[b]["ssim"]["route_bootstrap_95pct"][0] > 0
        for b in BASELINES[:3]) for mode, values in comparisons.items()}
    for name, digest in plan["source_sha256"].items():
        if sha256(ROOT / name) != digest: raise ValueError("Source changed during static-residual evaluation")
    output = {"status": "complete", "plan": plan, "rows": rows, "summary": means, "per_route": per_route,
        "paired_differences": comparisons, "development_gate": passes,
        "any_development_gate_pass": any(passes.values()), "metric": identity,
        "source_raw_sha256": raw_hashes, "device": "cpu", "elapsed_seconds": time.perf_counter() - started,
        "test_evaluated": False, "overall_passed": False, "additional_static_decode_latency_measured": False,
        "limitation": "Development tuning with multiple comparisons. This is explicit output postprocessing, not an improvement to the model weights. Report additional array-operation cost separately; this variant also requires current-only static-prior video decoding, whose cost is not included in these CPU timings and would have to be added to inference latency."}
    atomic_json(args.out / "results.json", output)
    atomic_json(args.out / "progress.json", {"stage": "complete", "windows": 32, "rows": len(rows)})
    print(json.dumps({"summary": means, "development_gate": passes}), flush=True)


if __name__ == "__main__":
    main()
