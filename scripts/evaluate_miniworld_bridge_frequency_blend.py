"""Fixed CPU-only two-band current-frame blend, after single-alpha dev tuning."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import shlex
import sys
import time
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
import torch
from miniworld_runtime import ROOT, sha256
from train_miniworld_matched import atomic_json
from evaluate_miniworld_lora import atomic_npz
from evaluate_miniworld_expanded import score_prediction
from evaluate_miniworld_postprocess import postprocess
from evaluate_miniworld_bridge_blend import SOURCE_MODE, METRICS, BASELINES as ORIGINAL_BASELINES
from measure_miniworld_perceptual import load_metric
from summarize_miniworld_expanded import route_bootstrap

LOW_ALPHAS = (.5, .75, 1.)
HIGH_ALPHA = .25
ALPHA_REFERENCE = "bridge1024_alpha0.25"
BASELINES = (*ORIGINAL_BASELINES, ALPHA_REFERENCE)
SOURCES = ("scripts/evaluate_miniworld_bridge_frequency_blend.py",
    "scripts/evaluate_miniworld_bridge_blend.py", "scripts/evaluate_miniworld_postprocess.py",
    "scripts/evaluate_miniworld_expanded.py", "scripts/measure_miniworld_perceptual.py",
    "scripts/summarize_miniworld_expanded.py")


def decompose(generated, current):
    if (generated.dtype != np.uint8 or generated.ndim != 4 or generated.shape[-1] != 3
            or generated.shape[0] < 2 or current.dtype != np.uint8 or current.shape != generated.shape[1:]):
        raise ValueError("Require uint8 generated[T,H,W,3] and observed current[H,W,3]")
    pred, now = generated.astype(np.float32), current.astype(np.float32)[None]
    low_pred = gaussian_filter(pred, sigma=(0., 2., 2., 0.), mode="reflect", truncate=4., output=np.float32)
    low_now = gaussian_filter(now, sigma=(0., 2., 2., 0.), mode="reflect", truncate=4., output=np.float32)
    return pred, now, low_pred, low_now


def blend_components(components, alpha_low):
    if alpha_low not in LOW_ALPHAS:
        raise ValueError("Only the three fixed low-frequency coefficients are allowed")
    pred, now, low_pred, low_now = components
    a = np.float32(alpha_low)
    value = (a * low_pred + (np.float32(1.) - a) * low_now
             + np.float32(.25) * (pred - low_pred) + np.float32(.75) * (now - low_now))
    if value.dtype != np.float32 or not np.isfinite(value).all():
        raise ValueError("Frequency blend must remain finite FP32")
    diagnostics = {"preclip_min": float(value.min()), "preclip_max": float(value.max()),
        "future_clipped_fraction": float(np.mean((value[1:] < 0) | (value[1:] > 255)))}
    return np.rint(value).clip(0, 255).astype(np.uint8), diagnostics


def mode_name(alpha): return f"bridge1024_low{alpha:g}_high0.25"


def contact(path, arrays, sid):
    modes = ("truth", "repeat_current", SOURCE_MODE, ALPHA_REFERENCE, *(mode_name(a) for a in LOW_ALPHAS))
    width, height, label = 224, 128, 31
    image = Image.new("RGB", (width * len(modes), 28 + (height + label) * 2), "white")
    draw = ImageDraw.Draw(image)
    draw.text((5, 5), sid + " | fixed future frames 4 and 8 | no motion compensation", fill="black")
    for r, frame in enumerate((4, 8)):
        for c, mode in enumerate(modes):
            x, y = c * width, 28 + r * (height + label)
            draw.text((x + 2, y + 2), mode + f" t={frame / 10:.1f}s", fill="black")
            image.paste(Image.fromarray(arrays[mode][frame]).resize((width, height), Image.Resampling.LANCZOS), (x, y + label))
    path.parent.mkdir(parents=True, exist_ok=True); image.save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--single-alpha", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or torch.cuda.is_available():
        raise RuntimeError("Require an explicitly CPU-only environment")
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    if args.out.exists() and any(args.out.iterdir()): raise FileExistsError("Preserve existing evidence")
    result_path, audit_path = args.source / "results.json", args.source / "audit.json"
    result, audit = json.loads(result_path.read_text()), json.loads(audit_path.read_text())
    if audit.get("status") != "passed" or audit.get("schema") != "miniworld-prior-bridge-development-audit-v1":
        raise ValueError("Require the audited bridge1024 dev source")
    for key, name in (("results", "results.json"), ("plan", "plan.json"), ("rows", "rows.jsonl")):
        if sha256(args.source / name) != audit["source_sha256"][key]: raise ValueError("Audited source changed")
    samples = result["plan"]["samples"]
    routes = sorted({s["route"] for s in samples})
    if (len(samples) != 32 or len({s["sample_id"] for s in samples}) != 32 or len(routes) != 4
            or any(s["partition"] != "dev" for s in samples)
            or any(sum(s["route"] == route for s in samples) != 8 for route in routes)):
        raise ValueError("Only the fixed32 dev/four routes/eight windows each are permitted")
    preview_ids = [min(s["sample_id"] for s in samples if s["route"] == route) for route in routes]
    if sorted(preview_ids) != sorted(result["plan"]["preview_ids"]):
        raise ValueError("First-per-route contacts must match the existing fixed previews")
    single_path = args.single_alpha / "results.json"; single = json.loads(single_path.read_text())
    if (single.get("status") != "complete" or single["plan"]["results_sha256"] != sha256(result_path)
            or single["plan"]["audit_sha256"] != sha256(audit_path) or single["plan"]["samples"] != samples
            or single["plan"] != json.loads((args.single_alpha / "plan.json").read_text())):
        raise ValueError("Single-alpha reference cohort/source changed")
    for name, digest in single["plan"]["source_sha256"].items():
        if sha256(ROOT / name) != digest: raise ValueError("Single-alpha source changed")
    lookup = {(r["sample_id"], r["mode"]): r for r in result["rows"]}
    alpha_rows = {r["sample_id"]: r for r in single["rows"] if r["mode"] == ALPHA_REFERENCE}
    if set(alpha_rows) != {s["sample_id"] for s in samples}: raise ValueError("Missing alpha.25 reference")
    args.out.mkdir(parents=True)
    plan = {"schema": "miniworld-bridge-frequency-blend-dev-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(args.source.resolve()), "results_sha256": sha256(result_path), "audit_sha256": sha256(audit_path),
        "single_alpha_source": str(args.single_alpha.resolve()), "single_alpha_results_sha256": sha256(single_path),
        "single_alpha_plan_sha256": sha256(args.single_alpha / "plan.json"), "samples": samples,
        "source_mode": SOURCE_MODE, "low_alphas": LOW_ALPHAS, "high_alpha": HIGH_ALPHA,
        "gaussian": {"sigma_spatial_px": 2., "sigma_time_channel": 0., "mode": "reflect", "truncate": 4.},
        "formula": "aLow*G(pred)+(1-aLow)*G(current)+.25*(pred-G(pred))+.75*(current-G(current)); uint8->FP32[0,255]; FP32 Gaussian/arithmetic; final rint(round-even)/clip[0,255]/uint8",
        "development_tuning": "Three coefficients fixed before this run's outputs, after viewing single-alpha bridge1024 dev results and sigma2 temporal diagnostics. Adaptive development tuning; not independent or confirmatory evidence.",
        "baselines": BASELINES, "preview_ids": preview_ids, "preview_frames": [4, 8],
        "metric_frames": list(range(1, 9)), "bootstrap_draws": 10000, "bootstrap_seed": 17,
        "gate": "Unchanged strict LPIPS CI upper<0 AND SSIM CI lower>0 versus each repeat_current/frozen_base/incumbent; unadjusted descriptive dev CIs, no final success claim",
        "conditioning": "Only audited generated RGB and observed current RGB enter the pure blend; truth only supplies metric/display labels",
        "timing": "Each alternative charged full shared Gaussian decomposition plus its own blend; model/sampler/VAE time unchanged and historical, not included here",
        "source_sha256": {name: sha256(ROOT / name) for name in SOURCES},
        "versions": {name: version(name) for name in ("numpy", "scipy", "torch", "pillow")},
        "command": shlex.join([sys.executable, *sys.argv])}
    # Immutable declaration is written before any new image or score is made.
    atomic_json(args.out / "plan.json", plan)
    metric, identity = load_metric(ROOT / ".deps/miniworld")
    if identity != result["metric"] or identity != single["metric"]: raise ValueError("Metric identity changed")
    rows, source_hashes, alpha_hashes, raw_hashes, contact_hashes = [], {}, {}, {}, {}
    started = time.perf_counter(); max_alpha_metric_error = 0.
    def read(relative, field):
        path = args.source / relative; digest = sha256(path)
        if digest != audit["raw_artifact_sha256"][relative]: raise ValueError("Audited raw changed")
        source_hashes[relative] = digest
        with np.load(path, allow_pickle=False) as values: value = values[field].copy()
        if value.dtype != np.uint8 or value.shape != (9, 256, 448, 3): raise ValueError("Invalid RGB schema")
        return value
    with (args.out / "rows.jsonl").open("x") as log:
        for i, sample in enumerate(samples):
            sid = sample["sample_id"]; truth = read(f"raw/{sid}__truth.npz", "truth")
            arrays = {mode: read(lookup[sid, mode]["raw_file"], "prediction") for mode in ORIGINAL_BASELINES}
            arrays["truth"] = truth; current = arrays["repeat_current"][0]
            if not np.array_equal(current, truth[0]) or not np.array_equal(arrays["repeat_current"], np.repeat(current[None], 9, axis=0)):
                raise ValueError("Observed current identity differs")
            for mode in ORIGINAL_BASELINES:
                row = lookup[sid, mode]
                rows.append({**row, "measurement_origin": "audited_reference", "raw_directory": str(args.source.resolve()),
                    "timing_is_historical": True})
                log.write(json.dumps(rows[-1]) + "\n")
            ar = alpha_rows[sid]; ap = args.single_alpha / ar["raw_file"]
            if sha256(ap) != ar["raw_sha256"]: raise ValueError("Alpha.25 raw changed")
            alpha_hashes[ar["raw_file"]] = sha256(ap)
            with np.load(ap, allow_pickle=False) as values: alpha = values["prediction"].copy()
            expected, _ = postprocess(arrays[SOURCE_MODE], current, alpha=.25, speed_mps=0., stationary_gate=False)
            if not np.array_equal(alpha, expected): raise ValueError("Alpha.25 pixels differ from fixed earlier formula")
            scores = score_prediction(metric, alpha, truth)
            error = max(abs(scores[key] - ar[key]) for key in METRICS)
            max_alpha_metric_error = max(max_alpha_metric_error, error)
            if error > 1e-7: raise ValueError("Recomputed alpha.25 metric differs")
            arrays[ALPHA_REFERENCE] = alpha
            rows.append({**ar, **scores, "measurement_origin": "prior_alpha_pixels_formula_checked_metrics_recomputed",
                "raw_directory": str(args.single_alpha.resolve()), "timing_is_historical": True})
            log.write(json.dumps(rows[-1]) + "\n")
            began = time.perf_counter(); components = decompose(arrays[SOURCE_MODE], current)
            decomposition_seconds = time.perf_counter() - began
            for low in LOW_ALPHAS:
                began = time.perf_counter(); prediction, diagnostics = blend_components(components, low)
                blend_seconds = time.perf_counter() - began; mode = mode_name(low); arrays[mode] = prediction
                output = args.out / "raw" / f"{sid}__{mode}.npz"
                atomic_npz(output, prediction=prediction); relative = str(output.relative_to(args.out))
                raw_hashes[relative] = sha256(output)
                row = {**{k: sample[k] for k in ("sample_id", "route", "recording_day", "partition")},
                    "mode": mode, "alpha_low": low, "alpha_high": HIGH_ALPHA, **diagnostics,
                    "decomposition_seconds": decomposition_seconds, "blend_seconds": blend_seconds,
                    "postprocess_seconds": decomposition_seconds + blend_seconds,
                    **score_prediction(metric, prediction, truth), "raw_file": relative, "raw_sha256": raw_hashes[relative],
                    "measurement_origin": "current_cpu_frequency_blend"}
                rows.append(row); log.write(json.dumps(row) + "\n"); log.flush()
            if sid in preview_ids:
                path = args.out / "contacts" / f"{sid}.png"; contact(path, arrays, sid)
                contact_hashes[str(path.relative_to(args.out))] = sha256(path)
            atomic_json(args.out / "progress.json", {"stage": "evaluating", "windows": i + 1, "total": 32,
                "rows": len(rows), "elapsed_seconds": time.perf_counter() - started})
            if (i + 1) % 8 == 0: print(json.dumps({"windows": i + 1, "rows": len(rows)}), flush=True)
    modes = (*BASELINES, *(mode_name(a) for a in LOW_ALPHAS))
    per_route = {mode: {route: {metric: float(np.mean([r[metric] for r in rows if r["mode"] == mode and r["route"] == route]))
        for metric in METRICS} for route in routes} for mode in modes}
    means = {mode: {metric: float(np.mean([per_route[mode][route][metric] for route in routes])) for metric in METRICS} for mode in modes}
    comparisons = {mode: {baseline: {metric: route_bootstrap([per_route[mode][route][metric] - per_route[baseline][route][metric] for route in routes], samples=10000, seed=17)
        for metric in METRICS} for baseline in BASELINES} for mode in modes if mode not in BASELINES}
    gates = {mode: all(values[b]["lpips"]["route_bootstrap_95pct"][1] < 0 and values[b]["ssim"]["route_bootstrap_95pct"][0] > 0
        for b in ORIGINAL_BASELINES[:3]) for mode, values in comparisons.items()}
    if len(raw_hashes) != 96 or len(contact_hashes) != 4 or len(rows) != 256: raise ValueError("Incomplete fixed matrix")
    for name, digest in plan["source_sha256"].items():
        if sha256(ROOT / name) != digest: raise ValueError("Source changed during evaluation")
    if sha256(result_path) != plan["results_sha256"] or sha256(audit_path) != plan["audit_sha256"] or sha256(single_path) != plan["single_alpha_results_sha256"]:
        raise ValueError("Reference changed during evaluation")
    atomic_json(args.out / "results.json", {"status": "complete", "plan": plan, "plan_sha256": sha256(args.out / "plan.json"),
        "rows": rows, "summary": means, "per_route": per_route, "paired_differences": comparisons,
        "development_gate": gates, "any_development_gate_pass": any(gates.values()), "metric": identity,
        "source_raw_sha256": source_hashes, "single_alpha_raw_sha256": alpha_hashes,
        "alpha_reference_recomputed_metric_max_error": max_alpha_metric_error,
        "raw_artifact_sha256": raw_hashes, "contact_sha256": contact_hashes,
        "device": "cpu", "cuda_initialized": torch.cuda.is_initialized(), "elapsed_seconds": time.perf_counter() - started,
        "test_evaluated": False, "overall_passed": False,
        "limitation": "Adaptive development tuning and unadjusted multiple comparisons; output postprocessing, not trained-weight improvement. No motion compensation: old observed high-frequency edges may ghost or lag, and band recombination may clip. Actual end-to-end model time remains payable."})
    atomic_json(args.out / "progress.json", {"stage": "complete", "windows": 32, "rows": len(rows)})
    print(json.dumps({"summary": means, "development_gate": gates}), flush=True)


if __name__ == "__main__": main()
