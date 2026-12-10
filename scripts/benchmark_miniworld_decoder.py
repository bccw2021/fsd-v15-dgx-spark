"""Isolate causal VAE decoding cost on four previously inspected dev latents.

This is a runtime diagnostic, not a new model-quality or held-out evaluation.
All settings use the exact same stored latents and the original learned VAE.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import sys
import time

import numpy as np
import torch

from miniworld_runtime import ROOT, VAE, setup, sha256, environment
from train_miniworld_matched import atomic_json
from diagnose_miniworld_quality import rgb8
from evaluate_miniworld_expanded import score_prediction
from measure_miniworld_perceptual import load_metric


CASES = (
    ("fp32_default", torch.float32, False, False),
    ("bf16_default", torch.bfloat16, False, False),
    ("bf16_benchmark", torch.bfloat16, True, False),
    ("bf16_channels_last", torch.bfloat16, False, True),
    ("bf16_channels_last_benchmark", torch.bfloat16, True, True),
)


@torch.inference_mode()
def timed_decode(vae, latent):
    from miniworld.vae.codec import StreamingVAEDecoder
    decoder = StreamingVAEDecoder(vae)
    decoder.begin()
    pieces, chunks = [], []
    torch.cuda.synchronize()
    start = time.perf_counter()
    try:
        for a, b in ((0, 2), (2, 3)):
            torch.cuda.synchronize()
            began = time.perf_counter()
            pieces.append(decoder.step(latent[:, :, a:b]))
            torch.cuda.synchronize()
            chunks.append(time.perf_counter() - began)
    finally:
        decoder.end()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    # Match inference timing: CPU conversion and metric evaluation are excluded.
    prediction = rgb8(torch.cat(pieces, 2))
    return prediction, {"decode_seconds": elapsed, "chunk_seconds": chunks}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    if args.repetitions < 3:
        raise ValueError("At least three steady-state timing repetitions required")
    setup()
    from miniworld.vae.wan22_vae import Wan2_2_VAE
    source = ROOT / "runs/miniworld-optimize-20261207/diagnostics-v2"
    old_data = ROOT / "runs/miniworld-motion-20261207/data/manifest.json"
    manifest = json.loads(old_data.read_text())
    lookup = {r["sample_id"]: r for r in manifest["samples"]}
    diagnostic = json.loads((source / "results.json").read_text())
    samples = diagnostic["plan"]["samples"]
    if len(samples) != 4 or len({s["route"] for s in samples}) != 4:
        raise ValueError("Use the same four fixed old-development windows")
    records, inputs = [], {}
    for sample in samples:
        sid = sample["sample_id"]
        if lookup[sid]["eval_partition"] != "dev" or sample["partition"] != "dev":
            raise ValueError("Decoder benchmark is old-development-only")
        latent_path = source / f"{sid}-latents.pt"
        rgb_path = source / f"{sid}-frames.npz"
        latent = torch.load(latent_path, map_location="cpu", weights_only=True)
        if tuple(latent.shape) != (1, 48, 3, 16, 28) or not torch.isfinite(latent).all():
            raise ValueError("Unexpected stored diagnostic latent")
        with np.load(rgb_path, allow_pickle=False) as saved:
            truth = saved["truth"].copy()
            reference = saved["generated_s8_cfg1_scale0.01"].copy()
        inputs[sid] = (latent, truth, reference)
        records.append({**sample, "latents_sha256": sha256(latent_path), "frames_sha256": sha256(rgb_path)})
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "plan.json").exists():
        raise FileExistsError("Preserve earlier diagnostic outputs")
    plan = {"command": shlex.join([sys.executable, *sys.argv]), "scope": "Four previously inspected old-development windows; no new dev/test access",
            "source_sha256": sha256(__file__), "code_sha256": {name: sha256(ROOT / name) for name in (
                "scripts/benchmark_miniworld_decoder.py", "scripts/miniworld_runtime.py",
                "scripts/train_miniworld_matched.py", "scripts/diagnose_miniworld_quality.py",
                "scripts/evaluate_miniworld_expanded.py", "scripts/measure_miniworld_perceptual.py",
                "source/MiniWorld/miniworld/vae/codec.py", "source/MiniWorld/miniworld/vae/wan22_vae.py")},
            "diagnostic_results_sha256": sha256(source / "results.json"),
            "manifest_sha256": sha256(old_data), "vae_sha256": sha256(VAE), "samples": records,
            "cases": [{"name": n, "autocast_dtype": str(d), "cudnn_benchmark": b, "conv3d_channels_last_weights": c} for n, d, b, c in CASES],
            "repetitions": args.repetitions, "chunks": [[0, 2], [2, 3]],
            "timing_scope": "CUDA-synchronized step/end causal decode after begin/reset; excludes model load, CPU RGB conversion and metrics; no denoising/encoding",
            "quality_scope": "Compare same-latent output to FP32 reference and target; this cannot pass the end-to-end quality/speed gate"}
    atomic_json(args.out / "plan.json", plan)
    metric, metric_identity = load_metric(ROOT / ".deps/miniworld")
    vae = Wan2_2_VAE(vae_pth=str(VAE), device=torch.device("cuda"))
    vae.model.eval().requires_grad_(False)
    latents = {sid: value[0].cuda() for sid, value in inputs.items()}
    flags = {"benchmark": torch.backends.cudnn.benchmark,
             "deterministic": torch.backends.cudnn.deterministic,
             "allow_tf32": torch.backends.cudnn.allow_tf32}
    rows = []
    try:
        with (args.out / "rows.jsonl").open("x") as log:
            for name, dtype, benchmark, channels_last in CASES:
                vae.dtype = dtype
                torch.backends.cudnn.benchmark = benchmark
                memory_format = torch.channels_last_3d if channels_last else torch.contiguous_format
                torch.nn.utils.convert_conv3d_weight_memory_format(vae.model, memory_format)
                first_id = samples[0]["sample_id"]
                _, cold_timing = timed_decode(vae, latents[first_id])
                timed_decode(vae, latents[first_id])
                for sample in samples:
                    sid = sample["sample_id"]
                    repeat_timings, first_prediction, max_repeat_delta = [], None, 0
                    for _ in range(args.repetitions):
                        prediction, timing = timed_decode(vae, latents[sid])
                        repeat_timings.append(timing)
                        if first_prediction is None:
                            first_prediction = prediction
                        else:
                            max_repeat_delta = max(max_repeat_delta, int(np.abs(prediction.astype(np.int16) - first_prediction.astype(np.int16)).max()))
                    reference, truth = inputs[sid][2], inputs[sid][1]
                    delta = int(np.abs(first_prediction.astype(np.int16) - reference.astype(np.int16)).max())
                    if name == "fp32_default" and delta:
                        raise ValueError("Default VAE failed exact reproduction of saved FP32 pixels")
                    output = args.out / f"{sid}__{name}.npz"
                    np.savez_compressed(output, prediction=first_prediction)
                    row = {**sample, "case": name, "timings": repeat_timings,
                           "median_decode_seconds": float(np.median([t["decode_seconds"] for t in repeat_timings])),
                           "first_pass_after_settings": {"sample_id": first_id, **cold_timing},
                           "max_repeat_rgb_delta": max_repeat_delta,
                           "fp32_reference_rgb_max_abs_delta": delta,
                           "vs_fp32_reference": score_prediction(metric, first_prediction, reference),
                           "vs_truth": score_prediction(metric, first_prediction, truth),
                           "raw_file": output.name, "raw_sha256": sha256(output)}
                    rows.append(row); log.write(json.dumps(row) + "\n"); log.flush()
                    progress = {"completed": len(rows), "total": len(samples) * len(CASES),
                                "case": name, "sample_id": sid, "median_decode_seconds": row["median_decode_seconds"],
                                "fp32_reference_rgb_max_abs_delta": delta}
                    atomic_json(args.out / "progress.json", progress)
                    print(json.dumps(progress), flush=True)
    finally:
        torch.backends.cudnn.benchmark = flags["benchmark"]
        torch.backends.cudnn.deterministic = flags["deterministic"]
        torch.backends.cudnn.allow_tf32 = flags["allow_tf32"]
    summary = {}
    for name, *_ in CASES:
        selected = [r for r in rows if r["case"] == name]
        times = [t["decode_seconds"] for r in selected for t in r["timings"]]
        summary[name] = {"decode_p50_s": float(np.median(times)), "decode_p95_s": float(np.percentile(times, 95)),
                         "max_repeat_rgb_delta": max(r["max_repeat_rgb_delta"] for r in selected),
                         "vs_truth": {key: float(np.mean([r["vs_truth"][key] for r in selected])) for key in ("lpips", "ssim", "psnr_db")},
                         "vs_fp32_reference": {key: float(np.mean([r["vs_fp32_reference"][key] for r in selected])) for key in ("lpips", "ssim")}}
    atomic_json(args.out / "results.json", {"status": "complete", "plan": plan, "summary": summary,
                "rows": rows, "environment": environment(), "metric": metric_identity, "original_cudnn_flags": flags})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
