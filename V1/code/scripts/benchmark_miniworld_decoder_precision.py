"""Fresh-weight VAE precision diagnostic on four fixed, previously read old-dev latents.

Model parameter precision is varied independently of the original FP32 latent
normalization scale. No denoiser, fresh development set or test input is used.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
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
from evaluate_miniworld_lora import atomic_npz
from measure_miniworld_perceptual import load_metric

CASES = (
    {"name": "fp32_weights_bf16_autocast", "weights": "fp32", "channels_last_3d": False},
    {"name": "bf16_weights_bf16_autocast", "weights": "all_bf16", "channels_last_3d": False},
    {"name": "bf16_weights_bf16_autocast_channels_last", "weights": "all_bf16", "channels_last_3d": True},
    {"name": "bf16_conv_weights_fp32_other", "weights": "conv_bf16", "channels_last_3d": False},
)
SOURCES = ("scripts/benchmark_miniworld_decoder_precision.py", "scripts/benchmark_miniworld_decoder.py",
    "scripts/miniworld_runtime.py", "scripts/train_miniworld_matched.py", "scripts/diagnose_miniworld_quality.py",
    "scripts/evaluate_miniworld_expanded.py", "scripts/evaluate_miniworld_lora.py", "scripts/measure_miniworld_perceptual.py",
    "source/MiniWorld/miniworld/vae/codec.py", "source/MiniWorld/miniworld/vae/wan22_vae.py")


def tensor_sha256(value):
    data = value.detach().cpu().contiguous().reshape(-1)
    return hashlib.sha256(data.view(torch.uint8).numpy().tobytes()).hexdigest()


def scale_signature(vae):
    if len(vae.scale) != 2 or any(not isinstance(v, torch.Tensor) or v.dtype != torch.float32 or not torch.isfinite(v).all() for v in vae.scale):
        raise ValueError("Original latent scale must remain two finite FP32 tensors")
    return [{"dtype": str(value.dtype), "shape": list(value.shape), "sha256": tensor_sha256(value)} for value in vae.scale]


def parameter_signature(model):
    dtypes, conv_dtypes, norm_dtypes, buffers = Counter(), Counter(), Counter(), Counter()
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)], separators=(",", ":")).encode())
        digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    for value in model.parameters():
        dtypes[str(value.dtype)] += value.numel()
    for value in model.buffers():
        buffers[str(value.dtype)] += value.numel()
    for module in model.modules():
        if isinstance(module, (torch.nn.Conv2d, torch.nn.Conv3d)):
            for value in module.parameters(recurse=False):
                conv_dtypes[str(value.dtype)] += value.numel()
        if module.__class__.__name__ == "RMS_norm":
            for value in module.parameters(recurse=False):
                norm_dtypes[str(value.dtype)] += value.numel()
    return {"parameter_elements_by_dtype": dict(dtypes), "conv_parameter_elements_by_dtype": dict(conv_dtypes),
        "rms_norm_parameter_elements_by_dtype": dict(norm_dtypes), "buffer_elements_by_dtype": dict(buffers),
        "effective_state_sha256": digest.hexdigest()}


def fresh_vae(factory, case, device):
    """Always construct from the original checkpoint before any BF16 casting."""
    if case not in CASES:
        raise ValueError("Unknown predeclared precision case")
    vae = factory(vae_pth=str(VAE), dtype=torch.float32, device=device)
    if any(v.is_floating_point() and v.dtype != torch.float32 for v in (*vae.model.parameters(), *vae.model.buffers())):
        raise ValueError("Fresh original model must load as FP32, never round-trip through BF16")
    original_scale = scale_signature(vae)
    vae.model.eval().requires_grad_(False)
    if case["weights"] == "all_bf16":
        vae.model.to(dtype=torch.bfloat16)
    elif case["weights"] == "conv_bf16":
        for module in vae.model.modules():
            if isinstance(module, (torch.nn.Conv2d, torch.nn.Conv3d)):
                module.to(dtype=torch.bfloat16)
    if case["channels_last_3d"]:
        torch.nn.utils.convert_conv3d_weight_memory_format(vae.model, torch.channels_last_3d)
    vae.dtype = torch.bfloat16
    if scale_signature(vae) != original_scale:
        raise ValueError("Model precision conversion altered the FP32 latent normalization")
    return vae, {**case, "autocast_dtype": str(vae.dtype), "constructor_dtype": "torch.float32",
        "fresh_reload": True, "scale": original_scale, **parameter_signature(vae.model)}


class NonfiniteDecodeError(RuntimeError):
    def __init__(self, counts, timing):
        super().__init__("Nonfinite raw decoder output before clamp: " + str(counts))
        self.counts = counts
        self.timing = timing


class CheckedVAE:
    """Same upstream autocast/float/clamp path, checking before clamp hides Inf.

    The GPU reductions are queued before clamp on the same stream. Reading
    their scalar results is deferred until the synchronized timer has stopped.
    """
    def __init__(self, vae, device_type):
        self.vae, self.device_type, self.counts = vae, device_type, []

    def decode_stream_begin(self):
        self.vae.decode_stream_begin()

    def decode_stream_step(self, latent):
        with torch.autocast(device_type=self.device_type, dtype=self.vae.dtype):
            raw = self.vae.model.decode_stream_step(latent)
            self.counts.append(torch.count_nonzero(~torch.isfinite(raw)))
            return raw.float().clamp_(-1, 1)

    def decode_stream_end(self):
        self.vae.decode_stream_end()


@torch.inference_mode()
def timed_decode_checked(vae, latent, *, synchronize=None, decoder_factory=None):
    """Mirror the original benchmark's 2+1/reset/timing, with finite checks."""
    if latent.dtype != torch.float32 or latent.ndim != 5 or latent.shape[2] != 3:
        raise ValueError("Use original FP32 three-frame codec latents")
    if synchronize is None:
        synchronize = torch.cuda.synchronize
    if decoder_factory is None:
        from miniworld.vae.codec import StreamingVAEDecoder
        decoder_factory = StreamingVAEDecoder
    checked = CheckedVAE(vae, latent.device.type)
    decoder = decoder_factory(checked)
    decoder.begin(); pieces, chunks = [], []
    synchronize(); started = time.perf_counter()
    try:
        for a, b in ((0, 2), (2, 3)):
            synchronize(); began = time.perf_counter()
            pieces.append(decoder.step(latent[:, :, a:b]))
            synchronize(); chunks.append(time.perf_counter() - began)
    finally:
        decoder.end()
    synchronize(); elapsed = time.perf_counter() - started
    timing = {"decode_seconds": elapsed, "chunk_seconds": chunks,
        "finite_check_gpu_reduction_included": True, "finite_check_cpu_read_included": False}
    counts = [int(value.item()) for value in checked.counts]
    if any(counts):
        raise NonfiniteDecodeError(counts, timing)
    prediction = rgb8(torch.cat(pieces, 2))
    return prediction, {**timing, "nonfinite_raw_elements_per_chunk": counts}


def fixed_olddev_samples(manifest, diagnostic):
    old = {row["sample_id"]: row for row in manifest["samples"] if row["eval_partition"] == "dev"}
    first = {}
    for sid, row in sorted(old.items()):
        first.setdefault(row["route"], sid)
    samples = diagnostic["plan"]["samples"]
    if len(old) != 16 or len(first) != 4 or len(samples) != 4 or {s["sample_id"] for s in samples} != set(first.values()):
        raise ValueError("Require the four fixed first-per-route windows from olddev16")
    if any(s["partition"] != "dev" or s["route"] != old[s["sample_id"]]["route"] for s in samples):
        raise ValueError("Old-development sample identity differs")
    return samples


def load_inputs(source, manifest_path, vae_hash):
    diagnostic = json.loads((source / "results.json").read_text())
    manifest = json.loads(manifest_path.read_text())
    samples = fixed_olddev_samples(manifest, diagnostic)
    if diagnostic["vae_sha256"] != vae_hash or diagnostic["plan"]["source_sha256"] != sha256(ROOT / "scripts/diagnose_miniworld_quality.py"):
        raise ValueError("Stored latent diagnostic VAE/source identity differs")
    records, inputs = [], {}
    for sample in samples:
        sid = sample["sample_id"]
        latent_path, rgb_path = source / f"{sid}-latents.pt", source / f"{sid}-frames.npz"
        latent = torch.load(latent_path, map_location="cpu", weights_only=True)
        if tuple(latent.shape) != (1, 48, 3, 16, 28) or latent.dtype != torch.float32 or not torch.isfinite(latent).all():
            raise ValueError("Expected original finite FP32 diagnostic latent")
        with np.load(rgb_path, allow_pickle=False) as data:
            truth, reference = data["truth"].copy(), data["generated_s8_cfg1_scale0.01"].copy()
        if any(value.dtype != np.uint8 or value.shape != (9, 256, 448, 3) for value in (truth, reference)):
            raise ValueError("Expected unmodified uint8 reference/target RGB")
        inputs[sid] = (latent, truth, reference)
        records.append({**sample, "latent_dtype": str(latent.dtype), "latent_sha256": sha256(latent_path), "frames_sha256": sha256(rgb_path)})
    return samples, inputs, records


def case_summary(rows, failure=None):
    completed = [row for row in rows if row["status"] == "complete"]
    if failure is not None or len(completed) != 4:
        return {"status": "failed", "completed_windows": len(completed), "failure": failure,
            "quality_aggregate": None, "timing_aggregate": None}
    times = [timing["decode_seconds"] for row in completed for timing in row["timings"]]
    return {"status": "complete", "completed_windows": 4, "decode_p50_s": float(np.median(times)),
        "decode_p95_s": float(np.percentile(times, 95)), "max_repeat_rgb_delta": max(row["max_repeat_rgb_delta"] for row in completed),
        "vs_truth": {key: float(np.mean([row["vs_truth"][key] for row in completed])) for key in ("lpips", "ssim", "psnr_db")},
        "vs_fp32_reference": {key: float(np.mean([row["vs_fp32_reference"][key] for row in completed])) for key in ("lpips", "ssim", "psnr_db")}}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, choices=(3,), default=3)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("Preserve existing outputs; choose an empty directory")
    setup()
    from miniworld.vae.wan22_vae import Wan2_2_VAE
    source = ROOT / "runs/miniworld-optimize-20261207/diagnostics-v2"
    manifest_path = ROOT / "runs/miniworld-motion-20261207/data/manifest.json"
    vae_hash = sha256(VAE)
    samples, inputs, records = load_inputs(source, manifest_path, vae_hash)
    args.out.mkdir(parents=True, exist_ok=True)
    plan = {"schema": "miniworld-decoder-weight-precision-v1", "command": shlex.join([sys.executable, *sys.argv]),
        "scope": "Four fixed previously inspected old-dev generated latents; no newdev/test access; no end-to-end success claim",
        "samples": records, "vae_sha256": vae_hash, "diagnostic_results_sha256": sha256(source / "results.json"),
        "manifest_sha256": sha256(manifest_path), "code_sha256": {name: sha256(ROOT / name) for name in SOURCES},
        "cases": CASES, "autocast_dtype": "torch.bfloat16", "constructor_and_scale_dtype": "torch.float32",
        "weights_policy": "Every arm independently reloads original FP32 checkpoint; never BF16-to-FP32 round-trip; only model is cast, scale stays bitwise FP32",
        "chunks": [[0, 2], [2, 3]], "repetitions": 3, "cudnn_benchmark": False,
        "warmup": "Two complete decodes after each fresh load/settings; first-pass timing labelled with its fixed first sample ID",
        "timing_scope": "Same synchronized streaming step/end scope as original benchmark; includes pre-clamp finite-check GPU reductions, excludes begin/reset, finite-check scalar CPU reads, model load/conversion/hash, RGB conversion and CPU metrics",
        "failure_policy": "Nonfinite raw output is checked before clamp; retain failed arm/rows and null aggregates, never quantize invalid output into quality metrics",
        "quality_scope": "Future frames1..8; report FP32 generated-reference distortion separately from real-target error; reference is not pseudo ground truth"}
    atomic_json(args.out / "plan.json", plan)
    metric, metric_identity = load_metric(ROOT / ".deps/miniworld")
    latents = {sid: value[0].cuda() for sid, value in inputs.items()}
    flags = {"benchmark": torch.backends.cudnn.benchmark, "deterministic": torch.backends.cudnn.deterministic,
        "allow_tf32": torch.backends.cudnn.allow_tf32}
    rows, summary, runtime = [], {}, {}
    reference_scale = None
    try:
        with (args.out / "rows.jsonl").open("x") as log:
            for case in CASES:
                name = case["name"]; vae = None; failure = None; case_rows = []; stage = "fresh_reload"; sid = samples[0]["sample_id"]
                try:
                    torch.backends.cudnn.benchmark = False
                    vae, state = fresh_vae(Wan2_2_VAE, case, torch.device("cuda"))
                    if reference_scale is None:
                        reference_scale = state["scale"]
                    if state["scale"] != reference_scale:
                        raise ValueError("Fresh model normalization differs across arms")
                    runtime[name] = state
                    atomic_json(args.out / "runtime-precision.json", runtime)
                    stage = "warmup_first"
                    _, cold_timing = timed_decode_checked(vae, latents[sid])
                    stage = "warmup_second"; timed_decode_checked(vae, latents[sid])
                    for sample in samples:
                        sid = sample["sample_id"]; timings = []; first_prediction = None; max_delta = 0
                        for repeat in range(3):
                            stage = f"steady_repeat_{repeat + 1}"
                            prediction, timing = timed_decode_checked(vae, latents[sid]); timings.append(timing)
                            if first_prediction is None:
                                first_prediction = prediction
                            else:
                                max_delta = max(max_delta, int(np.abs(prediction.astype(np.int16) - first_prediction.astype(np.int16)).max()))
                        if first_prediction.shape != (9, 256, 448, 3):
                            raise ValueError("Unexpected decoded video dimensions")
                        stage = "score_and_save"
                        truth, reference = inputs[sid][1:]
                        output = args.out / f"{sid}__{name}.npz"
                        atomic_npz(output, prediction=first_prediction)
                        row = {**sample, "case": name, "status": "complete", "precision": state, "timings": timings,
                            "median_decode_seconds": float(np.median([t["decode_seconds"] for t in timings])),
                            "first_pass_after_settings": {"sample_id": samples[0]["sample_id"], **cold_timing},
                            "max_repeat_rgb_delta": max_delta,
                            "fp32_reference_rgb_max_abs_delta": int(np.abs(first_prediction.astype(np.int16) - reference.astype(np.int16)).max()),
                            "vs_fp32_reference": score_prediction(metric, first_prediction, reference),
                            "vs_truth": score_prediction(metric, first_prediction, truth),
                            "raw_file": output.name, "raw_sha256": sha256(output)}
                        case_rows.append(row); rows.append(row); log.write(json.dumps(row) + "\n"); log.flush()
                        status = {"case": name, "sample_id": sid, "status": "complete", "completed_rows": len(rows),
                            "total_rows": 16, "median_decode_seconds": row["median_decode_seconds"]}
                        atomic_json(args.out / "progress.json", status); print(json.dumps(status), flush=True)
                except Exception as exc:
                    failure = {"type": type(exc).__name__, "message": str(exc), "stage": stage, "sample_id": sid}
                    if isinstance(exc, NonfiniteDecodeError):
                        failure.update(nonfinite_raw_elements_per_chunk=exc.counts, timing=exc.timing)
                    completed_ids = {row["sample_id"] for row in case_rows}
                    for sample in samples:
                        if sample["sample_id"] in completed_ids:
                            continue
                        row = {**sample, "case": name, "status": "failed" if sample["sample_id"] == sid else "not_run_after_case_failure",
                            "failure": failure, "vs_truth": None, "vs_fp32_reference": None}
                        rows.append(row); case_rows.append(row); log.write(json.dumps(row) + "\n"); log.flush()
                    atomic_json(args.out / f"{name}-failure.json", failure)
                    print(json.dumps({"case": name, "status": "failed", "failure": failure}), flush=True)
                finally:
                    if vae is not None:
                        del vae
                    gc.collect(); torch.cuda.empty_cache()
                summary[name] = case_summary(case_rows, failure)
                atomic_json(args.out / "case-summary.json", summary)
    finally:
        torch.backends.cudnn.benchmark = flags["benchmark"]
        torch.backends.cudnn.deterministic = flags["deterministic"]
        torch.backends.cudnn.allow_tf32 = flags["allow_tf32"]
    for name, digest in plan["code_sha256"].items():
        if sha256(ROOT / name) != digest:
            raise ValueError("Source changed during diagnostic: " + name)
    if sha256(VAE) != vae_hash:
        raise ValueError("Original VAE checkpoint changed during diagnostic")
    atomic_json(args.out / "results.json", {"status": "complete" if all(v["status"] == "complete" for v in summary.values()) else "complete_with_failed_arms",
        "plan": plan, "summary": summary, "rows": rows, "runtime_precision": runtime, "environment": environment(),
        "metric": metric_identity, "original_cudnn_flags": flags, "overall_passed": False, "test_evaluated": False})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
