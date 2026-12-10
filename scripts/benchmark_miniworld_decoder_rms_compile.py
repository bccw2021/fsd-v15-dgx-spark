"""Fixed old-dev decoder benchmark: compile only adjacent RMS_norm -> SiLU.

Both arms freshly load the same BF16-weight/channels-last VAE, retaining its
original FP32 latent scale. Convolutions, temporal cache code and stream order
remain upstream Python. No new-development/test samples or model downloads.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import json
from pathlib import Path
import shlex
import sys
import time
from types import MethodType

import numpy as np
import torch
from torch.nn import functional as F

from miniworld_runtime import ROOT, VAE, setup, sha256, environment
from train_miniworld_matched import atomic_json
from evaluate_miniworld_lora import atomic_npz
from evaluate_miniworld_expanded import score_prediction
from measure_miniworld_perceptual import load_metric
from diagnose_miniworld_quality import rgb8
from benchmark_miniworld_decoder_precision import (
    CASES, SOURCES as PRECISION_SOURCES, CheckedVAE, NonfiniteDecodeError,
    fresh_vae, load_inputs, parameter_signature, scale_signature, timed_decode_checked)

ARMS = ("eager", "rms_silu_compile")
PRECISION_CASE = CASES[2]
COMPILE_OPTIONS = {"triton.cudagraphs": False}
SOURCES = tuple(dict.fromkeys((*PRECISION_SOURCES,
    "scripts/benchmark_miniworld_decoder_rms_compile.py")))


def rms_silu(x, gamma, bias, scale, dim):
    # Keep upstream F.normalize defaults (p=2, eps=1e-12) and operation order.
    return F.silu(F.normalize(x, dim=dim) * scale * gamma + bias)


def identity_forward(self, x):
    return x


@contextmanager
def fused_rms_silu(model, *, compiler=torch.compile, expected_pairs=29):
    """Temporarily fuse pair forwards without replacing modules/parameters.

    The subsequent SiLU becomes an identity because the compiled norm already
    includes it. State-dict names, tensor identities, conv hooks and isinstance
    checks in the official cache loops are preserved. The attention-only norm
    has no following SiLU and is deliberately untouched.
    """
    from miniworld.vae.wan22_vae import RMS_norm
    pairs = []
    for name, sequence in model.decoder.named_modules():
        if not isinstance(sequence, torch.nn.Sequential):
            continue
        children = list(sequence.named_children())
        for (norm_name, norm), (act_name, act) in zip(children, children[1:]):
            if isinstance(norm, RMS_norm) and isinstance(act, torch.nn.SiLU):
                if act.inplace:
                    raise ValueError("Only the official non-inplace SiLU is supported")
                pairs.append((f"decoder.{name}.{norm_name}", f"decoder.{name}.{act_name}", norm, act))
    if len(pairs) != expected_pairs or len({id(m) for p in pairs for m in p[2:]}) != 2 * len(pairs):
        raise ValueError(f"Expected {expected_pairs} disjoint RMS/SiLU pairs, got {len(pairs)}")
    compiled = compiler(rms_silu, fullgraph=True, dynamic=False, options=COMPILE_OPTIONS.copy())
    def norm_forward(self, x):
        return compiled(x, self.gamma, self.bias, self.scale, 1 if self.channel_first else -1)
    previous = []
    try:
        for _, _, norm, act in pairs:
            for module, function in ((norm, norm_forward), (act, identity_forward)):
                previous.append((module, "forward" in module.__dict__, module.__dict__.get("forward")))
                module.forward = MethodType(function, module)
        yield {"pairs": [{"norm": a, "silu": b} for a, b, _, _ in pairs],
            "count": len(pairs), "fullgraph": True, "dynamic": False, "options": COMPILE_OPTIONS,
            "scope": "Only F.normalize, multiply/add and SiLU; no Conv, stream loop or persistent cache compiled"}
    finally:
        for module, had_override, previous_value in reversed(previous):
            if had_override:
                module.forward = previous_value
            else:
                del module.forward


def cache_metadata(value):
    if isinstance(value, torch.Tensor):
        return {"kind": "tensor", "shape": list(value.shape), "dtype": str(value.dtype)}
    if value is None or value == "Rep":
        return {"kind": value}
    raise ValueError("Unexpected upstream cache entry")


@torch.inference_mode()
def trace_decode(vae, latent):
    """Separate untimed structural check; no hooks enter measured repetitions."""
    from miniworld.vae.codec import StreamingVAEDecoder
    from miniworld.vae.wan22_vae import CausalConv3d
    calls, handles, chunks, outputs = [], [], [], []
    def hook(name):
        def record(module, args):
            calls.append({"name": name, "input_shape": list(args[0].shape),
                "cache": cache_metadata(args[1] if len(args) > 1 else None)})
        return record
    checked = CheckedVAE(vae, latent.device.type)
    decoder = StreamingVAEDecoder(checked)
    try:
        for name, module in vae.model.named_modules():
            if isinstance(module, CausalConv3d) and (name == "conv2" or name.startswith("decoder.")):
                handles.append(module.register_forward_pre_hook(hook(name)))
        decoder.begin()
        try:
            for a, b in ((0, 2), (2, 3)):
                start = len(calls)
                outputs.append(decoder.step(latent[:, :, a:b]))
                chunks.append({"latent_range": [a, b], "rgb_frames": outputs[-1].shape[2],
                    "stream_frame_idx": vae.model._stream_frame_idx,
                    "conv_calls": calls[start:],
                    "cache_after": [cache_metadata(value) for value in vae.model._feat_map]})
        finally:
            decoder.end()
        counts = [int(value.item()) for value in checked.counts]
        if any(counts):
            raise NonfiniteDecodeError(counts, {"scope": "untimed cache trace"})
        if hasattr(vae.model, "_stream_scale") or any(value is not None for value in vae.model._feat_map):
            raise ValueError("Decoder end did not reset its stream/cache")
        return rgb8(torch.cat(outputs, 2)), {"chunks": chunks, "end_reset": True,
            "nonfinite_raw_elements_per_chunk": counts, "scope": "Untimed structural trace; not cache-value equality"}
    finally:
        for handle in handles:
            handle.remove()


def compiler_counters():
    from torch._dynamo.utils import counters
    return {group: dict(values) for group, values in counters.items() if values}


def unique_graphs():
    from torch._dynamo.utils import counters
    return int(counters["stats"]["unique_graphs"])


def require_cold_compilation(arm, before, after):
    """A disabled compiler must not masquerade as a successful compiled arm."""
    if arm == "rms_silu_compile" and after <= before:
        raise RuntimeError(f"Compiled arm captured no new graphs during its cold call ({before} -> {after}); compilation may be disabled")


def summary_for(rows):
    times = [t["decode_seconds"] for row in rows for t in row["timings"]]
    chunks = [[t["chunk_seconds"][i] for row in rows for t in row["timings"]] for i in range(2)]
    return {"windows": len(rows), "repetitions_per_window": 3,
        "decode_p50_s": float(np.median(times)), "decode_p95_s": float(np.percentile(times, 95)),
        "decode_max_s": max(times), "chunk_p50_s": [float(np.median(x)) for x in chunks],
        "chunk_p95_s": [float(np.percentile(x, 95)) for x in chunks],
        "max_repeat_rgb_delta": max(row["max_repeat_rgb_delta"] for row in rows),
        "vs_truth": {k: float(np.mean([r["vs_truth"][k] for r in rows])) for k in ("lpips", "ssim", "psnr_db")},
        "vs_fp32_reference": {k: float(np.mean([r["vs_fp32_reference"][k] for r in rows])) for k in ("lpips", "ssim", "psnr_db")}}


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("Choose an empty output directory; existing evidence is immutable")
    setup()
    from miniworld.vae.wan22_vae import Wan2_2_VAE
    from torch._dynamo.utils import compile_times
    source = ROOT / "runs/miniworld-optimize-20261207/diagnostics-v2"
    manifest = ROOT / "runs/miniworld-motion-20261207/data/manifest.json"
    vae_hash = sha256(VAE)
    samples, inputs, records = load_inputs(source, manifest, vae_hash)
    args.out.mkdir(parents=True, exist_ok=True)
    flags = {"benchmark": torch.backends.cudnn.benchmark, "deterministic": torch.backends.cudnn.deterministic,
        "global_fp32_precision": torch.backends.fp32_precision,
        "matmul_fp32_precision": torch.backends.cuda.matmul.fp32_precision,
        "conv_fp32_precision": torch.backends.cudnn.conv.fp32_precision}
    plan = {"schema": "miniworld-decoder-rms-compile-v1", "command": shlex.join([sys.executable, *sys.argv]),
        "samples": records, "vae_sha256": vae_hash, "manifest_sha256": sha256(manifest),
        "diagnostic_results_sha256": sha256(source / "results.json"),
        "code_sha256": {name: sha256(ROOT / name) for name in SOURCES},
        "arms": ARMS, "precision_case": PRECISION_CASE, "compile_options": COMPILE_OPTIONS,
        "fullgraph": True, "dynamic": False, "recompile_limit": 64, "accumulated_recompile_limit": 256,
        "compile_limit_reason": "One pure tensor function is shared across 29 norm pairs and fixed spatial/temporal shapes; fail rather than silently fall back",
        "original_flags": flags, "cudnn_benchmark": False, "chunks": [[0, 2], [2, 3]], "repetitions": 3,
        "scope": "Four fixed old-dev windows only; no newdev/test and no end-to-end pass claim",
        "timing_scope": "Exact imported timed_decode_checked: synchronized 2+1 streaming steps and end/reset; pre-clamp finite GPU reductions included; begin, scalar CPU reads, RGB conversion/transfer, hashes, metrics and I/O excluded identically for both arms",
        "cold_scope": "First full decode includes lazy compilation; it is not a pure compiler duration. Save compiler phase statistics separately. Second full decode warms the same shapes; structural trace is an additional untimed call per sample",
        "quality_scope": "All future RGB frames1..8; original FP32 generated reference distortion and real-target metrics reported separately",
        "cache_scope": "Exact convolution call order/input/cache shapes and per-chunk cache slots checked against eager; no tensor cache values asserted identical after compiled arithmetic"}
    atomic_json(args.out / "plan.json", plan)
    metric, metric_identity = load_metric(ROOT / ".deps/miniworld")
    latents = {sid: value[0].cuda() for sid, value in inputs.items()}
    rows, summaries, runtime, eager_outputs, eager_traces = [], {}, {}, {}, {}
    failure = None
    try:
        torch.backends.cudnn.benchmark = False
        with torch._dynamo.config.patch(recompile_limit=64, accumulated_recompile_limit=256, suppress_errors=False):
            with (args.out / "rows.jsonl").open("x") as log:
                for arm in ARMS:
                    vae = None; arm_rows = []; stage = "fresh_load"; sid = samples[0]["sample_id"]
                    try:
                        vae, precision = fresh_vae(Wan2_2_VAE, PRECISION_CASE, torch.device("cuda"))
                        before = parameter_signature(vae.model)
                        @contextmanager
                        def eager_context():
                            yield {"count": 0, "scope": "Unmodified official forwards"}
                        manager = fused_rms_silu(vae.model) if arm != "eager" else eager_context()
                        with manager as fusion:
                            if parameter_signature(vae.model) != before or scale_signature(vae) != precision["scale"]:
                                raise ValueError("Fusion changed weights/state keys or FP32 scale")
                            if runtime and precision != runtime["eager"]["precision"]:
                                raise ValueError("Fresh eager/compiled precision, weights or scale differ")
                            start_graphs = unique_graphs(); stage = "first_call_compile"
                            cold_rgb, cold = timed_decode_checked(vae, latents[sid])
                            cold_graphs = unique_graphs()
                            require_cold_compilation(arm, start_graphs, cold_graphs)
                            stage = "second_warmup"
                            _, warm = timed_decode_checked(vae, latents[sid])
                            if unique_graphs() != cold_graphs:
                                raise RuntimeError("Second warmup compiled additional graphs; steady shape coverage incomplete")
                            runtime[arm] = {"precision": precision, "fusion": fusion,
                                "first_call_including_lazy_compile": {"sample_id": sid, **cold},
                                "second_warmup": warm, "compiled_graphs_first_call": cold_graphs - start_graphs,
                                "compiler_counters": compiler_counters(), "compiler_phase_times": compile_times()}
                            atomic_npz(args.out / f"{arm}-first-call.npz", prediction=cold_rgb)
                            atomic_json(args.out / "runtime.json", runtime)
                            for sample in samples:
                                sid = sample["sample_id"]; stage = "cache_trace"
                                trace_rgb, trace = trace_decode(vae, latents[sid])
                                if arm == "eager": eager_traces[sid] = trace
                                elif trace != eager_traces[sid]: raise ValueError("Compiled arm changed per-chunk cache/convolution order or shape")
                                predictions, timings = [], []
                                for repeat in range(3):
                                    stage = f"steady_repeat_{repeat + 1}"
                                    rgb, timing = timed_decode_checked(vae, latents[sid])
                                    predictions.append(rgb); timings.append(timing)
                                    if unique_graphs() != cold_graphs:
                                        raise RuntimeError("A steady repetition triggered new compilation")
                                prediction = predictions[0]
                                if prediction.shape != (9, 256, 448, 3): raise ValueError("Unexpected RGB dimensions")
                                if not np.array_equal(trace_rgb, prediction): raise ValueError("Untimed trace and timed decode pixels differ")
                                if arm == "eager": eager_outputs[sid] = prediction.copy()
                                reference, truth = inputs[sid][2], inputs[sid][1]
                                output = args.out / f"{sid}__{arm}.npz"; stage = "score_and_save"
                                atomic_npz(output, prediction=prediction, repetitions=np.stack(predictions))
                                row = {**sample, "case": arm, "status": "complete", "timings": timings,
                                    "median_decode_seconds": float(np.median([t["decode_seconds"] for t in timings])),
                                    "max_repeat_rgb_delta": max(int(np.abs(x.astype(np.int16) - prediction.astype(np.int16)).max()) for x in predictions),
                                    "fp32_reference_rgb_max_abs_delta": int(np.abs(prediction.astype(np.int16) - reference.astype(np.int16)).max()),
                                    "eager_rgb_max_abs_delta": int(np.abs(prediction.astype(np.int16) - eager_outputs[sid].astype(np.int16)).max()),
                                    "vs_eager": score_prediction(metric, prediction, eager_outputs[sid]),
                                    "vs_fp32_reference": score_prediction(metric, prediction, reference),
                                    "vs_truth": score_prediction(metric, prediction, truth), "cache_trace": trace,
                                    "cache_structure_matches_eager": True, "raw_file": output.name, "raw_sha256": sha256(output)}
                                rows.append(row); arm_rows.append(row); log.write(json.dumps(row) + "\n"); log.flush()
                                status = {"case": arm, "sample_id": sid, "completed_rows": len(rows), "total_rows": 8,
                                    "median_decode_seconds": row["median_decode_seconds"]}
                                atomic_json(args.out / "progress.json", status); print(json.dumps(status), flush=True)
                        if parameter_signature(vae.model) != before: raise ValueError("Restoring forwards changed parameters")
                        summaries[arm] = summary_for(arm_rows)
                        atomic_json(args.out / "case-summary.json", summaries)
                    except Exception as exc:
                        failure = {"type": type(exc).__name__, "message": str(exc), "arm": arm, "stage": stage, "sample_id": sid}
                        if isinstance(exc, NonfiniteDecodeError): failure.update(nonfinite_raw_elements_per_chunk=exc.counts, timing=exc.timing)
                        atomic_json(args.out / "failure.json", failure)
                        break
                    finally:
                        if vae is not None: del vae
                        gc.collect(); torch.cuda.empty_cache()
    finally:
        torch.backends.cudnn.benchmark = flags["benchmark"]
    for name, digest in plan["code_sha256"].items():
        if sha256(ROOT / name) != digest: raise ValueError("Frozen source changed during benchmark: " + name)
    if sha256(VAE) != vae_hash: raise ValueError("VAE checkpoint changed during benchmark")
    artifact_hashes = {str(path.relative_to(args.out)): sha256(path) for path in sorted(args.out.glob("*.npz"))}
    atomic_json(args.out / "results.json", {"status": "complete" if failure is None and len(rows) == 8 else "failed",
        "plan": plan, "summary": summaries, "rows": rows, "runtime": runtime, "failure": failure,
        "raw_artifact_sha256": artifact_hashes, "environment": environment(), "metric": metric_identity,
        "overall_passed": False, "test_evaluated": False})
    print(json.dumps({"summary": summaries, "failure": failure}, indent=2), flush=True)
    if failure: raise SystemExit(1)


if __name__ == "__main__": main()
