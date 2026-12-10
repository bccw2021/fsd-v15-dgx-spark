"""Bounded CPU audit of saved four-olddev RMS/SiLU decoder benchmark evidence.

No CUDA model is loaded or replayed. Raw finite counts and steady compiler
guards are runtime evidence from the hash-bound benchmark, not CPU remeasures.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import numpy as np
import torch
from audit_miniworld_lora_common import ROOT, Checks, digest, resolve, code_hashes
from audit_miniworld_prior_bridge_evaluation import read_npz
from evaluate_miniworld_expanded import score_prediction
from measure_miniworld_perceptual import load_metric, save_json

ARMS = ("eager", "rms_silu_compile")
METRICS = ("lpips", "ssim", "psnr_db")


def timing_record(value, check):
    check(value["nonfinite_raw_elements_per_chunk"] == [0, 0], "Runtime found nonfinite pre-clamp output")
    check(value["finite_check_gpu_reduction_included"] is True
          and value["finite_check_cpu_read_included"] is False, "Timing finite-check scope differs")
    durations = [value["decode_seconds"], *value["chunk_seconds"]]
    check(len(value["chunk_seconds"]) == 2 and all(np.isfinite(v) and v > 0 for v in durations), "Invalid decode durations")
    check(sum(value["chunk_seconds"]) <= value["decode_seconds"], "Chunk timings exceed full decoder timing")


def audit(out):
    began = time.monotonic(); check = Checks(); out = resolve(out)
    if (out / "audit.json").exists(): raise FileExistsError("Preserve existing audit evidence")
    check(not torch.cuda.is_initialized(), "CPU audit must not initialize CUDA")
    result = json.loads((out / "results.json").read_text()); plan = json.loads((out / "plan.json").read_text())
    rows = [json.loads(v) for v in (out / "rows.jsonl").read_text().splitlines()]
    runtime = json.loads((out / "runtime.json").read_text())
    check(result["plan"] == plan and result["rows"] == rows and result["runtime"] == runtime, "Primary evidence files disagree")
    check(result["status"] == "complete" and result["failure"] is None and len(rows) == 8, "Benchmark incomplete or failed")
    check(result["overall_passed"] is False and result["test_evaluated"] is False, "Benchmark claimed final success")
    check((plan["schema"], plan["arms"], plan["chunks"], plan["repetitions"]) ==
          ("miniworld-decoder-rms-compile-v1", list(ARMS), [[0, 2], [2, 3]], 3), "Unexpected benchmark contract")
    check(plan["fullgraph"] is True and plan["dynamic"] is False and plan["compile_options"] == {"triton.cudagraphs": False}, "Compile contract changed")
    code_hashes(plan["code_sha256"], check)
    check(digest(ROOT / "weights/miniworld/Wan2.2_VAE.pth") == plan["vae_sha256"], "VAE checkpoint changed")
    manifest_path = ROOT / "runs/miniworld-motion-20261207/data/manifest.json"
    diagnostic = out.parent / "diagnostics-v2"
    check(digest(manifest_path) == plan["manifest_sha256"] and digest(diagnostic / "results.json") == plan["diagnostic_results_sha256"], "Input provenance changed")
    dev = {r["sample_id"]: r for r in json.loads(manifest_path.read_text())["samples"] if r["eval_partition"] == "dev"}
    first = {}
    for sid, row in sorted(dev.items()): first.setdefault(row["route"], sid)
    samples = {r["sample_id"]: r for r in plan["samples"]}; ids = sorted(samples)
    check(len(dev) == 16 and len(ids) == len(first) == 4 and set(ids) == set(first.values()), "Not fixed four first-per-route olddev windows")
    lookup = {(r["sample_id"], r["case"]): r for r in rows}
    check(len(lookup) == 8 and set(lookup) == {(sid, arm) for sid in ids for arm in ARMS}, "Duplicate or missing row")
    check(runtime["eager"]["precision"] == runtime["rms_silu_compile"]["precision"], "Arm weights/scale/layout differ")
    precision = runtime["eager"]["precision"]
    check(precision["fresh_reload"] is True and precision["constructor_dtype"] == "torch.float32"
          and precision["weights"] == "all_bf16" and precision["channels_last_3d"] is True
          and precision["parameter_elements_by_dtype"] == {"torch.bfloat16": 704688668}, "Precision contract differs")
    check(len(precision["scale"]) == 2 and all(v["dtype"] == "torch.float32" and v["shape"] == [48] and len(v["sha256"]) == 64 for v in precision["scale"]), "Original FP32 scale evidence invalid")
    compiled = runtime["rms_silu_compile"]; fusion = compiled["fusion"]
    check(fusion["count"] == len(fusion["pairs"]) == 29 and len({v for p in fusion["pairs"] for v in p.values()}) == 58, "Not 29 disjoint norm/SiLU pairs")
    check(fusion["fullgraph"] is True and fusion["dynamic"] is False and fusion["options"] == plan["compile_options"], "Fusion compiler config differs")
    check(runtime["eager"]["compiled_graphs_first_call"] == 0 and compiled["compiled_graphs_first_call"] > 0
          and compiled["compiler_counters"]["stats"]["unique_graphs"] == compiled["compiled_graphs_first_call"], "Compiler produced no real graph")
    for arm in ARMS:
        for stage in ("first_call_including_lazy_compile", "second_warmup"): timing_record(runtime[arm][stage], check)
    raw_hashes = result["raw_artifact_sha256"]
    expected_files = {f"{sid}__{arm}.npz" for sid in ids for arm in ARMS} | {arm + "-first-call.npz" for arm in ARMS}
    check(set(raw_hashes) == expected_files == {p.name for p in out.glob("*.npz")}, "Saved raw inventory differs")
    for name, checksum in raw_hashes.items(): check(digest(out / name) == checksum, "Saved RGB bytes changed")
    torch.set_num_threads(4); metric, identity = load_metric(ROOT / ".deps/miniworld")
    check(identity == result["metric"], "CPU metric identity differs")
    errors = {m: 0. for m in METRICS}; new_scores = {}; maximum_pixel_change = 0
    for sid in ids:
        sample = samples[sid]
        check(sample["partition"] == "dev" and sample["route"] == dev[sid]["route"], "Non-olddev sample")
        check(digest(diagnostic / f"{sid}-latents.pt") == sample["latent_sha256"]
              and digest(diagnostic / f"{sid}-frames.npz") == sample["frames_sha256"], "Fixed source bytes changed")
        latent = torch.load(diagnostic / f"{sid}-latents.pt", map_location="cpu", weights_only=True)
        check(latent.dtype == torch.float32 and tuple(latent.shape) == (1, 48, 3, 16, 28) and torch.isfinite(latent).all().item(), "Latent dtype/shape/finite differs")
        reference = read_npz(diagnostic / f"{sid}-frames.npz")
        eager = read_npz(out / f"{sid}__eager.npz")["prediction"]
        for arm in ARMS:
            row = lookup[sid, arm]; raw = read_npz(out / row["raw_file"]); prediction = raw["prediction"]
            check(row["raw_sha256"] == raw_hashes[row["raw_file"]] and row["status"] == "complete", "Row/raw identity differs")
            check(set(raw) == {"prediction", "repetitions"} and prediction.dtype == raw["repetitions"].dtype == np.uint8
                  and prediction.shape == (9, 256, 448, 3) and raw["repetitions"].shape == (3, 9, 256, 448, 3), "RGB artifact shape/type differs")
            repeat_delta = int(np.abs(raw["repetitions"].astype(np.int16) - prediction.astype(np.int16)).max())
            check(repeat_delta == row["max_repeat_rgb_delta"] == 0, "Repeated decode differs")
            check(len(row["timings"]) == 3, "Missing steady repetition")
            for timing in row["timings"]: timing_record(timing, check)
            check(float(np.median([t["decode_seconds"] for t in row["timings"]])) == row["median_decode_seconds"], "Row median differs")
            trace = row["cache_trace"]
            check(trace == lookup[sid, "eager"]["cache_trace"] and row["cache_structure_matches_eager"] is True, "Cache/convolution structure differs")
            check(trace["end_reset"] is True and trace["nonfinite_raw_elements_per_chunk"] == [0, 0], "Trace finite/reset evidence differs")
            check([(c["latent_range"], c["rgb_frames"], c["stream_frame_idx"], len(c["conv_calls"]), len(c["cache_after"])) for c in trace["chunks"]]
                  == [([0, 2], 5, 2, 68, 34), ([2, 3], 4, 3, 35, 34)], "Trace stream sequence differs")
            new_scores[sid, arm] = {}
            for field, truth in (("vs_truth", reference["truth"]), ("vs_fp32_reference", reference["generated_s8_cfg1_scale0.01"]), ("vs_eager", eager)):
                scores = score_prediction(metric, prediction, truth); new_scores[sid, arm][field] = scores
                check(scores["evaluated_frame_indices"] == row[field]["evaluated_frame_indices"] == list(range(1, 9)), "Scoring included observed frame")
                for name in METRICS:
                    difference = max(abs(scores[name] - row[field][name]), float(np.max(np.abs(np.asarray(scores[name + "_per_frame"]) - row[field][name + "_per_frame"]))))
                    errors[name] = max(errors[name], difference)
                    check(difference <= (2e-6 if name == "lpips" else 1e-10), "RGB metric recomputation differs")
            delta = int(np.abs(prediction.astype(np.int16) - eager.astype(np.int16)).max()); maximum_pixel_change = max(maximum_pixel_change, delta)
            check(delta == row["eager_rgb_max_abs_delta"], "Eager pixel-difference claim differs")
            check(int(np.abs(prediction.astype(np.int16) - reference["generated_s8_cfg1_scale0.01"].astype(np.int16)).max()) == row["fp32_reference_rgb_max_abs_delta"], "FP32 pixel-difference claim differs")
    summary = {}
    for arm in ARMS:
        arm_rows = [lookup[sid, arm] for sid in ids]; times = [t["decode_seconds"] for r in arm_rows for t in r["timings"]]
        chunks = [[t["chunk_seconds"][i] for r in arm_rows for t in r["timings"]] for i in range(2)]
        summary[arm] = {"windows": 4, "repetitions_per_window": 3, "decode_p50_s": float(np.median(times)), "decode_p95_s": float(np.percentile(times, 95)),
            "decode_max_s": max(times), "chunk_p50_s": [float(np.median(x)) for x in chunks], "chunk_p95_s": [float(np.percentile(x, 95)) for x in chunks],
            "max_repeat_rgb_delta": 0, **{field: {m: float(np.mean([new_scores[sid, arm][field][m] for sid in ids])) for m in METRICS} for field in ("vs_truth", "vs_fp32_reference")}}
        for key, value in summary[arm].items():
            if key in ("vs_truth", "vs_fp32_reference"):
                for metric_name, number in value.items():
                    check(abs(number - result["summary"][arm][key][metric_name]) <= (2e-6 if metric_name == "lpips" else 1e-10), "Stored metric summary differs")
            else:
                check(value == result["summary"][arm][key], "Stored timing/repetition summary differs")
    check(result["summary"] == json.loads((out / "case-summary.json").read_text()), "Summary sidecar differs")
    check(not torch.cuda.is_initialized(), "CPU audit initialized CUDA")
    speedup = summary["eager"]["decode_p50_s"] / summary["rms_silu_compile"]["decode_p50_s"]
    report = {"schema": "miniworld-decoder-rms-compile-audit-v1", "status": "passed", "checks": check.count,
        "completed_utc": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": time.monotonic() - began,
        "windows": 4, "rows": 8, "repetitions_per_window_per_arm": 3, "compiled_graphs_first_call": compiled["compiled_graphs_first_call"], "fused_pairs": 29,
        "no_steady_recompile_evidence": "Hash-bound benchmark checks unique_graphs after second warmup and every steady repetition; complete run indicates guards passed. No final counter snapshot is stored.",
        "raw_finite_evidence": "All saved pre-clamp nonfinite counters are zero; raw floating decoder outputs were not persisted. CPU checks stored uint8 RGB, not unsaved GPU raw values.",
        "state_and_scale_evidence": "Equal fresh BF16 state signatures and original FP32 scale signatures; hash-bound runtime guards compare pre/post-fusion and restored model state. No model state replay in CPU audit.",
        "cache_trace_equal": True, "cache_trace_scope": "Convolution call order/shapes and cache slot shapes/types; not cache tensor-value equality",
        "metric_max_absolute_error": errors, "summary_recomputed": summary, "steady_repeat_max_rgb_delta": 0,
        "compiled_vs_eager_max_pixel_delta_uint8": maximum_pixel_change, "decoder_p50_speedup": speedup,
        "decoder_p50_reduction_fraction": 1 - 1 / speedup,
        "candidate_decoder_optimization": True, "overall_pipeline_passed": False, "test_evaluated": False,
        "source_sha256": {**{name: digest(out / name) for name in ("plan.json", "results.json", "rows.jsonl", "runtime.json", "case-summary.json")},
            "audit_code": digest(Path(__file__)), "audit_common": digest(Path(__file__).with_name("audit_miniworld_lora_common.py")),
            "raw_reader": digest(Path(__file__).with_name("audit_miniworld_prior_bridge_evaluation.py"))},
        "raw_artifact_sha256": raw_hashes, "gpu_used": False, "cuda_initialized": False,
        "limitations": "Four preselected olddev windows, fixed arm order, decoder-only synchronized GPU timing with finite reductions. Cold compilation is separate. Excludes denoising, UVE/prior/seed encoding, RGB conversion/transfer, metrics and I/O. This is a candidate optimization, not independent quality or complete-pipeline latency acceptance."}
    save_json(out / "audit.json", report)
    print(json.dumps({k: report[k] for k in ("status", "checks", "elapsed_seconds", "metric_max_absolute_error", "decoder_p50_speedup", "compiled_vs_eager_max_pixel_delta_uint8")}), flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--out", required=True, type=Path)
    audit(p.parse_args().out)
