"""Independent CPU audit of causal warm-start development artifacts and inputs.

Prior encoding is traced to one observed RGB and frozen encoder source, not
re-executed on CPU. Gaussian/condition supplementary tensors are post-hoc CUDA
reconstructions required to match the original logged hashes exactly.
"""
from __future__ import annotations
import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from audit_miniworld_lora_common import ROOT, Checks, digest, resolve, code_hashes, training_ancestry
from audit_miniworld_matched_evaluation import ObservationOnly, condition_for_motion

BASELINES = ("repeat_current", "incumbent", "frozen_base")
LOWS = ("t0_0.25", "t0_0.5", "t0_0.75")
PRIOR = "static_prior_decode"
METRICS = ("lpips", "ssim", "psnr_db")


def array_digest(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def inside(directory, relative, subdirectory=None):
    directory = Path(directory).resolve(); path = (directory / relative).resolve()
    parent = directory if subdirectory is None else directory / subdirectory
    if Path(relative).is_absolute() or not path.is_relative_to(parent):
        raise AssertionError("Artifact path escaped its designated directory")
    return path


def check_copied(row, original, provenance, check, candidate_mode):
    expected = dict(original); expected.setdefault("split", "val")
    expected.update(measurement_origin="copied_from_audited_reference", generation_timing_is_current_run=False,
        reference_provenance=provenance)
    if row["mode"] == candidate_mode:
        expected["start_noise_time"] = 1.
    check(row == expected, "Copied reference row, historical metric/time or provenance changed")


def check_mixed(row, prior, noise, seed, check):
    t0 = row["start_noise_time"]
    check(t0 in (.25, .5, .75, 1.), "Undeclared start-noise time")
    mixed = noise.clone() if t0 == 1. else (1-t0) * prior + t0 * noise
    check(array_digest(mixed) == row["mixed_initialization_sha256_before_seed_clamp"], "Mixed initialization before seed clamp differs")
    mixed[:, :, :1] = seed
    check(array_digest(mixed) == row["mixed_initialization_sha256_after_seed_clamp"], "Mixed initialization after seed clamp differs")
    check(array_digest(noise) == row["noise_sha256"], "Original/reconstructed Gaussian differs")
    check(array_digest(seed) == row["observed_seed_sha256"], "Independent observed seed differs")
    if t0 < 1:
        check(array_digest(prior) == row["prior_sha256"], "Prior changed across low-noise arms")


def check_costs(row, encoder, check):
    keys = ("generation_seconds", "prior_encode_seconds", "condition_seconds", "decode_seconds",
        "standalone_inference_seconds_including_prior_encode")
    check(all(np.isfinite(row[key]) and row[key] >= 0 for key in keys), "Nonfinite/negative inference cost")
    check(row["prior_encode_seconds"] == encoder["prior_encode_seconds"], "Per-arm encoding cost differs from its single measured encode")
    expected = row["generation_seconds"] + row["condition_seconds"] + row["prior_encode_seconds"]
    check(abs(row["standalone_inference_seconds_including_prior_encode"] - expected) < 1e-9, "Standalone alternative did not charge full encoding cost")
    check(len(row["decode_chunk_seconds"]) == len(row["stream_group_ready_seconds"]) == 2, "Wrong streaming group count")
    check(abs(sum(row["decode_chunk_seconds"]) - row["decode_seconds"]) < 1e-9, "Decode durations inconsistent")
    first, last = row["stream_group_ready_seconds"]
    check(0 <= first <= last <= row["generation_seconds"], "Streaming deadlines exceed synchronized generation")
    check(first == row["first_four_future_ready_seconds"] and last == row["all_eight_future_ready_seconds"]
        and abs(last-first-row["second_four_future_interval_seconds"]) < 1e-9, "Streaming interval fields differ")
    check(row["measurement_origin"] == "generated_in_this_warm_start_evaluation"
        and row["generation_timing_is_current_run"] is True, "New timing origin differs")
    if row["mode"] == PRIOR:
        check(row["condition_used"] is False and row["condition_seconds"] == 0. and row["sampling_steps"] == 0,
            "Static prior control falsely claims conditioned generation")
    else:
        check(row["condition_used"] is True and row["condition_seconds"] == encoder["condition_seconds"], "Low-noise condition costs changed")
        check((row["sampling_steps"], row["cfg"], row["vae_dtype"]) == (8, 1., "float32"), "Fixed sampling contract differs")
        check(row["sampler"]["model_forward_calls"] == 17 and row["sampler"]["start_noise_time"] == row["start_noise_time"], "Warm-start sampler metadata differs")


def statistics(rows, reference_mode, check, results):
    modes = (*BASELINES, reference_mode, PRIOR, *LOWS)
    routes = sorted({row["route"] for row in rows})
    route_means = {mode: {route: {metric: float(np.mean([row[metric] for row in rows
        if row["mode"] == mode and row["route"] == route])) for metric in METRICS} for route in routes} for mode in modes}
    means = {mode: {metric: float(np.mean([route_means[mode][route][metric] for route in routes]))
        for metric in METRICS} for mode in modes}
    check(results["bootstrap_draws"] == 10000 and results["bootstrap_seed"] == 17, "Changed route bootstrap contract")
    rng = np.random.default_rng(17); indices = rng.integers(0, len(routes), size=(10000, len(routes)))
    for mode in modes:
        for metric in METRICS:
            check(abs(means[mode][metric]-results["summary"][mode][metric]) < 1e-12, "Equal-route mean differs")
            for route in routes:
                check(abs(route_means[mode][route][metric]-results["per_route"][mode][route][metric]) < 1e-12, "Per-route mean differs")
    for mode in (PRIOR, *LOWS):
        expected_others = (*BASELINES, reference_mode, *(() if mode == PRIOR else (PRIOR,)))
        check(set(results["paired_differences"][mode]) == set(expected_others), "Missing same-checkpoint/static/baseline comparisons")
        for other in expected_others:
            for metric in METRICS:
                delta = np.array([route_means[mode][route][metric]-route_means[other][route][metric] for route in routes])
                interval = np.quantile(delta[indices].mean(axis=1), [.025, .975], method="linear")
                actual = results["paired_differences"][mode][other][metric]
                check(np.max(np.abs(interval-actual["route_bootstrap_95pct"])) < 1e-12
                    and abs(float(delta.mean())-actual["route_equal_mean"]) < 1e-12, "Independent paired bootstrap differs")
                check(actual["per_route"] == dict(zip(routes, delta.tolist())) and actual["bootstrap_replicates"] == 10000
                    and actual["bootstrap_seed"] == 17 and actual["routes"] == 4, "Paired bootstrap population changed")
        selected = [row for row in rows if row["mode"] == mode]
        for key, actual in results["timing_seconds"][mode].items():
            values = [row[key] for row in selected]
            expected = {"p50": float(np.median(values)), "p95": float(np.percentile(values, 95)), "max": float(max(values))}
            check(actual == expected, "Timing summary differs")
    return {"summary": means, "route_means": route_means, "paired_differences": results["paired_differences"]}


def source_trace(check):
    path = ROOT / "scripts/evaluate_miniworld_lora_warm_start.py"
    tree = ast.parse(path.read_text())
    functions = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    rgb = functions["current_rgb"]
    rgb_reads = [node for node in ast.walk(rgb) if isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Subscript) and isinstance(node.value.value, ast.Name)
        and node.value.value.id == "sample" and isinstance(node.value.slice, ast.Constant) and node.value.slice.value == "rgb"]
    check(len(rgb_reads) == 1 and isinstance(rgb_reads[0].slice, ast.Constant) and rgb_reads[0].slice.value == 0,
        "Prior source no longer selects exactly current RGB index zero")
    encode_calls = [node.func.id for node in ast.walk(functions["encode"]) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)]
    check(encode_calls.count("current_rgb") == encode_calls.count("encode_observed_static_prior") == 1,
        "Window encoder no longer has one single-frame input/encode call")
    infer = functions["generate_warm"]
    check(any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "observed_input"
        for node in ast.walk(infer)), "Inference no longer applies observed-field allowlist")
    controller = functions["run_controls"]
    prior_call = next(node for node in controller.body if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == "verify_reference")
    loops = [node for node in controller.body if isinstance(node, ast.For)]
    check(prior_call.lineno < loops[-1].lineno, "Reference parity no longer precedes prior loop")
    return {"observed_rgb_index": 0, "single_encoder_call_per_window_source": True,
        "exact_t1_gate_precedes_prior_loop_source": True,
        "prior_encoder_reexecuted_on_CPU": False,
        "scope": "Hash-bound source/interface and saved observed RGB identity establish provenance; prior latent numerical encoding is not recomputed by this CPU audit"}


def audit(run, out, inputs):
    started = time.monotonic(); check = Checks(); run, out, inputs = map(resolve, (run, out, inputs))
    paths = {key: out/name for key, name in (("plan", "plan.json"), ("results", "results.json"),
        ("rows", "rows.jsonl"), ("parity", "parity.json"), ("prior_encodings", "prior-encodings.json"))}
    plan, results = (json.loads(paths[key].read_text()) for key in ("plan", "results"))
    rows = [json.loads(line) for line in paths["rows"].read_text().splitlines() if line.strip()]
    check(results["plan"] == plan and results["rows"] == rows, "Warm plan/results/log differ")
    check(plan["schema"] == "miniworld-lora-causal-warm-start-dev-v1", "Unexpected warm evaluation schema")
    check(plan["start_noise_times"] == [.25, .5, .75, 1.] and plan["sampling_steps"] == 8 and plan["cfg"] == 1.
        and plan["vae_dtype"] == "float32" and plan["seed"] == 17 and plan["metric_frames"] == list(range(1,9)), "Frozen warm contract changed")
    check(results["test_evaluated"] is False and results["overall_passed"] is False and results["selection_is_final_test_authorization"] is False,
        "Development/static prior incorrectly declared final success")
    check(results["reference_timings_are_historical"] is True, "Copied timing represented as current")
    code_hashes(plan["code_sha256"], check)
    tp = run/"experiment-plan.json"; config = json.loads(tp.read_text())["config"]; code_hashes(config["code_sha256"], check)
    data_run = resolve(config["data_run"]); mp, ip = data_run/"data/manifest.json", data_run/"cache/index.json"
    check(digest(mp) == config["manifest_sha256"] == plan["manifest_sha256"], "Manifest changed")
    check(digest(ip) == config["cache_index_sha256"] == plan["cache_index_sha256"], "Cache changed")
    data = {row["sample_id"]: row for row in json.loads(mp.read_text())["samples"]}
    index = json.loads(ip.read_text()); cache = {row["sample_id"]: row for row in index["samples"]}
    ids = sorted(sid for sid, row in data.items() if row["eval_partition"] == "dev")
    check(ids == [row["sample_id"] for row in plan["samples"]] and len(ids) == 32, "Not exactly original 32 new-dev windows")
    check(len({data[sid]["recording_day"] for sid in ids}) == 4 and set(Counter(data[sid]["route"] for sid in ids).values()) == {8}, "Development route/day structure changed")
    forbidden = {row["recording_day"] for row in data.values() if row["eval_partition"] != "train"}
    candidate = plan["candidate"]; cp = resolve(candidate["path"])
    check(digest(cp) == candidate["sha256"], "Warm candidate bytes changed")
    state = torch.load(cp, map_location="cpu", weights_only=True)
    check(state["config"] == config and state["plan_sha256"] == digest(tp) and state["step"] == candidate["step"], "Warm checkpoint training binding differs")
    ancestry = training_ancestry(cp, config["base_sha256"], forbidden, check)
    check(digest(ROOT/"weights/miniworld/MiniWorld_0_5b_re10k.pt") == config["base_sha256"], "Frozen base changed")
    check(digest(ROOT/"weights/miniworld/Wan2.2_VAE.pth") == index["identity"]["vae_sha256"], "Frozen VAE changed")
    ref = plan["reference"]; reference = resolve(ref["directory"])
    for key in ("audit", "plan", "results", "rows"):
        name = "rows.jsonl" if key == "rows" else key + ".json"
        check(digest(reference/name) == ref[key+"_sha256"], "Audited reference changed")
    refaudit = json.loads((reference/"audit.json").read_text()); refresult = json.loads((reference/"results.json").read_text())
    check(refaudit["status"] == "passed" and refaudit["schema"] == "miniworld-lora-development-audit-v1"
        and refaudit["test_images_or_predictions_read"] is False, "Invalid original reference audit")
    check(all(refaudit["source_sha256"][key] == ref[key+"_sha256"] for key in ("plan","results","rows")), "Reference audit binding stale")
    check(refaudit["source_sha256"]["training_plan"] == digest(tp)
        and refresult["plan"]["manifest_sha256"] == plan["manifest_sha256"]
        and refresult["plan"]["cache_index_sha256"] == plan["cache_index_sha256"], "Reference different training/data")
    ref_training_audit = run/f"training-audit-0-{max(c['step'] for c in refresult['plan']['checkpoints'])}.json"
    check(digest(ref_training_audit) == refaudit["source_sha256"]["training_audit"]
        and json.loads(ref_training_audit.read_text())["status"] == "passed", "Reference training audit changed")
    for key, filename in (("audit_code", "scripts/audit_miniworld_lora_evaluation.py"),
        ("audit_common", "scripts/audit_miniworld_lora_common.py"), ("observation_guard", "scripts/audit_miniworld_matched_evaluation.py")):
        check(refaudit["source_sha256"][key] == digest(ROOT/filename), "Reference audit source changed")
    reference_mode = f"lora{candidate['step']}_scale{float(plan['scale'])}"
    check(ref["candidate_mode"] == reference_mode and any(c["step"] == candidate["step"] and c["sha256"] == candidate["sha256"]
        for c in refresult["plan"]["checkpoints"]), "Different checkpoint used for t1 comparison")
    check(results["metric"] == refresult["metric"], "Metric identity changed")
    metric = results["metric"]
    for key in ("trunk_weights", "linear_weights"):
        check(digest(resolve(metric[key]["path"])) == metric[key]["sha256"], "Metric weights changed")
    for name, value in metric["package_code_sha256"].items():
        check(digest(resolve(metric["linear_weights"]["path"]).parents[2]/name) == value, "Metric implementation changed")
    original_rows = {(row["sample_id"], row["mode"]): row for row in refresult["rows"]}
    modes = (*BASELINES, reference_mode, PRIOR, *LOWS)
    lookup = {(row["sample_id"], row["mode"]): row for row in rows}
    check(len(rows) == len(lookup) == 256 and set(lookup) == {(sid, mode) for sid in ids for mode in modes}, "Warm 256-row coverage differs")
    expected_order = [(sid, mode) for sid in ids for mode in BASELINES] + [(sid, reference_mode) for sid in ids] + [(sid, mode) for sid in ids for mode in (PRIOR,*LOWS)]
    check([(row["sample_id"],row["mode"]) for row in rows] == expected_order, "Warm reference/prior/low generation order changed")
    raw_lookup = {(row["sample_id"],row["mode"]):row for row in results["raw_files"]}
    check(len(raw_lookup) == len(results["raw_files"]) == 256 and set(raw_lookup) == set(lookup), "Raw inventory differs")
    expected_raw = {f"{sid}__{mode}.npz" for sid in ids for mode in ("truth",*modes)}
    check({path.name for path in (out/"raw").glob("*.npz")} == expected_raw, "Missing/extra original raw artifact")
    encodings = json.loads(paths["prior_encodings"].read_text())
    check(encodings == results["prior_encodings"] and [row["sample_id"] for row in encodings] == ids, "Prior encoded more/less than once per window")
    encoded = {row["sample_id"]:row for row in encodings}
    check({path.name for path in (out/"priors").glob("*.npz")} == {sid+".npz" for sid in ids}, "Prior inventory differs")
    supplemental_path = inputs/"index.json"; supplemental = json.loads(supplemental_path.read_text())
    check(supplemental["schema"] == "miniworld-warm-input-reconstruction-v1" and supplemental["status"] == "complete"
        and supplemental["model_or_VAE_inference"] is False, "Incomplete/wrong supplemental input reconstruction")
    check(supplemental["original_sha256"] == {key:digest(path) for key,path in paths.items()}, "Supplemental inputs bind different original results")
    check(resolve(supplemental["original_run"]).resolve() == out.resolve(), "Supplemental directory identity differs")
    check(supplemental["manifest_sha256"] == plan["manifest_sha256"] and supplemental["cache_index_sha256"] == plan["cache_index_sha256"], "Supplemental data changed")
    code_hashes(supplemental["source_sha256"], check)
    check(all(supplemental["source_sha256"].get(key)==value for key,value in plan["code_sha256"].items()), "Reconstruction source differs from original")
    check(supplemental["environment"]["versions"]["torch"] == results["environment"]["versions"]["torch"]
        and supplemental["environment"]["device"] == results["environment"]["device"]
        and supplemental["environment"]["cuda"] == results["environment"]["cuda"], "Reconstruction torch/CUDA/device differs")
    recon = {row["sample_id"]:row for row in supplemental["samples"]}
    check(list(recon) == ids and len(supplemental["samples"]) == 32, "Supplemental coverage differs")
    raw_hashes, prior_hashes, input_hashes = {}, {}, {}; psnr_errors, seed_errors, cpu_condition_errors = [], [], []
    observation_reads = set(); copied_files = 0
    for sid in ids:
        source = data[sid]; cachefile = ip.parent/cache[sid]["file"]; sourcefile = mp.parent/source["file"]
        check(source["split"] == "val" and cache[sid]["partition"] == "dev", "Reading outside newdev")
        check(digest(sourcefile)==source["sha256"] and digest(cachefile)==cache[sid]["sha256"], "Source/cache bytes changed")
        sample = torch.load(cachefile,map_location="cpu",weights_only=True)
        with np.load(sourcefile,allow_pickle=False) as original:
            truth = original["rgb"].copy()
            check(np.array_equal(truth,sample["rgb"].numpy()), "Cached RGB differs from source")
            for key in ("history_timestamp_s","history_speed_timestamp_s","history_speed_mps"):
                check(np.array_equal(original[key],sample[key].numpy()), "Past observation/cache mismatch")
        truth_path = out/"raw"/f"{sid}__truth.npz"
        with np.load(truth_path,allow_pickle=False) as saved:
            check(saved.files==["truth"] and np.array_equal(saved["truth"],truth), "Saved truth differs")
        for relative in [f"raw/{sid}__truth.npz", *[lookup[sid,mode]["raw_file"] for mode in (*BASELINES,reference_mode)]]:
            path=inside(out,relative,"raw"); old=inside(reference,relative,"raw")
            checksum=digest(path)
            check(checksum==digest(old)==refaudit["raw_artifact_sha256"][relative], "Reference copy not byte-identical")
            check((path.stat().st_dev,path.stat().st_ino)!=(old.stat().st_dev,old.stat().st_ino), "Reference copy aliases original")
            raw_hashes[relative]=checksum;copied_files+=1
        for mode in (*BASELINES,reference_mode):
            check_copied(lookup[sid,mode],original_rows[sid,mode],ref,check,reference_mode)
        encoder=encoded[sid];priorpath=inside(out,encoder["prior_file"],"priors")
        check(digest(priorpath)==encoder["prior_file_sha256"], "Saved prior bytes changed")
        prior_hashes[encoder["prior_file"]]=digest(priorpath)
        with np.load(priorpath,allow_pickle=False) as saved:
            check(saved.files==["static_prior"], "Unexpected prior file fields")
            prior=torch.from_numpy(saved["static_prior"].copy())
        seed=sample["initial_latent"]
        check(tuple(prior.shape)==(1,48,3,16,28) and prior.dtype==seed.dtype==torch.float32 and bool(torch.isfinite(prior).all()), "Invalid encoded prior")
        seed_error=float((prior[:,:,:1]-seed).abs().max());seed_errors.append(seed_error)
        check(seed_error<=.02 and seed_error==encoder["prior_seed_max_abs_error"], "Prior seed causality bound differs")
        check(encoder["seed_causality_tolerance"]==.02 and encoder["encode_count_for_window"]==1
            and encoder["repeated_raw_frames"]==9 and encoder["latent_frames"]==3, "Prior encoding contract changed")
        check(array_digest(truth[0])==encoder["observed_rgb_sha256"] and array_digest(prior)==encoder["prior_sha256"]
            and array_digest(seed)==encoder["observed_seed_sha256"], "Prior observed-frame/latent/seed hashes differ")
        extra=recon[sid];inputpath=inside(inputs,extra["file"],"tensors")
        check(digest(inputpath)==extra["sha256"], "Supplemental input bytes changed");input_hashes[extra["file"]]=digest(inputpath)
        with np.load(inputpath,allow_pickle=False) as saved:
            check(set(saved.files)=={"gaussian_noise","condition"}, "Unexpected supplemental tensor fields")
            noise=torch.from_numpy(saved["gaussian_noise"].copy());condition=torch.from_numpy(saved["condition"].copy())
        check(tuple(noise.shape)==(1,48,3,16,28) and tuple(condition.shape)==(1,3,1105,16,28)
            and noise.dtype==condition.dtype==torch.float32 and bool(torch.isfinite(noise).all()) and bool(torch.isfinite(condition).all()), "Invalid supplemental input dimensions/values")
        check(extra["source_sha256"]==source["sha256"] and extra["cache_sha256"]==cache[sid]["sha256"]
            and extra["generation_device"]=="cuda", "Supplemental source/device identity differs")
        expected_seed=int.from_bytes(hashlib.sha256(f"miniworld-expanded:17:{sid}".encode()).digest()[:8],"big")%(2**63-1)
        check(expected_seed==extra["noise_seed"], "Wrong local per-window Gaussian seed")
        hashes={"noise_sha256":array_digest(noise),"condition_sha256":array_digest(condition),
            "pose_sha256":array_digest(condition[:,:,:720]),"uve_sha256":array_digest(condition[:,:,720:1104]),
            "validity_sha256":array_digest(condition[:,:,1104:])}
        check(all(extra[key]==value for key,value in hashes.items()), "Supplemental tensor hash mismatch")
        observation=ObservationOnly(sample);cpu_condition,meta=condition_for_motion(observation,rollout_frames=3,units_per_meter=plan["scale"],device="cpu")
        observation_reads.update(observation.reads)
        check(meta==encoder["condition_metadata"] and meta["query_offsets_s"]==[i/10 for i in range(9)], "Original actual camera time or observed condition metadata changed")
        check(torch.equal(cpu_condition[:,:,720:],condition[:,:,720:]), "Causal UVE/validity values differ from independent CPU reconstruction")
        cpu_condition_errors.append(float((cpu_condition[:,:,:720]-condition[:,:,:720]).abs().max()))
        for mode in modes:
            row=lookup[sid,mode]
            check(row["partition"]=="dev" and row["split"]=="val" and all(row[key]==source[key] for key in ("route","recording_day")), "Row cohort identity mismatch")
            item=raw_lookup[sid,mode];path=inside(out,row["raw_file"],"raw")
            check(item["file"]==row["raw_file"] and digest(path)==item["sha256"]==row["raw_sha256"], "Prediction raw digest mismatch")
            raw_hashes[row["raw_file"]]=digest(path)
            with np.load(path,allow_pickle=False) as saved:
                check(set(saved.files)==({"prediction"} if mode=="repeat_current" else {"prediction","latents"}), "Prediction raw fields changed")
                prediction=saved["prediction"]
                check(prediction.shape==truth.shape==(9,256,448,3) and prediction.dtype==truth.dtype==np.uint8, "Invalid raw RGB shape/dtype")
                if mode=="repeat_current":
                    check(np.array_equal(prediction,np.repeat(truth[:1],9,axis=0)), "Current-frame repetition differs")
                else:
                    latent=saved["latents"]
                    check(latent.shape==(1,48,3,16,28) and latent.dtype==np.float32 and np.isfinite(latent).all(), "Invalid raw latent values")
                    check(np.array_equal(latent,prior.numpy()) if mode==PRIOR else np.array_equal(latent[:,:,:1],seed.numpy()), "Static prior or independently clamped latent seed differs")
                delta=(prediction[1:].astype(np.float32)/255.).astype(np.float64)-(truth[1:].astype(np.float32)/255.).astype(np.float64)
                psnr=10*np.log10(1/np.maximum(np.mean(delta*delta,axis=(1,2,3)),1e-12))
                error=float(np.max(np.abs(psnr-row["psnr_db_per_frame"])));psnr_errors.append(error)
                check(error<1e-10, "Independent future PSNR differs")
            check(row["evaluated_frame_indices"]==list(range(1,9)), "Observed frame scored as future")
            for metric_name in METRICS:
                values=row[metric_name+"_per_frame"]
                check(len(values)==8 and np.isfinite(values).all() and abs(float(np.mean(values))-row[metric_name])<1e-12, "Per-frame metric/mean differs")
            check(row["lpips"] >= 0 and -1 <= row["ssim"] <= 1, "Metric outside mathematical range")
            if mode in (PRIOR,*LOWS):
                check_costs(row,encoder,check)
                check(row["prior_sha256"]==encoder["prior_sha256"] and row["prior_file_sha256"]==encoder["prior_file_sha256"]
                    and row["observed_rgb_sha256"]==encoder["observed_rgb_sha256"], "Prior provenance changed across arms")
                check(row["prior_seed_max_abs_error"]==seed_error and row["encode_count_for_window"]==1
                    and row["observed_seed_sha256"]==encoder["observed_seed_sha256"], "Per-arm prior seed/encoding claims differ")
            if mode in LOWS:
                check(row["start_noise_time"]==float(mode[3:]) and row["noise_seed"]==expected_seed, "Start time or Gaussian seed changed")
                check(all(row[key]==value for key,value in hashes.items()) and row["condition_metadata"]==meta, "Original logged input differs from exact reconstruction")
                check_mixed(row,prior,noise,seed,check)
        check(hashes["noise_sha256"]==lookup[sid,reference_mode]["noise_sha256"], "Warm/reference Gaussian mismatch")
    parity=json.loads(paths["parity"].read_text());check(results["parity"]==[parity] and parity["sample_id"]==ids[0], "First fixed-window parity proof differs")
    parity_path=inside(out,parity["raw_file"])
    check(digest(parity_path)==parity["raw_sha256"], "Parity proof raw changed")
    raw_hashes[parity["raw_file"]]=digest(parity_path)
    with np.load(parity_path,allow_pickle=False) as actual, np.load(inside(reference,lookup[ids[0],reference_mode]["raw_file"],"raw"),allow_pickle=False) as original:
        check(all(np.array_equal(actual[key],original[key]) for key in ("prediction","latents")), "First-window t1 raw/latent parity is not exact")
    check(parity["rgb_exact"] is True and parity["latent_exact"] is True and parity["rgb_max_abs_0_255"]==parity["latent_max_abs"]==0, "Parity fields false")
    with np.load(inside(inputs,recon[ids[0]]["file"],"tensors"),allow_pickle=False) as saved:
        noise=torch.from_numpy(saved["gaussian_noise"].copy())
    first_seed=torch.load(ip.parent/cache[ids[0]]["file"],map_location="cpu",weights_only=True)["initial_latent"]
    check_mixed(parity,None,noise,first_seed,check)
    previews=[next(sid for sid in ids if data[sid]["route"]==route) for route in sorted({data[sid]["route"] for sid in ids})]
    check(plan["preview_ids"]==previews and all((out/f"{sid}-contact.png").is_file() for sid in previews), "Four fixed route contacts missing/changed selection")
    independent=statistics(rows,reference_mode,check,results);trace=source_trace(check)
    contract_path=data_run/"optimization-contract.json";contract=json.loads(contract_path.read_text())
    check(contract["quality_gate"]["bootstrap_replicates"]==10000 and contract["quality_gate"]["bootstrap_seed"]==17, "Optimization contract CI differs")
    return {"schema":"miniworld-warm-start-development-audit-v1","status":"passed","checks":check.count,
        "created_utc":datetime.now(timezone.utc).isoformat(),"elapsed_seconds":time.monotonic()-started,
        "device":"cpu","GPU_used":False,"test_images_or_predictions_read":False,"windows":32,"rows":256,
        "copied_reference_rows":128,"new_rows":128,"byte_identical_reference_files":copied_files,
        "same_checkpoint_t1_exact":True,"prior_encodings":encodings,"prior_encoder_source_trace":trace,
        "seed_causality_max_abs":max(seed_errors),"original_logged_inputs_match_posthoc_reconstruction":True,
        "all_mixed_initialization_hashes_recomputed":True,"condition_CPU_pose_max_abs_difference":max(cpu_condition_errors),
        "condition_observed_fields_read":sorted(observation_reads),"independent_PSNR_max_abs_error":max(psnr_errors),
        **independent,"static_prior_is_diagnostic_not_success_candidate":True,"overall_passed":False,
        "source_sha256":{**{key:digest(path) for key,path in paths.items()},"training_plan":digest(tp),"manifest":digest(mp),
            "cache_index":digest(ip),"optimization_contract":digest(contract_path),"inputs_index":digest(supplemental_path),
            "audit_code":digest(__file__),"audit_common":digest(ROOT/"scripts/audit_miniworld_lora_common.py"),
            "observation_guard":digest(ROOT/"scripts/audit_miniworld_matched_evaluation.py")},
        "candidate_ancestry":ancestry,"reference_binding":ref,"raw_artifact_sha256":raw_hashes,
        "prior_artifact_sha256":prior_hashes,"input_reconstruction_artifact_sha256":input_hashes,
        "limitations":"Prior FP32 VAE encoding is established by observed-frame identity and frozen single-frame code provenance, not CPU VAE re-execution. Gaussian/condition tensors were reconstructed after the run on CUDA and matched original logged hashes before saving. CPU independently recomputes all mixed hashes, UVE/validity and condition metadata; CPU/CUDA ray trig differences are reported without claiming bitwise equivalence. LPIPS/SSIM inference is not repeated; weights/code and all per-frame values are bound. Prior decode is a diagnostic, not an eligible generative success. Four-route dev bootstrap does not authorize test. Latency excludes existing UVE/seed encoding, CPU RGB conversion, metrics and I/O; historical reference timing is not a controlled cross-session speed comparison."}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--run",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--inputs",type=Path,required=True)
    args=p.parse_args();torch.set_num_threads(2)
    result=audit(args.run,args.out,args.inputs);path=resolve(args.out)/"audit.json"
    if path.exists():raise FileExistsError("Preserve existing audit evidence")
    path.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({key:result[key] for key in ("status","checks","rows","windows","seed_causality_max_abs","elapsed_seconds")}),flush=True)


if __name__=="__main__":main()
