"""CPU recomputation of the completed paired2048 image-strong development comparison.

This audit uses saved actual inputs. It does not regenerate CUDA conditions,
run a video model, read sealed test images, or edit any experiment source.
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
from measure_miniworld_perceptual import load_metric, save_json
from evaluate_miniworld_expanded import score_prediction, sample_seed

NEW = ("bridge2048_rho0.5", "image_strong2048_rho0.5")
METRICS = ("lpips", "ssim", "psnr_db")
MARKERS = {"measurement_origin", "generation_timing_is_current_run", "reference_provenance"}


from audit_miniworld_prior_bridge_evaluation import arrsha, read_npz


def bind_training_audits(plan, check):
    """Reuse completed independent training audits only through exact evidence bindings."""
    check(set(plan["candidates"]) == {"bridge", "image_strong"}, "Unexpected candidates")
    bindings = {}
    for arm, candidate in plan["candidates"].items():
        checkpoint = resolve(candidate["path"]); run = checkpoint.parent.parent
        name = "training-audit-0-2048.json" if arm == "bridge" else "training-audit-1024-2048.json"
        path = run / name; value = json.loads(path.read_text()); source = value["source_sha256"]
        check(value["status"] == "passed" and digest(checkpoint) == candidate["sha256"], "Training audit/checkpoint invalid")
        check(source["plan"] == digest(run / "experiment-plan.json"), "Training audit plan changed")
        check(source["manifest"] == plan["manifest_sha256"] and source["cache_index"] == plan["cache_index_sha256"], "Training/evaluation data identity differs")
        script = "audit_miniworld_prior_bridge_training.py" if arm == "bridge" else "audit_miniworld_image_strong_training.py"
        check(source["audit_code"] == digest(Path(__file__).with_name(script)), "Training audit source changed")
        check(source["audit_common"] == digest(Path(__file__).with_name("audit_miniworld_lora_common.py")), "Training audit helper changed")
        if arm == "bridge":
            check(value["updates"] == 2048 and {r["step"]:r["sha256"] for r in value["checkpoints"]}[2048] == candidate["sha256"], "Control final checkpoint not audited")
            for field in ("reports", "logs"):
                for filename, checksum in source[field].items():
                    check(digest(run / "training" / filename) == checksum, "Control audit report/log changed")
        else:
            check(value["schema"] == "miniworld-image-strong-training-audit-v1", "Wrong strong training audit schema")
            check(value["global_start_step"] == 1024 and value["global_end_step"] == 2048
                  and source["checkpoint"] == candidate["sha256"] and value["optimizer_states"] == 118
                  and value["parent_and_initial_UVE_LoRA_Adam_RNG_exact"]
                  and value["sample_task_noise_identical_to_control"], "Auxiliary training audit incomplete")
            check(value["weight_selection"] == plan["weight_selection"]
                  and digest(resolve(value["weight_selection"]["path"])) == source["selection_decision"]
                  == plan["weight_selection"]["sha256"], "Weight selection differs from audited training")
            for key, filename in (("initialization", "initialization.pt"), ("report", "report-1024-2048.json"), ("log", "steps-1024-2048.jsonl")):
                check(digest(run / "training" / filename) == source[key], "Auxiliary audit evidence changed")
            check(source["control_checkpoint"] == plan["candidates"]["bridge"]["sha256"], "Audited control differs from evaluated control")
            for key in ("parent_audit", "control_audit"):
                check(digest(resolve(value[key]["path"])) == value[key]["sha256"], "Training ancestor audit changed")
        bindings[arm] = {"file": str(path), "sha256": digest(path), "checkpoint_sha256": candidate["sha256"], "source_sha256": source}
    return bindings


def independent_weak_differences(current, previous, saved, check):
    """Recompute supplemental route differences without the evaluator helper."""
    check(set(current) == set(previous) and len(current) == 32, "Supplemental pairing incomplete")
    routes = sorted({row["route"] for row in current.values()})
    check(len(routes) == 4, "Supplemental comparison is not four routes")
    result = {}
    for metric in METRICS:
        differences = []
        for route in routes:
            ids = sorted(sid for sid,row in current.items() if row["route"] == route)
            check(len(ids) == 8 and all(previous[sid]["route"] == route for sid in ids), "Supplemental route pairing differs")
            value = float(np.mean([current[sid][metric]-previous[sid][metric] for sid in ids]))
            check(abs(value-saved[metric]["per_route"][route]) < 2e-6, "Supplemental per-route difference differs")
            differences.append(value)
        delta = np.asarray(differences)
        draws = np.random.default_rng(17).integers(0,4,(10000,4))
        ci = np.quantile(delta[draws].mean(1),[.025,.975]).tolist()
        check(saved[metric]["bootstrap_replicates"] == 10000 and saved[metric]["bootstrap_seed"] == 17,
              "Supplemental bootstrap contract differs")
        check(np.max(np.abs(np.asarray(ci)-saved[metric]["route_bootstrap_95pct"])) < 2e-6
              and abs(float(delta.mean())-saved[metric]["route_equal_mean"]) < 2e-6,
              "Supplemental bootstrap differs")
        result[metric] = {"route_equal_mean":float(delta.mean()),"route_bootstrap_95pct":ci}
    return result


def verify_historical_weak(out, plan, result, ids, recomputed, check):
    binding = plan["historical_weak_reference"]; directory = resolve(binding["directory"])
    check(binding["timings_are_historical"] is True, "Weak timing history not marked")
    for key, name in (("audit","audit.json"),("plan","plan.json"),("results","results.json"),("rows","rows.jsonl")):
        check(digest(directory/name) == binding[key+"_sha256"], "Weak history artifact changed")
    audit = json.loads((directory/"audit.json").read_text())
    weak_plan = json.loads((directory/"plan.json").read_text())
    weak_result = json.loads((directory/"results.json").read_text())
    logged = [json.loads(line) for line in (directory/"rows.jsonl").read_text().splitlines()]
    check(audit["schema"] == "miniworld-image-auxiliary-development-audit-v1" and audit["status"] == "passed"
          and audit["rows"] == 320 and audit["windows"] == 32, "Missing passed weak history audit")
    for key in ("plan","results","rows"):
        check(audit["source_sha256"][key] == binding[key+"_sha256"], "Weak audit source binding differs")
    check(audit["source_sha256"]["audit_code"] == digest(Path(__file__).with_name("audit_miniworld_image_auxiliary_evaluation.py")),
          "Weak audit code changed")
    check(weak_result["plan"] == weak_plan and weak_result["rows"] == logged, "Weak original log/plan differs")
    check(weak_plan["schema"] == "miniworld-image-auxiliary-development-v1" and weak_plan["samples"] == plan["samples"]
          and weak_plan["warm_reference"] == plan["warm_reference"] and audit["reference_binding"] == plan["warm_reference"],
          "Weak cohort or warm reference differs")
    check(weak_result["metric"] == result["metric"], "Weak perceptual metric differs")
    for key in ("manifest_sha256","cache_index_sha256","sampling_steps","cfg","vae_dtype","rho","scale","seed","metric_frames"):
        check(weak_plan[key] == plan[key], "Weak evaluation contract differs: "+key)
    code_hashes(weak_plan["code_sha256"],check)
    candidate = binding["candidate"]
    check(candidate == weak_plan["candidates"]["image_auxiliary"] and digest(resolve(candidate["path"])) == candidate["sha256"],
          "Weak checkpoint identity changed")
    training = audit["training_audit_bindings"]["image_auxiliary"]
    check(digest(resolve(training["file"])) == training["sha256"] and training["checkpoint_sha256"] == candidate["sha256"],
          "Weak training audit changed")
    selection = plan["weight_selection"]["evidence_sha256"]
    check(selection["image-auxiliary-evaluation-2048/results.json"] == binding["results_sha256"]
          and selection["image-auxiliary-evaluation-2048/audit.json"] == binding["audit_sha256"],
          "Supplemental reference differs from development choice evidence")
    previous = {r["sample_id"]:r for r in logged if r["mode"] == "image_auxiliary2048_rho0.5"}
    selected = result["historical_weak_rows"]
    check(len(selected) == 32 and [r["sample_id"] for r in selected] == ids
          and all(row == previous[row["sample_id"]] for row in selected), "Supplemental weak rows changed")
    for row in selected:
        sid = row["sample_id"]
        check(row["partition"] == "dev" and row["evaluated_frame_indices"] == list(range(1,9)), "Weak row scope differs")
        check(row["candidate_sha256"] == candidate["sha256"], "Weak row checkpoint differs")
        check(digest(directory/row["raw_file"]) == row["raw_sha256"] == audit["raw_artifact_sha256"][row["raw_file"]],
              "Supplemental weak prediction bytes changed")
        truth = f"raw/{sid}__truth.npz"
        check(digest(directory/truth) == digest(out/truth) == audit["raw_artifact_sha256"][truth], "Supplemental truth differs")
        for key in ("condition_sha256","noise_sha256","prior_sha256","observed_seed_sha256",
                    "mixed_initialization_sha256_after_seed_clamp"):
            current_row = next(r for r in result["rows"] if r["sample_id"] == sid and r["mode"] == NEW[1])
            check(row[key] == current_row[key], "Supplemental strong/weak inference inputs differ")
    supplemental = result["historical_weak_comparison"]
    check(supplemental["current"] == NEW[1] and supplemental["historical"] == "image_auxiliary2048_rho0.5"
          and supplemental["not_part_of_frozen_baseline_matrix"] is True
          and supplemental["historical_timing_not_compared"] is True, "Weak history mixed with frozen baselines/current timing")
    current = {sid:recomputed[sid,NEW[1]] for sid in ids}
    comparisons = independent_weak_differences(current,previous,supplemental["paired_differences"],check)
    return {"reference_binding":binding,"copied_weak_rows_exact":32,"paired_differences":comparisons,
        "outside_frozen_baseline_matrix":True,"historical_metrics_reused_from_audit":True}


def audit(out):
    began = time.monotonic(); check = Checks(); out = resolve(out)
    if (out / "audit.json").exists(): raise FileExistsError("Preserve existing audit evidence")
    check(not torch.cuda.is_initialized(), "CPU audit must not initialize CUDA")
    plan = json.loads((out / "plan.json").read_text())
    result = json.loads((out / "results.json").read_text())
    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    check(result["plan"] == plan and result["rows"] == rows, "Plan/log/results mismatch")
    check(plan["schema"] == "miniworld-image-strong-development-v1", "Wrong experiment")
    check((plan["metric_frames"], plan["seed"], plan["rho"], plan["bootstrap_draws"], plan["bootstrap_seed"])
          == (list(range(1, 9)), 17, .5, 10000, 17), "Changed metric/input/CI contract")
    check(result["test_evaluated"] is False and result["selection_is_final_test_authorization"] is False,
          "Development claimed as final test")
    code_hashes(plan["code_sha256"], check)
    check(json.loads((out / "progress.json").read_text()) == {"stage":"complete","rows":320,"reused_rows":256,"new_rows":64}, "Evaluation incomplete")
    training_bindings = bind_training_audits(plan, check)
    data_run = out.parent; mp = data_run / "data/manifest.json"; ip = data_run / "cache/index.json"
    check(digest(mp) == plan["manifest_sha256"] and digest(ip) == plan["cache_index_sha256"], "Source data changed")
    data = {r["sample_id"]: r for r in json.loads(mp.read_text())["samples"]}
    cached = {r["sample_id"]: r for r in json.loads(ip.read_text())["samples"]}
    ids = sorted(sid for sid, row in data.items() if row["eval_partition"] == "dev")
    check(len(ids) == 32 and [s["sample_id"] for s in plan["samples"]] == ids, "Not exact newdev32")
    ref = resolve(plan["warm_reference"]["directory"])
    for key, file in (("audit", "audit.json"), ("plan", "plan.json"), ("results", "results.json"), ("rows", "rows.jsonl")):
        check(digest(ref / file) == plan["warm_reference"][key + "_sha256"], "Reference binding changed")
    ref_audit = json.loads((ref / "audit.json").read_text()); ref_result = json.loads((ref / "results.json").read_text())
    check(ref_audit["status"] == "passed" and ref_audit["all_mixed_initialization_hashes_recomputed"] is True,
          "Reference lacks passing input audit")
    check(all(ref_audit["source_sha256"][key] == value for key, value in plan["warm_reference_source_sha256"].items()),
          "Warm audit source claims differ")
    origins = {(r["sample_id"], r["mode"]): r for r in ref_result["rows"]}
    lookup = {(r["sample_id"], r["mode"]): r for r in rows}
    expected = set(origins) | {(sid, mode) for sid in ids for mode in NEW}
    check(len(rows) == len(lookup) == 320 and set(lookup) == expected, "Wrong row inventory")
    raw_hashes = {}; input_hashes = {}; prior_hashes = {}
    for key, origin in origins.items():
        row = lookup[key]
        check({k: v for k, v in row.items() if k not in MARKERS} == {k: v for k, v in origin.items() if k not in MARKERS},
              "Historical metric or metadata changed")
        check(row["measurement_origin"] == "copied_from_audited_warm_reference"
              and row["generation_timing_is_current_run"] is False and row["reference_provenance"] == plan["warm_reference"],
              "Copied timing/source origin missing")
    for sid in ids:
        for mode in ["truth", *(key[1] for key in origins if key[0] == sid)]:
            relative = f"raw/{sid}__{mode}.npz"
            check(digest(out / relative) == digest(ref / relative) == ref_audit["raw_artifact_sha256"][relative], "Copied RGB/latent bytes differ")
            raw_hashes[relative] = digest(out / relative)
    encodings = json.loads((out / "prior-encodings.json").read_text()); inputs = json.loads((out / "input-files.json").read_text())
    check(encodings == result["prior_encodings"] and inputs == result["input_files"], "Input logs/results mismatch")
    enc = {r["sample_id"]: r for r in encodings}; inp = {r["sample_id"]: r for r in inputs}
    check(len(encodings) == len(inputs) == 32 and set(enc) == set(inp) == set(ids), "Input inventory incomplete")
    for arm, candidate in plan["candidates"].items():
        check(digest(resolve(candidate["path"])) == candidate["sha256"], "Candidate changed")
    torch.set_num_threads(4)
    metric, identity = load_metric(ROOT / ".deps/miniworld")
    check(identity == result["metric"] == ref_result["metric"], "Metric implementation/weights differ")
    errors = {m: 0. for m in METRICS}; audited_rows = []
    for number, sid in enumerate(ids, 1):
        source = data[sid]; cache_row = cached[sid]; record = enc[sid]
        check(source["eval_partition"] == cache_row["partition"] == "dev", "Non-dev payload requested")
        check(digest(mp.parent / source["file"]) == source["sha256"]
              and digest(ip.parent / cache_row["file"]) == cache_row["sha256"], "Original source/cache changed")
        sample = torch.load(ip.parent / cache_row["file"], map_location="cpu", weights_only=True)
        truth = read_npz(out / f"raw/{sid}__truth.npz")["truth"]
        check(np.array_equal(truth, sample["rgb"].numpy()), "Truth differs from source cache")
        input_path = out / inp[sid]["file"]
        check(digest(input_path) == inp[sid]["sha256"], "Actual input file changed")
        actual = read_npz(input_path)
        check(set(actual) == {"condition", "gaussian_noise", "initial_latent", "observed_rgb"}, "Actual input allowlist differs")
        cond, noise, seed, rgb = (actual[k] for k in ("condition", "gaussian_noise", "initial_latent", "observed_rgb"))
        check(cond.dtype == noise.dtype == seed.dtype == np.float32 and cond.shape == (1, 3, 1105, 16, 28)
              and noise.shape == (1, 48, 3, 16, 28) and seed.shape == (1, 48, 1, 16, 28), "Actual input dtype/shape differs")
        check(all(np.isfinite(v).all() for v in (cond, noise, seed)), "Nonfinite actual input")
        check(rgb.dtype == np.uint8 and np.array_equal(rgb, truth[0]) and np.array_equal(seed, sample["initial_latent"].numpy()),
              "Observed RGB/seed not independent current observation")
        hashes = {"condition_sha256": arrsha(cond), "pose_sha256": arrsha(cond[:, :, :720]),
                  "uve_sha256": arrsha(cond[:, :, 720:1104]), "validity_sha256": arrsha(cond[:, :, 1104:]),
                  "noise_sha256": arrsha(noise), "observed_seed_sha256": arrsha(seed), "observed_rgb_sha256": arrsha(rgb)}
        check(record["noise_seed"] == sample_seed(sid, 17), "Common noise seed differs")
        prior_path = out / record["prior_file"]; prior = read_npz(prior_path)["static_prior"]
        check(digest(prior_path) == record["prior_file_sha256"] == digest(out / f"priors/{sid}.npz")
              == ref_audit["prior_artifact_sha256"][f"priors/{sid}.npz"], "Prior bytes differ from audited reference")
        check(prior.dtype == np.float32 and prior.shape == noise.shape and np.isfinite(prior).all(), "Prior shape/range differs")
        error = float(np.max(np.abs(prior[:, :, :1] - seed)))
        check(error <= .02 and error == record["prior_seed_max_abs_error"] and record["encode_count_for_window"] == 1,
              "Prior seed or encode-count contract differs")
        mixed = .5 * prior + .5 * noise
        hashes.update(prior_sha256=arrsha(prior), mixed_initialization_sha256_before_seed_clamp=arrsha(mixed))
        mixed[:, :, :1] = seed; hashes["mixed_initialization_sha256_after_seed_clamp"] = arrsha(mixed)
        check(all(record[k] == value for k, value in hashes.items()), "Actual input tensor hash differs")
        check(all(origins[sid, "t0_0.5"][k] == value for k, value in hashes.items()), "Inputs differ from paired warm baseline")
        input_hashes[inp[sid]["file"]] = inp[sid]["sha256"]; prior_hashes[record["prior_file"]] = record["prior_file_sha256"]
        for mode in NEW:
            row = lookup[sid, mode]; arm = mode.split("2048")[0]
            check(row["partition"] == "dev" and all(row[k] == source[k] for k in ("route", "recording_day")), "Row cohort differs")
            check(all(row[k] == value for k, value in hashes.items()) and row["candidate_sha256"] == plan["candidates"][arm]["sha256"],
                  "Arm input/checkpoint differs")
            check(row["measurement_origin"] == "generated_in_this_image_strong_evaluation" and row["generation_timing_is_current_run"] is True,
                  "New generation origin missing")
            check(row["sampling_steps"] == 8 and row["cfg"] == 1. and row["start_noise_time"] == .5 and row["vae_dtype"] == "float32",
                  "Sampler settings differ")
            check(abs(sum(row[k] for k in ("generation_seconds", "condition_seconds", "prior_encode_seconds"))
                      - row["standalone_inference_seconds_including_prior_encode"]) < 1e-9, "Prior cost not charged per arm")
            raw = read_npz(out / row["raw_file"])
            check(digest(out / row["raw_file"]) == row["raw_sha256"] and set(raw) == {"prediction", "latents"}, "New output bytes/keys differ")
            check(raw["prediction"].dtype == np.uint8 and raw["prediction"].shape == truth.shape
                  and raw["latents"].shape == prior.shape and np.isfinite(raw["latents"]).all(), "Output dtype/shape/finite error")
            check(np.array_equal(raw["latents"][:, :, :1], seed), "Observed seed changed in generated latents")
            scores = score_prediction(metric, raw["prediction"], truth)
            check(scores["evaluated_frame_indices"] == row["evaluated_frame_indices"] == list(range(1, 9)), "Metric frames differ")
            for name in METRICS:
                err = float(np.max(np.abs(np.asarray(scores[name + "_per_frame"]) - row[name + "_per_frame"])))
                errors[name] = max(errors[name], err, abs(scores[name] - row[name]))
                check(err <= (2e-6 if name == "lpips" else 1e-10), "Recomputed metric differs: " + name)
                check(abs(scores[name] - row[name]) <= (2e-6 if name == "lpips" else 1e-10), "Recomputed mean differs")
            audited_rows.append({"sample_id": sid, "mode": mode, "route": row["route"], **scores})
            raw_hashes[row["raw_file"]] = row["raw_sha256"]
        if number % 4 == 0: print(json.dumps({"audited_windows": number, "new_rows": 2 * number, "max_metric_error": errors}), flush=True)
    routes = sorted({r["route"] for r in rows}); modes = sorted({r["mode"] for r in rows})
    check(len(routes) == 4 and all(sum(data[sid]["route"] == r for sid in ids) == 8 for r in routes), "Not four equal eight-window routes")
    recomputed = {(r["sample_id"], r["mode"]): r for r in audited_rows}
    all_rows = [recomputed.get((r["sample_id"], r["mode"]), r) for r in rows]
    means = {mode: {route: {name: float(np.mean([r[name] for r in all_rows if r["mode"] == mode and r["route"] == route]))
              for name in METRICS} for route in routes} for mode in modes}
    comparisons = {}
    for mode in modes:
        for route in routes:
            for name in METRICS:
                check(abs(means[mode][route][name] - result["per_route"][mode][route][name]) < 2e-6, "Route mean differs")
        for name in METRICS:
            check(abs(np.mean([means[mode][r][name] for r in routes]) - result["summary"][mode][name]) < 2e-6, "Equal-route mean differs")
    for mode in NEW:
        comparisons[mode] = {}
        for other in modes:
            if other == mode: continue
            comparisons[mode][other] = {}
            for name in METRICS:
                delta = np.array([means[mode][r][name] - means[other][r][name] for r in routes])
                draws = np.random.default_rng(17).integers(0, len(routes), (10000, len(routes)))
                ci = np.quantile(delta[draws].mean(1), [.025, .975]).tolist()
                saved = result["paired_differences"][mode][other][name]
                check(saved["bootstrap_replicates"] == 10000 and saved["bootstrap_seed"] == 17
                      and np.max(np.abs(np.array(ci) - saved["route_bootstrap_95pct"])) < 2e-6
                      and abs(delta.mean() - saved["route_equal_mean"]) < 2e-6, "Route bootstrap differs")
                comparisons[mode][other][name] = {"route_equal_mean": float(delta.mean()), "route_bootstrap_95pct": ci}
    weak_comparison = verify_historical_weak(out, plan, result, ids, recomputed, check)
    check(not torch.cuda.is_initialized(), "CPU metric audit initialized CUDA")
    report = {"schema": "miniworld-image-strong-development-audit-v1", "status": "passed", "checks": check.count,
        "completed_utc": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": time.monotonic() - began,
        "windows": 32, "rows": 320, "new_metric_rows_recomputed": 64, "future_frames_recomputed": 512,
        "copied_rows_exact": 256, "byte_identical_copied_rgb_files": 288, "actual_input_files_verified": 32,
        "metric_max_absolute_error": errors, "metric_recomputed_on": "cpu", "metric": identity,
        "all_mixed_initialization_hashes_recomputed": True, "same_noise_condition_prior_and_seed_as_warm": True,
        "source_sha256": {**{key: digest(out / name) for key, name in (("plan", "plan.json"), ("results", "results.json"),
             ("rows", "rows.jsonl"), ("inputs", "input-files.json"), ("prior_encodings", "prior-encodings.json"))},
             "manifest": digest(mp), "cache_index": digest(ip), "audit_code": digest(Path(__file__)),
             "audit_helpers": digest(Path(__file__).with_name("audit_miniworld_prior_bridge_evaluation.py")),
             "audit_common": digest(Path(__file__).with_name("audit_miniworld_lora_common.py")),
             "metric_runner": digest(Path(__file__).with_name("evaluate_miniworld_expanded.py")),
             "metric_implementation": digest(Path(__file__).with_name("measure_miniworld_perceptual.py"))},
        "historical_weak_comparison_verified": weak_comparison,
        "historical_weak_rows":32, "historical_weak_metrics_recomputed":False,
        "training_audit_bindings": training_bindings, "reference_binding": plan["warm_reference"], "raw_artifact_sha256": raw_hashes,
        "input_artifact_sha256": input_hashes, "prior_artifact_sha256": prior_hashes,
        "new_recomputed_rows": audited_rows, "paired_differences_recomputed": comparisons,
        "quality_gate_passed": {mode: all(comparisons[mode][baseline]["lpips"]["route_bootstrap_95pct"][1] < 0
            and comparisons[mode][baseline]["ssim"]["route_bootstrap_95pct"][0] > 0
            for baseline in ("repeat_current", "incumbent", "frozen_base")) for mode in NEW},
        "test_images_or_predictions_read": False, "gpu_used": False, "cuda_initialized": False,
        "limitations": "64 new RGB outputs scored again by the same frozen CPU LPIPS/SSIM/PSNR implementation. 256 historical metric rows are reused only after exact audited provenance and bytes checks. Actual saved CUDA inputs are checked, not regenerated on CPU. Four-route development bootstrap is not final-test success. Separate passing optimizer/RNG audits are bound to both candidate checkpoints and their source/report/log evidence. Training used the evaluation LPIPS backbone; gains are not independent perceptual-validation evidence. No GPU output replay or latency benchmarking was performed."}
    save_json(out / "audit.json", report)
    print(json.dumps({k: report[k] for k in ("status", "checks", "elapsed_seconds", "metric_max_absolute_error", "quality_gate_passed")}), flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--out", required=True, type=Path)
    audit(p.parse_args().out)
