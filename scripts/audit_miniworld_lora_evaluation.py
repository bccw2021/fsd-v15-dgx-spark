"""CPU audit of completed new-development LoRA artifacts; test images stay sealed."""
from __future__ import annotations
import argparse
import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time
import numpy as np
import torch
from audit_miniworld_lora_common import (ROOT, Checks, digest, resolve, code_hashes,
    training_ancestry, lora_contract, paired_rows, route_statistics)
from audit_miniworld_matched_evaluation import ObservationOnly, condition_for_motion


def audit(run, out, bootstrap_draws=10000):
    started = time.monotonic(); check = Checks(); run, out = resolve(run), resolve(out)
    tp = run / "experiment-plan.json"; config = json.loads(tp.read_text())["config"]
    pp, rp, lp = out / "plan.json", out / "results.json", out / "rows.jsonl"
    plan, results = json.loads(pp.read_text()), json.loads(rp.read_text())
    rows = [json.loads(line) for line in lp.read_text().splitlines() if line.strip()]
    check(results["plan"] == plan and results["rows"] == rows, "Evaluation plan/results/log differ")
    check(results["selection_is_final_test_authorization"] is False, "Development used as final-test authorization")
    check(plan["metric_frames"] == list(range(1, 9)) and plan["seed"] == 17 and plan["sampling_steps"] == 8 and plan["cfg"] == 1., "Changed metric/sampler contract")
    code_hashes(plan["code_sha256"], check); code_hashes(config["code_sha256"], check)
    data_run = resolve(config["data_run"]); mp, ip = data_run / "data/manifest.json", data_run / "cache/index.json"
    contract_path = data_run / "optimization-contract.json"; contract = json.loads(contract_path.read_text())
    check(bootstrap_draws == contract["quality_gate"]["bootstrap_replicates"] and contract["quality_gate"]["bootstrap_seed"] == 17,
          "Bootstrap differs from frozen optimization contract")
    check(digest(mp) == config["manifest_sha256"] == plan["manifest_sha256"], "Manifest identity differs")
    check(digest(ip) == config["cache_index_sha256"] == plan["cache_index_sha256"], "Cache-index identity differs")
    manifest, index = json.loads(mp.read_text()), json.loads(ip.read_text())
    data = {r["sample_id"]: r for r in manifest["samples"]}; cache = {r["sample_id"]: r for r in index["samples"]}
    dev_ids = sorted(sid for sid, row in data.items() if row["eval_partition"] == "dev")
    held_days = {r["recording_day"] for r in data.values() if r["eval_partition"] != "train"}
    check(len(dev_ids) == len(plan["samples"]) and [r["sample_id"] for r in plan["samples"]] == dev_ids, "Evaluation inventory differs from complete newdev")
    for row in plan["samples"]:
        source = data[row["sample_id"]]
        check(row["partition"] == "dev" and all(row[k] == source[k] for k in ("route", "recording_day")), "Planned sample outside newdev")
    check(digest(ROOT / "weights/miniworld/MiniWorld_0_5b_re10k.pt") == config["base_sha256"], "Frozen base changed")
    check(digest(ROOT / "weights/miniworld/Wan2.2_VAE.pth") == index["identity"]["vae_sha256"], "Causal VAE weights changed")
    history = {}
    for candidate in plan["checkpoints"]:
        path = resolve(candidate["path"]); check(digest(path) == candidate["sha256"], "Candidate bytes changed")
        state = torch.load(path, map_location="cpu", weights_only=True)
        check(state["config"] == config and state["step"] == candidate["step"] and state["plan_sha256"] == digest(tp), "Candidate training binding differs")
        check(state["lora_configuration"] == state["lora"]["_extra_state"] == candidate["lora_configuration"] == lora_contract(config), "Candidate LoRA contract differs")
        ancestry = training_ancestry(path, config["base_sha256"], held_days, check)
        check(ancestry["training_recording_days"] == candidate["training_provenance"]["training_recording_days"], "Candidate ancestry claim differs")
        history[str(candidate["step"])] = ancestry
    incumbent = plan["incumbent"]["checkpoint"]
    check(digest(resolve(incumbent["path"])) == incumbent["sha256"], "Incumbent bytes changed")
    incumbent_history = training_ancestry(incumbent["path"], config["base_sha256"], held_days, check)
    check(incumbent_history["training_recording_days"] == plan["incumbent"]["training_recording_days"], "Incumbent ancestry claim differs")
    training_audit_path = run / f"training-audit-0-{max(c['step'] for c in plan['checkpoints'])}.json"
    training_audit = json.loads(training_audit_path.read_text())
    check(training_audit["status"] == "passed" and training_audit["source_sha256"]["plan"] == digest(tp), "Matching successful training audit required")
    audited_checkpoints = {r["step"]: r["sha256"] for r in training_audit["checkpoints"]}
    check(all(audited_checkpoints[c["step"]] == c["sha256"] for c in plan["checkpoints"]), "Candidate not covered by training audit")
    metric = results["metric"]
    check(metric["name"] == "LPIPS-SqueezeNet" and metric["package_version"] == "0.1.4", "Wrong LPIPS contract")
    for name in ("trunk_weights", "linear_weights"):
        check(digest(resolve(metric[name]["path"])) == metric[name]["sha256"], "Metric weights changed")
    metric_root = resolve(metric["linear_weights"]["path"]).parents[2]
    for name, checksum in metric["package_code_sha256"].items():
        check(digest(metric_root / name) == checksum, "LPIPS package code changed")
    candidates = [f"lora{c['step']}_scale{scale}" for c in plan["checkpoints"] for scale in plan["scales"]]
    baselines = ["repeat_current", "incumbent", "frozen_base"]; modes = baselines + candidates
    lookup = paired_rows(rows, dev_ids, modes, check)
    expected_order = [(sid, mode) for sid in dev_ids for mode in baselines] + [(sid, mode) for mode in candidates for sid in dev_ids]
    check([(r["sample_id"], r["mode"]) for r in rows] == expected_order, "Baselines were not completed before candidates")
    raw_lookup = {(r["sample_id"], r["mode"]): r for r in results["raw_files"]}
    check(len(raw_lookup) == len(results["raw_files"]) == len(rows) and set(raw_lookup) == set(lookup), "Raw artifact inventory differs")
    expected_files = {f"{sid}__{mode}.npz" for sid in dev_ids for mode in ["truth", *modes]}
    check({p.name for p in (out / "raw").glob("*.npz")} == expected_files, "Raw frame/latent files incomplete or extra")
    errors = []; raw_hashes = {}; reads = set(); distinct_latents = {}
    for sid in dev_ids:
        source = data[sid]; cp = ip.parent / cache[sid]["file"]; raw = mp.parent / source["file"]
        check(cache[sid]["partition"] == "dev" and digest(cp) == cache[sid]["sha256"] and digest(raw) == source["sha256"], "Newdev source/cache bytes changed")
        sample = torch.load(cp, map_location="cpu", weights_only=True)
        with np.load(raw, allow_pickle=False) as original, np.load(out / "raw" / f"{sid}__truth.npz", allow_pickle=False) as saved:
            truth = saved["truth"].copy()
            check(saved.files == ["truth"] and np.array_equal(truth, original["rgb"]) and np.array_equal(truth, sample["rgb"].numpy()), "Saved truth differs from source/cache")
            for key in ("history_timestamp_s", "history_speed_timestamp_s", "history_speed_mps"):
                check(np.array_equal(sample[key].numpy(), original[key]), "Observed cache/source times or CAN differ")
        truth_path = out / "raw" / f"{sid}__truth.npz"; raw_hashes[str(truth_path.relative_to(out))] = digest(truth_path)
        observation = ObservationOnly(sample)
        for scale in plan["scales"]:
            condition, _ = condition_for_motion(observation, rollout_frames=3, units_per_meter=scale, device="cpu")
            check(tuple(condition.shape) == (1, 3, 1105, 16, 28) and bool(torch.isfinite(condition).all()), "Invalid observed-only conditioning")
        condition, _ = condition_for_motion(observation, rollout_frames=3, units_per_meter=0., feature_mode="none", device="cpu")
        check(tuple(condition.shape) == (1, 3, 720, 16, 28), "Frozen baseline does not bypass UVE")
        reads.update(observation.reads); latent_hashes = {}
        for mode in modes:
            row = lookup[sid, mode]; item = raw_lookup[sid, mode]; file = out / row["raw_file"]
            check(row["partition"] == "dev" and all(row[k] == source[k] for k in ("route", "recording_day")), "Evaluation sample identity mismatch")
            check(item["file"] == row["raw_file"] and digest(file) == item["sha256"] == row["raw_sha256"], "Saved prediction/latent digest differs")
            raw_hashes[row["raw_file"]] = row["raw_sha256"]
            with np.load(file, allow_pickle=False) as saved:
                check(set(saved.files) == ({"prediction"} if mode == "repeat_current" else {"prediction", "latents"}), "Saved artifact keys differ")
                pred = saved["prediction"]
                check(pred.dtype == truth.dtype == np.uint8 and pred.shape == truth.shape == (9, 256, 448, 3), "Invalid RGB dimensions/dtype")
                if mode == "repeat_current":
                    check(np.array_equal(pred, np.repeat(truth[:1], 9, axis=0)), "Repetition baseline differs from observed seed")
                else:
                    z = saved["latents"]
                    check(z.shape == (1, 48, 3, 16, 28) and z.dtype == np.float32 and np.isfinite(z).all(), "Invalid saved generated latents")
                    check(np.array_equal(z[:, :, :1], sample["initial_latent"].float().numpy()), "Generated latent seed differs from observed-only seed")
                    import hashlib
                    latent_hashes[mode] = hashlib.sha256(z.tobytes()).hexdigest()
                check(row["evaluated_frame_indices"] == list(range(1, 9)), "Observed seed scored as a future frame")
                delta = (pred[1:].astype(np.float32)/255.).astype(np.float64) - (truth[1:].astype(np.float32)/255.).astype(np.float64)
                psnr = 10 * np.log10(1 / np.maximum(np.mean(delta * delta, axis=(1, 2, 3)), 1e-12))
                error = float(np.max(np.abs(psnr - row["psnr_db_per_frame"]))); errors.append(error)
                check(error < 1e-10 and abs(float(psnr.mean()) - row["psnr_db"]) < 1e-10, "Independent future PSNR differs")
            for metric_name in ("psnr_db", "lpips", "ssim"):
                values = row[metric_name + "_per_frame"]
                check(len(values) == 8 and np.isfinite(values).all() and abs(float(np.mean(values))-row[metric_name]) < 1e-12, "Metric per-frame/mean inconsistent")
            check(row["lpips"] >= 0 and -1 <= row["ssim"] <= 1, "Metric outside mathematical range")
            if mode != "repeat_current":
                check(re.fullmatch(r"[0-9a-f]{64}", row["noise_sha256"]) is not None, "Invalid noise digest")
                meta = row["condition_metadata"]
                check(meta["speed_timestamp_s"] <= meta["cutoff_timestamp_s"] and 0 <= meta["speed_age_s"] <= .1 + 1e-6, "Future/stale CAN condition")
                check(meta["query_offsets_s"] == [i/10 for i in range(9)] and meta["speed_mps"] == float(sample["history_speed_mps"][-1]), "Future query times or past speed changed")
                scale = 0. if mode == "frozen_base" else .01 if mode == "incumbent" else float(mode.split("_scale")[1])
                check(meta["units_per_meter"] == scale and meta["feature_mode"] == ("none" if mode == "frozen_base" else "correct"), "Condition scale/UVE contract differs")
        distinct_latents[sid] = len(set(latent_hashes.values()))
    statistics = route_statistics(rows, candidates, draws=bootstrap_draws, seed=17)
    quality_gate = {candidate: all(value["lpips"]["route_bootstrap_95pct"][1] < 0 and value["ssim"]["route_bootstrap_95pct"][0] > 0
                                  for value in comparisons.values())
                    for candidate, comparisons in statistics["comparisons"].items()}
    day_means = {mode: {day: {metric_name: float(np.mean([row[metric_name] for row in rows if row["mode"] == mode and row["recording_day"] == day]))
                             for metric_name in ("lpips", "ssim", "psnr_db")}
                       for day in sorted({data[sid]["recording_day"] for sid in dev_ids})} for mode in modes}
    timing = {mode: {"mean_seconds": float(np.mean([r["generation_seconds"] for r in rows if r["mode"] == mode])),
                     "p95_seconds": float(np.percentile([r["generation_seconds"] for r in rows if r["mode"] == mode], 95)),
                     "all_windows_below_0_8s": all(r["generation_seconds"] < .8 for r in rows if r["mode"] == mode)}
              for mode in modes if mode != "repeat_current"}
    for mode in modes:
        for metric_name in ("psnr_db", "lpips", "ssim"):
            check(abs(statistics["summary"][mode][metric_name] - results["summary"][mode][metric_name]) < 1e-12, "Equal-route summary differs")
    chosen = min(candidates, key=lambda name: (statistics["summary"][name]["lpips"], int(name.split("_scale")[0][4:]), float(name.split("_scale")[1])))
    check(chosen == results["selected_by_dev_lpips"] and results["selected"] == results["summary"][chosen], "Development selection rule mismatch")
    direct_reads = {}
    for filename in ("scripts/diagnose_miniworld_quality.py", "scripts/evaluate_miniworld_motion.py"):
        tree = ast.parse((ROOT / filename).read_text())
        funcs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "generate"]
        fields = {n.slice.value for fn in funcs for n in ast.walk(fn) if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id == "sample" and isinstance(n.slice, ast.Constant)}
        check(fields <= {"initial_latent", "sample_id"}, "Generator directly reads future labels")
        direct_reads[filename] = sorted(fields)
    return {"schema": "miniworld-lora-development-audit-v1", "status": "passed", "checks": check.count,
            "created_utc": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": time.monotonic()-started,
            "device": "cpu", "GPU_generation_rerun": False, "test_images_or_predictions_read": False,
            "command": " ".join([sys.executable, *sys.argv]), "rows": len(rows), "windows": len(dev_ids), "modes": modes,
            "generated_arms_per_window": len(modes)-1, "all_generated_arms_share_noise": True,
            "baselines_completed_before_LoRA_installation_schedule": True, "saved_frame_and_latent_files": len(expected_files),
            "independent_PSNR_max_abs_error": max(errors), "selected_candidate": chosen,
            **statistics, "unique_generated_latent_artifacts_per_window": distinct_latents,
            "development_quality_gate_only": quality_gate, "recording_day_means": day_means,
            "generation_timing": timing, "timing_scope": plan["timing_scope"],
            "causality": {"observation_only_mapping": "passed for every newdev sample", "condition_fields_read": sorted(reads), "direct_generator_fields": direct_reads},
            "training_ancestries": history, "incumbent_ancestry": incumbent_history,
            "source_sha256": {"plan": digest(pp), "results": digest(rp), "rows": digest(lp), "training_plan": digest(tp),
                "training_audit": digest(training_audit_path), "optimization_contract": digest(contract_path), "manifest": digest(mp), "cache_index": digest(ip), "audit_code": digest(__file__),
                "audit_common": digest(ROOT / "scripts/audit_miniworld_lora_common.py"),
                "observation_guard": digest(ROOT / "scripts/audit_miniworld_matched_evaluation.py")}, "raw_artifact_sha256": raw_hashes,
            "limitations": "PSNR independently recomputed on every future frame. LPIPS/SSIM network/filter inference not repeated: all saved per-frame values/means, metric weights/code, raw inputs and outputs are bound and checked. GPU noise tensors not regenerated; recorded common-noise digests and source seed policy verified. Four-route development tuning and bootstrap are not independent test success."}


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path); parser.add_argument("--bootstrap-draws", type=int, default=10000)
    args = parser.parse_args(); torch.set_num_threads(2)
    if args.bootstrap_draws < 1000: parser.error("At least 1000 route bootstrap draws required")
    out = args.out or args.run / "dev-evaluation"; result = audit(args.run, out, args.bootstrap_draws)
    (resolve(out) / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("status", "checks", "rows", "windows", "selected_candidate", "independent_PSNR_max_abs_error", "elapsed_seconds")}), flush=True)


if __name__ == "__main__": main()
