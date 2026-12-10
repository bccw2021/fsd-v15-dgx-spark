"""CPU-only audit of the already completed matched-pilot development output."""
from __future__ import annotations
import argparse
import ast
from collections import defaultdict
from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "source/MiniWorld"))
from audit_miniworld_matched_training import digest, resolve_recorded
from miniworld_motion_condition import condition_for_motion


class ObservationOnly(Mapping):
    fields = {"initial_latent", "intrinsic", "history_timestamp_s", "history_speed_timestamp_s",
              "history_speed_mps", "cutoff_timestamp_s", "uve_features", "sample_id"}
    def __init__(self, sample):
        self.sample, self.reads = sample, set()
    def __getitem__(self, key):
        if key not in self.fields:
            raise AssertionError(f"Condition attempted non-observed input: {key}")
        self.reads.add(key)
        return self.sample[key]
    def __iter__(self):
        return iter(self.fields)
    def __len__(self):
        return len(self.fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/miniworld-optimize-20261207/matched-pilot")
    args = parser.parse_args()
    torch.set_num_threads(2)
    started = time.monotonic()
    out = args.run / "dev-evaluation"
    plan_path, results_path = out / "plan.json", out / "results.json"
    plan, results = json.loads(plan_path.read_text()), json.loads(results_path.read_text())
    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines() if line.strip()]
    checks = 0
    def require(condition, message):
        nonlocal checks
        if not condition:
            raise AssertionError(message)
        checks += 1
    old = ROOT / "runs/miniworld-motion-20261207"
    manifest_path, index_path = old / "data/manifest.json", old / "cache/index.json"
    require(digest(manifest_path) == plan["manifest_sha256"], "Source manifest changed")
    require(digest(index_path) == plan["cache_index_sha256"], "Source cache index changed")
    manifest, index = json.loads(manifest_path.read_text()), json.loads(index_path.read_text())
    data = {r["sample_id"]: r for r in manifest["samples"]}
    cache = {r["sample_id"]: r for r in index["samples"]}
    require(results["plan"] == plan and results["rows"] == rows, "Plan/log/results mismatch")
    require(results["selection_is_final_test_authorization"] is False, "Development incorrectly authorizes final test")
    require(plan["metric_frames"] == list(range(1, 9)), "Observed frame included in metrics")
    require(plan["sampling_steps"] == 8 and plan["cfg"] == 1 and plan["seed"] == 17, "Sampler contract differs")
    old_selection = json.loads((old / "selection.json").read_text())
    old_scale = json.loads((old / "scale-selection.json").read_text())
    source_hashes = {**old_selection["provenance"]["source_sha256"], **plan["code_sha256"]}
    for name, checksum in source_hashes.items():
        require(digest(ROOT / name) == checksum, f"Source changed: {name}")
    for candidate in plan["checkpoints"]:
        path = resolve_recorded(candidate["path"])
        require(digest(path) == candidate["sha256"], "Candidate checkpoint changed")
        state = torch.load(path, map_location="cpu", weights_only=True)
        require(state["plan_sha256"] == digest(args.run / "experiment-plan.json"), "Training plan hash differs")
        require(state["step"] == candidate["step"], "Candidate step mismatch")
    incumbent = next(r for r in old_selection["candidates"] if r["step"] == 1000)
    require(digest(resolve_recorded(incumbent["path"])) == incumbent["sha256"], "Incumbent checkpoint changed")
    require(digest(ROOT / "weights/miniworld/MiniWorld_0_5b_re10k.pt") == old_selection["provenance"]["base_sha256"], "Frozen base changed")
    require(digest(ROOT / "weights/miniworld/Wan2.2_VAE.pth") == old_selection["provenance"]["vae_sha256"], "VAE changed")
    metric = results["metric"]
    for name in ("trunk_weights", "linear_weights"):
        require(digest(resolve_recorded(metric[name]["path"])) == metric[name]["sha256"], "Metric weights changed")
    metric_root = resolve_recorded(metric["linear_weights"]["path"]).parents[2]
    for name, checksum in metric["package_code_sha256"].items():
        require(digest(metric_root / name) == checksum, "Metric package code changed")
    require(metric["name"] == "LPIPS-SqueezeNet" and metric["package_version"] == "0.1.4", "Wrong LPIPS contract")
    modes = {"repeat_current", "incumbent", "frozen_base"} | {
        f"matched{step}_scale{scale}" for step in (250, 500, 1000) for scale in (.01, 0.)}
    dev_ids = {sid for sid, row in data.items() if row["eval_partition"] == "dev"}
    require(len(rows) == 144 and len(dev_ids) == 16, "Unexpected rows/dev count")
    require({r["sample_id"] for r in plan["samples"]} == dev_ids, "Plan dev identities differ")
    lookup = {(r["sample_id"], r["mode"]): r for r in rows}
    require(len(lookup) == 144 and set(lookup) == {(sid, mode) for sid in dev_ids for mode in modes}, "Missing or duplicate arms")
    require({p.name for p in out.glob("*-frames.npz")} == {f"{sid}-frames.npz" for sid in dev_ids}, "Saved video coverage differs")
    errors, frame_hashes, condition_reads = [], {}, set()
    for sid in sorted(dev_ids):
        source = data[sid]
        require(source["recording_day"] not in {r["recording_day"] for r in data.values() if r["eval_partition"] == "train"}, "Dev training-day leak")
        raw_path, cache_path = old / "data" / source["file"], old / "cache" / cache[sid]["file"]
        require(digest(raw_path) == source["sha256"] and digest(cache_path) == cache[sid]["sha256"], "Dev input bytes changed")
        saved_path = out / f"{sid}-frames.npz"
        frame_hashes[saved_path.name] = digest(saved_path)
        sample = torch.load(cache_path, map_location="cpu", weights_only=True)
        with np.load(raw_path, allow_pickle=False) as raw, np.load(saved_path, allow_pickle=False) as saved:
            require(set(saved.files) == modes | {"truth"}, "Saved frame keys differ")
            truth = saved["truth"]
            require(np.array_equal(truth, raw["rgb"]), "Truth differs from raw source")
            require(np.array_equal(truth, sample["rgb"].numpy()), "Truth differs from cache")
            require(np.array_equal(saved["repeat_current"], np.repeat(truth[:1], 9, axis=0)), "Repetition baseline wrong")
            for field in ("history_timestamp_s", "history_speed_timestamp_s", "history_speed_mps"):
                sample[field] = torch.from_numpy(raw[field].copy())
            observation = ObservationOnly(sample)
            for scale in (0., .01):
                condition, metadata = condition_for_motion(observation, rollout_frames=3, units_per_meter=scale, device="cpu")
                require(tuple(condition.shape) == (1, 3, 1105, 16, 28) and bool(torch.isfinite(condition).all()), "Invalid observed-only condition")
                require(metadata["query_offsets_s"] == [i / 10 for i in range(9)], "Future query times not configured")
            condition_reads.update(observation.reads)
            noise = {lookup[sid, mode]["noise_sha256"] for mode in modes - {"repeat_current"}}
            require(len(noise) == 1, "Noise not paired across eight generation arms")
            for mode in modes:
                row, pred = lookup[sid, mode], saved[mode]
                require(row["partition"] == "dev" and row["route"] == source["route"] and row["recording_day"] == source["recording_day"], "Row identity mismatch")
                require(pred.dtype == np.uint8 and pred.shape == truth.shape == (9, 256, 448, 3), "Saved RGB shape/range differs")
                require(row["evaluated_frame_indices"] == list(range(1, 9)), "Metric frame range differs")
                # Reconstruct the published FP32 [0,1] conversion, then perform independent float64 MSE reduction.
                a, b = pred[1:].astype(np.float32) / 255., truth[1:].astype(np.float32) / 255.
                delta = a.astype(np.float64) - b.astype(np.float64)
                mse = np.sum(delta * delta, axis=(1, 2, 3)) / (256 * 448 * 3)
                psnr = 10 * np.log10(1 / np.maximum(mse, 1e-12))
                error = float(np.max(np.abs(psnr - row["psnr_db_per_frame"])))
                errors.append(error)
                require(error < 1e-10 and abs(float(psnr.mean()) - row["psnr_db"]) < 1e-10, "Independent PSNR recomputation differs")
                for name in ("psnr_db", "lpips", "ssim"):
                    values = row[name + "_per_frame"]
                    require(len(values) == 8 and np.isfinite(values).all(), "Invalid per-frame metrics")
                    require(abs(float(np.mean(values)) - row[name]) < 1e-12, "Window metric mean differs")
                if mode != "repeat_current":
                    metadata = row["condition_metadata"]
                    require(metadata["speed_timestamp_s"] <= metadata["cutoff_timestamp_s"] and 0 <= metadata["speed_age_s"] <= .1, "Future/stale CAN used")
                    require(metadata["query_offsets_s"] == [i / 10 for i in range(9)], "Observed future timestamps used")
                    require(metadata["speed_mps"] == float(sample["history_speed_mps"][-1]), "Condition speed differs from observation")
    route_means, summary = {}, {}
    for mode in sorted(modes):
        groups = defaultdict(list)
        for row in rows:
            if row["mode"] == mode:
                groups[row["route"]].append(row)
        require(len(groups) == 4 and all(len(values) == 4 for values in groups.values()), "Route coverage differs")
        route_means[mode] = {route: {name: float(np.mean([r[name] for r in values])) for name in ("psnr_db", "lpips", "ssim")}
                             for route, values in sorted(groups.items())}
        summary[mode] = {name: float(np.mean([value[name] for value in route_means[mode].values()])) for name in ("psnr_db", "lpips", "ssim")}
        for name in summary[mode]:
            require(abs(summary[mode][name] - results["summary"][mode][name]) < 1e-12, "Equal-route summary differs")
    chosen = min((mode for mode in modes if mode.startswith("matched")), key=lambda mode: (summary[mode]["lpips"], mode))
    require(chosen == results["selected_by_dev_lpips"] == "matched1000_scale0.01", "Development selection is not the minimum candidate LPIPS")
    require(results["selected"] == results["summary"][chosen], "Selected score mismatch")
    references = {"incumbent": {r["sample_id"]: r for r in incumbent["rows"]},
                  "frozen_base": {r["sample_id"]: r for r in next(r for r in old_scale["candidates"] if r["scale"] == 0.)["rows"]}}
    for mode, reference in references.items():
        for sid in dev_ids:
            for key in ("psnr_db", "lpips", "ssim", "psnr_db_per_frame", "lpips_per_frame", "ssim_per_frame", "noise_sha256"):
                require(lookup[sid, mode][key] == reference[sid][key], f"Prior baseline not exactly reproduced: {mode}/{sid}/{key}")
    # The GPU generation functions may read only the observed seed and identity directly.
    direct_reads = {}
    for filename, function in (("scripts/diagnose_miniworld_quality.py", "generate"), ("scripts/evaluate_miniworld_motion.py", "generate")):
        tree = ast.parse((ROOT / filename).read_text())
        nodes = [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function]
        fields = {node.slice.value for fn in nodes for node in ast.walk(fn) if isinstance(node, ast.Subscript)
                  and isinstance(node.value, ast.Name) and node.value.id == "sample" and isinstance(node.slice, ast.Constant)}
        require(fields <= {"initial_latent", "sample_id"}, "Generator directly reads a future target")
        direct_reads[filename] = sorted(fields)
    audit = {"schema": "matched-pilot-development-audit-v1", "status": "passed", "checks": checks,
             "created_utc": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": time.monotonic() - started,
             "device": "cpu", "GPU_generation_rerun": False, "new_test_inputs_or_results_read": False,
             "rows": 144, "windows": 16, "modes": sorted(modes), "generation_arms_per_window": 8,
             "paired_noise_all_windows": True, "saved_frames_files": 16, "evaluated_frame_indices": list(range(1, 9)),
             "independent_PSNR_max_abs_error": max(errors), "route_means": route_means, "summary": summary,
             "selected_candidate": chosen, "baseline_reproduction": "All 16 incumbent and 16 frozen-base windows exactly match old per-frame/mean PSNR, LPIPS, SSIM and noise hashes",
             "causality": {"condition_mapping_observed_only": "passed on every dev sample at both scales",
                           "condition_fields_read": sorted(condition_reads), "direct_generator_fields": direct_reads,
                           "source_review": "generate supplies only initial_latent, observed-only condition, deterministic Gaussian noise and configured rollout length to sample_sequential; future RGB is used by score_prediction/saved truth only; training teacher labels are not used by either generation function"},
             "metric_scope": "Future frames1..8 only; uint8 RGB -> FP32 [0,1]; PSNR float64 MSE, LPIPS-SqueezeNet0.1.4 normalized to [-1,1], SSIM Gaussian11 sigma1.5 population covariance RGB mean crop5; 4 equal-weight routes",
             "limitation": "LPIPS/SSIM were not rerun through their metric network/filter; saved per-frame values, averages, metric weight/code identities and prior-baseline exact reproduction were verified. Development tuning is not independent test success.",
             "source_sha256": {"plan": digest(plan_path), "results": digest(results_path), "rows": digest(out / "rows.jsonl"),
                               "old_selection": digest(old / "selection.json"), "old_scale_selection": digest(old / "scale-selection.json"),
                               "audit_code": digest(__file__)}, "frame_artifact_sha256": frame_hashes}
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({key: audit[key] for key in ("status", "checks", "rows", "windows", "generation_arms_per_window", "independent_PSNR_max_abs_error", "selected_candidate", "elapsed_seconds")}), flush=True)


if __name__ == "__main__":
    main()
