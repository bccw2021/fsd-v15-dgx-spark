"""Create a fresh held-out road-video set for causal motion conditioning.

The old train/dev inputs and frozen features are reused byte-for-byte. Every
previous test date is retired. New test selection uses fixed metadata hashes
and unchanged data-quality checks, never model outputs or metrics. Only past
CAN measurements enter the motion-input sidecar; query times are prescribed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
from types import SimpleNamespace
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_comma_pilot import digest, rank, save_json, select_segments
from prepare_miniworld_expanded import prepare_route, recording_day

QUERY_FRAME_DT_S = [index / 10 for index in range(9)]
INPUT_FIELDS = ("history_speed_mps", "history_speed_timestamp_s", "history_timestamp_s", "cutoff_timestamp_s")


def new_test_candidates(entries, prior, seed=17):
    """Order unused validation days/routes/segments without model information."""
    retired_days = {s["recording_day"] for s in prior["samples"]}
    # Also retire dates already screened and rejected in the previous study.
    retired_days.update(r["recording_day"] for r in prior["route_selection"])
    retired_days.update(r["recording_day"] for r in prior.get("completion", {}).get("rejected_routes", []))
    retired_days.update(prior["prior_pilot"]["validation_days_excluded_from_test"])
    routes = defaultdict(list)
    for entry in entries:
        day = recording_day(entry["route"])
        if prior["route_split"][entry["route"]] == "val" and day not in retired_days:
            routes[entry["route"]].append(entry)
    days = sorted({recording_day(r) for r in routes}, key=lambda d: rank("miniworld-motion-test-day:" + d, seed))
    ordered = []
    for day in days:
        day_routes = []
        for route in sorted((r for r in routes if recording_day(r) == day), key=lambda r: rank(r, seed)):
            day_routes.append({"route": route, "recording_day": day, "split": "val", "eval_partition": "test",
                               "candidate_segments": sorted(routes[route], key=lambda e: rank(e["folder"], seed))})
        ordered.append({"recording_day": day, "routes": day_routes})
    return ordered, sorted(retired_days)


def causal_motion_record(sample_id, arrays):
    """Extract only measured history; no future frame times or pose access."""
    speed = np.asarray(arrays["history_speed_mps"], dtype=np.float64)
    speed_times = np.asarray(arrays["history_speed_timestamp_s"], dtype=np.float64)
    history_times = np.asarray(arrays["history_timestamp_s"], dtype=np.float64)
    cutoff = float(arrays["cutoff_timestamp_s"])
    if any(x.shape != (4,) for x in (speed, speed_times, history_times)):
        raise ValueError("Motion inputs require exactly four measured history frames")
    if not all(np.isfinite(x).all() for x in (speed, speed_times, history_times)) or not np.isfinite(cutoff):
        raise ValueError("Nonfinite measured motion input")
    if np.any((speed < 0) | (speed > 70)) or np.any(np.diff(history_times) <= 0):
        raise ValueError("Invalid measured speed/history times")
    if np.any(history_times > cutoff) or history_times[-1] != cutoff:
        raise ValueError("Observed history does not end at prediction cutoff")
    if np.any(speed_times > history_times) or np.any(history_times - speed_times > .1):
        raise ValueError("CAN speed must be no more than 0.1s old and never from the future")
    return {"sample_id": sample_id, "history_speed_mps": speed.tolist(),
            "history_speed_timestamp_s": speed_times.tolist(), "history_timestamp_s": history_times.tolist(),
            "cutoff_timestamp_s": cutoff, "query_frame_dt_s": list(QUERY_FRAME_DT_S)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/miniworld-motion-20261207")
    parser.add_argument("--source-run", type=Path, default=ROOT / "runs/miniworld-expanded-20261207")
    parser.add_argument("--test-days", type=int, default=8)
    parser.add_argument("--windows-per-test-day", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.seed != 17 or args.test_days != 8 or args.windows_per_test_day != 4:
        parser.error("This data-selection request fixes seed17, a target of eight new days and four windows per day")
    data, reused_cache = args.run / "data", args.run / "cache-reused"
    if data.exists() or reused_cache.exists():
        raise FileExistsError("New data/cache-reused directories are required; never overwrite an experiment")
    started = time.monotonic()
    source_manifest_path = args.source_run / "data-complete/manifest.json"
    source_cache_path = args.source_run / "cache/index.json"
    source_manifest_hash, source_cache_hash = digest(source_manifest_path), digest(source_cache_path)
    prior = json.loads(source_manifest_path.read_text())
    old_cache = json.loads(source_cache_path.read_text())
    if prior["status"] != "complete" or old_cache["manifest_sha256"] != source_manifest_hash:
        raise ValueError("Source preparation/cache is not complete and matched")
    if prior["seed"] != args.seed or prior["snapshot_revision"] != args.snapshot.name:
        raise ValueError("Original seed/snapshot mismatch")
    entries, route_split = select_segments(args.snapshot, 1, 1, args.seed, all_segments=True)
    if route_split != prior["route_split"]:
        raise ValueError("Original train/val assignment changed")
    candidates, retired_days = new_test_candidates(entries, prior, args.seed)
    retained = [deepcopy(s) for s in prior["samples"] if s["eval_partition"] in ("train", "dev")]
    if Counter(s["eval_partition"] for s in retained) != {"train": 192, "dev": 16}:
        raise ValueError("Expected the unchanged 192-train/16-dev source inventory")
    retained_ids = {s["sample_id"] for s in retained}
    retained_routes = {s["route"] for s in retained}
    cache_lookup = {s["sample_id"]: s for s in old_cache["samples"]}
    if len(cache_lookup) != len(old_cache["samples"]) or not retained_ids <= set(cache_lookup):
        raise ValueError("Source cache identity/coverage mismatch")
    args.run.mkdir(parents=True, exist_ok=True)
    (data / "samples").mkdir(parents=True)
    (data / "provenance").mkdir()
    reused_cache.mkdir()
    shutil.copyfile(source_manifest_path, data / "provenance/source-manifest.json")
    shutil.copyfile(source_cache_path, data / "provenance/source-cache-index.json")
    selection = {"created_utc": datetime.now(timezone.utc).isoformat(), "seed": args.seed,
                 "target_test_days": args.test_days, "windows_per_test_day": args.windows_per_test_day,
                 "candidate_days_before_quality_checks": len(candidates), "retired_dates": retired_days,
                 "source_manifest_sha256": source_manifest_hash,
                 "rule": "Retire every prior actual or screened train/dev/test day and original pilot validation day; retain original val assignment. Sort unused dates by SHA256('17:miniworld-motion-test-day:'+date), routes by SHA256('17:'+route), segments by SHA256('17:'+folder). Take the first route/segment meeting unchanged temporal and file-integrity checks per date. Model outputs and metrics are never consulted.",
                 "candidate_order": candidates}
    save_json(data / "test-selection.json", selection)
    print(json.dumps({"candidate_new_test_days": len(candidates), "target_days": args.test_days,
                      "dates_in_fixed_order": [c["recording_day"] for c in candidates]}), flush=True)
    contract = deepcopy(prior["contract"])
    contract.update(motion_input="past measured CAN speed only; no optimized pose or future observation",
                    query_frame_dt_s=list(QUERY_FRAME_DT_S),
                    query_time_source="prescribed 10Hz rollout times, independent of future timestamp labels",
                    old_test_policy="All previously used test dates retired; source test samples/cache are not copied")
    manifest = {"schema": "miniworld-motion-single-camera-v1", "status": "preparing",
                "created_utc": datetime.now(timezone.utc).isoformat(), "command": shlex.join([sys.executable, *sys.argv]),
                "snapshot": str(args.snapshot), "snapshot_revision": args.snapshot.name, "seed": args.seed,
                "route_split": route_split, "contract": contract, "camera_profile": deepcopy(prior["camera_profile"]),
                "source_preparation": {"manifest": str(source_manifest_path), "manifest_sha256": source_manifest_hash,
                                       "cache_index": str(source_cache_path), "cache_index_sha256": source_cache_hash,
                                       "reuse": "192 train and 16 dev NPZ/cache files verified then hard linked; source files immutable"},
                "test_selection": {"file": "test-selection.json", "sha256": digest(data / "test-selection.json"),
                                   "retired_dates": retired_days, "model_results_used": False},
                "route_selection": [deepcopy(r) for r in prior["route_selection"] if r["route"] in retained_routes],
                "selected_segments": [deepcopy(s) for s in prior["selected_segments"] if s["route"] in retained_routes],
                "segments": [deepcopy(s) for s in prior["segments"] if s["route"] in retained_routes],
                "samples": retained, "rejected_segments": [], "rejected_routes": [], "rejected_days": [],
                "environment": {"device": "cpu", "python": platform.python_version(),
                                "versions": {name: version(name) for name in ("numpy", "av", "pillow")}},
                "code_sha256": {name: digest(ROOT / name) for name in
                                ("scripts/prepare_miniworld_motion.py", "scripts/prepare_miniworld_expanded.py",
                                 "scripts/prepare_miniworld_single.py", "scripts/prepare_comma_pilot.py")}}
    cached_rows = []
    for sample in retained:
        old_data = source_manifest_path.parent / sample["file"]
        cache_row = cache_lookup[sample["sample_id"]]
        if cache_row["partition"] != sample["eval_partition"] or cache_row["route"] != sample["route"]:
            raise ValueError("Source cache partition mismatch")
        old_cache_file = source_cache_path.parent / cache_row["file"]
        if digest(old_data) != sample["sha256"] or digest(old_cache_file) != cache_row["sha256"]:
            raise ValueError("Source NPZ/cache hash mismatch")
        os.link(old_data, data / sample["file"])
        os.link(old_cache_file, reused_cache / cache_row["file"])
        sample["reused_from"] = str(old_data)
        cached_rows.append({**cache_row, "reused_from": str(old_cache_file)})
    save_json(data / "manifest.json", manifest)
    export_args = SimpleNamespace(snapshot=args.snapshot, output=data, height=256, width=448, seed=args.seed)
    chosen_days = []
    for day in candidates:
        if len(chosen_days) == args.test_days:
            break
        accepted = False
        for route in day["routes"]:
            if prepare_route(export_args, route, manifest, args.windows_per_test_day):
                manifest["route_selection"].append(route)
                chosen_days.append(day["recording_day"])
                accepted = True
                break
            manifest["rejected_routes"].append({"route": route["route"], "recording_day": route["recording_day"],
                                                "reason": "All segments failed unchanged strict quality checks"})
        if not accepted:
            manifest["rejected_days"].append(day["recording_day"])
        save_json(data / "manifest.json", manifest)
    motion_inputs = []
    for sample in manifest["samples"]:
        with np.load(data / sample["file"], allow_pickle=False) as arrays:
            record = causal_motion_record(sample["sample_id"], arrays)
        if record["cutoff_timestamp_s"] != sample["cutoff_timestamp_s"]:
            raise ValueError("Motion-input cutoff differs from sample identity")
        motion_inputs.append({**record, "partition": sample["eval_partition"], "source_sha256": sample["sha256"]})
    sidecar = {"schema": "causal-measured-CAN-v1", "sample_inputs": motion_inputs,
               "query_frame_dt_s": list(QUERY_FRAME_DT_S),
               "input_fields_read_from_npz": list(INPUT_FIELDS),
               "future_pose_or_future_timestamp_used": False,
               "units": {"speed": "meters/second", "timestamp": "source boot seconds", "query_frame_dt_s": "seconds after cutoff"}}
    save_json(data / "causal-motion-inputs.json", sidecar)
    manifest["motion_inputs"] = {"file": "causal-motion-inputs.json", "sha256": digest(data / "causal-motion-inputs.json")}
    manifest["counts"] = {part: {"windows": sum(s["eval_partition"] == part for s in manifest["samples"]),
                                "routes": len({s["route"] for s in manifest["samples"] if s["eval_partition"] == part}),
                                "recording_days": len({s["recording_day"] for s in manifest["samples"] if s["eval_partition"] == part})}
                          for part in ("train", "dev", "test")}
    manifest["budget"] = {"requested_new_test_days": args.test_days, "requested_new_test_windows": 32,
                          "candidate_dates": len(candidates), "actual_new_test_days": len(chosen_days),
                          "met": len(chosen_days) == args.test_days,
                          "shortfall_reason": None if len(chosen_days) == args.test_days else "Exhausted all eligible unused original-val dates under unchanged strict quality checks"}
    manifest["status"] = "complete"
    manifest["elapsed_s"] = time.monotonic() - started
    if digest(source_manifest_path) != source_manifest_hash or digest(source_cache_path) != source_cache_hash:
        raise AssertionError("Source manifest/cache index changed")
    save_json(data / "manifest.json", manifest)
    reused_index = {"status": "reused_train_dev_only_new_test_pending", "samples": cached_rows,
                    "manifest_sha256": digest(data / "manifest.json"),
                    "source_cache_index_sha256": source_cache_hash, "source_cache_index": str(source_cache_path),
                    "uve_signature": old_cache["uve_signature"], "vae_sha256": old_cache["vae_sha256"],
                    "environment": old_cache["environment"],
                    "new_test_sample_ids_pending_encoding": [s["sample_id"] for s in manifest["samples"] if s["eval_partition"] == "test"],
                    "motion_inputs_sha256": manifest["motion_inputs"]["sha256"],
                    "cached_tensors": "observed UVE/seed and RGB/latent supervision; camera-ray conditions are computed separately"}
    save_json(reused_cache / "index.json", reused_index)
    print(json.dumps({"status": manifest["status"], "counts": manifest["counts"], "budget": manifest["budget"],
                      "manifest_sha256": digest(data / "manifest.json"), "elapsed_s": manifest["elapsed_s"]}), flush=True)


if __name__ == "__main__":
    main()
