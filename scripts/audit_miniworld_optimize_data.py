"""Numerically verify the new data export without viewing test images."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_comma_pilot import digest, save_json
from prepare_miniworld_motion import causal_motion_record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/miniworld-optimize-20261207")
    args = parser.parse_args()
    started = time.monotonic()
    manifest_path = args.run / "data/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    selection_path = args.run / "data-selection.json"
    reservation_path = args.run / "data-reservation.json"
    selection = json.loads(selection_path.read_text())
    reservation = json.loads(reservation_path.read_text())
    checks = 0

    def require(condition, message):
        nonlocal checks
        if not condition:
            raise AssertionError(message)
        checks += 1

    require(manifest["status"] == "complete", "Incomplete export")
    require(manifest["selection_sha256"] == digest(selection_path), "Selection identity changed")
    require(manifest["reservation_sha256"] == digest(reservation_path), "Reservation identity changed")
    require(selection["metadata_capacity_sha256"] == digest(args.run / "metadata-capacity.json"), "Metadata capacity identity changed")
    if manifest.get("test_release"):
        require(digest(args.run / manifest["test_release"]["file"]) == manifest["test_release"]["sha256"],
                "Scoped test-export authorization record changed")
    for filename, checksum in reservation["source_sha256"].items():
        require(digest(ROOT / filename) == checksum, f"Historical source changed: {filename}")
    for filename, checksum in manifest["code_sha256"].items():
        require(digest(ROOT / filename) == checksum, f"Export source changed: {filename}")
    require(not manifest["failures"] and not manifest["rejected_segments"], "Unexpected decode failure/replacement")
    sidecar_path = manifest_path.parent / manifest["motion_inputs"]["file"]
    require(digest(sidecar_path) == manifest["motion_inputs"]["sha256"], "Causal input sidecar hash mismatch")
    sidecar = json.loads(sidecar_path.read_text())
    records = {r["sample_id"]: r for r in sidecar["sample_inputs"]}
    require(len(records) == len(sidecar["sample_inputs"]), "Duplicate causal input id")
    selected = {r["entry"]["folder"]: r for r in selection["selected_segments"]}
    require(len(selected) == len(selection["selected_segments"]), "Duplicate selected segment")
    require({s["source_folder"] for s in manifest["samples"]} == set(selected), "Selected/exported segments mismatch")
    ids = [s["sample_id"] for s in manifest["samples"]]
    require(len(ids) == len(set(ids)), "Duplicate exported sample id")
    days = defaultdict(set)
    support = defaultdict(list)
    segment_counts = Counter()
    for sample in manifest["samples"]:
        sample_id = sample["sample_id"]
        part = sample["eval_partition"]
        selected_segment = selected[sample["source_folder"]]
        require(part == selected_segment["partition"], f"Partition mismatch: {sample_id}")
        require(sample["recording_day"] == selected_segment["recording_day"], f"Day mismatch: {sample_id}")
        require(sample["route"] == selected_segment["entry"]["route"], f"Route mismatch: {sample_id}")
        require(sample["split"] == ("train" if part == "train" else "val"), f"New split mismatch: {sample_id}")
        require(sample["recording_day"] in reservation["partition_days"][part], f"Day outside frozen partition: {sample_id}")
        days[part].add(sample["recording_day"])
        segment_counts[sample["source_folder"]] += 1
        path = manifest_path.parent / sample["file"]
        require(digest(path) == sample["sha256"], f"NPZ hash mismatch: {sample_id}")
        with np.load(path, allow_pickle=False) as arrays:
            require(arrays["rgb"].shape == (9, 256, 448, 3), f"Target image shape: {sample_id}")
            require(arrays["history_rgb"].shape == (4, 256, 448, 3), f"History image shape: {sample_id}")
            require(arrays["rgb"].dtype == np.uint8 and arrays["history_rgb"].dtype == np.uint8, f"Image dtype: {sample_id}")
            require(np.array_equal(arrays["rgb"][0], arrays["history_rgb"][-1]), f"Observed cutoff RGB differs: {sample_id}")
            require(arrays["intrinsic"].shape == (3, 3) and np.isfinite(arrays["intrinsic"]).all(), f"Invalid K: {sample_id}")
            require(np.array_equal(arrays["intrinsic"][2], [0, 0, 1]), f"Invalid K bottom row: {sample_id}")
            causal = causal_motion_record(sample_id, arrays)
            require(all(records[sample_id][key] == value for key, value in causal.items()), f"Causal sidecar differs: {sample_id}")
            require(records[sample_id]["source_sha256"] == sample["sha256"], f"Sidecar provenance differs: {sample_id}")
            require(records[sample_id]["partition"] == part, f"Sidecar partition differs: {sample_id}")
            for key in ("raw_frame_indices", "history_raw_frame_indices", "trajectory_label_raw_frame_indices",
                        "timestamp_s", "history_timestamp_s", "history_speed_mps", "history_speed_timestamp_s",
                        "future_xy_m", "future_dt_s", "can_cv_xy_m"):
                require(np.array_equal(arrays[key], np.asarray(sample[key])), f"Manifest/array mismatch: {sample_id}/{key}")
            require(float(arrays["cutoff_timestamp_s"]) == sample["cutoff_timestamp_s"], f"Cutoff mismatch: {sample_id}")
            require(np.all(np.diff(arrays["raw_frame_indices"]) == 2), f"Wrong target frame stride: {sample_id}")
            require(np.all(np.diff(arrays["history_raw_frame_indices"]) == 2), f"Wrong history stride: {sample_id}")
            require(np.all(np.abs(np.diff(arrays["timestamp_s"]) - .1) <= .025), f"Wrong target cadence: {sample_id}")
            require(np.all(np.diff(arrays["timestamp_s"]) > 0), f"Nonmonotonic future frames: {sample_id}")
            require(arrays["timestamp_s"][0] == arrays["history_timestamp_s"][-1], f"Cutoff time differs: {sample_id}")
            require(np.all(np.isfinite(arrays["future_xy_m"])), f"Nonfinite supervision: {sample_id}")
            support[sample["source_folder"]].append((int(arrays["history_raw_frame_indices"][0]),
                                                      int(max(arrays["raw_frame_indices"][-1], arrays["trajectory_label_raw_frame_indices"][-1]))))
    for folder, count in segment_counts.items():
        require(count == selected[folder]["windows"] == 8, f"Per-segment budget differs: {folder}")
        intervals = sorted(support[folder])
        require(all(left[1] < right[0] for left, right in zip(intervals, intervals[1:])), f"Within-segment support overlaps: {folder}")
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        require(not days[a] & days[b], f"Day leak: {a}/{b}")
    for part in ("train", "dev", "test"):
        count = sum(s["eval_partition"] == part for s in manifest["samples"])
        require(count == manifest["counts"][part]["windows"] == selection["counts"][part]["windows"], f"Budget differs: {part}")
        if part != "train":
            require(days[part] == set(reservation["partition_days"][part]), f"Reserved evaluation dates lost: {part}")
            require(not days[part] & set(reservation["previously_seen_or_screened_days"]), f"New {part} was previously used")
    video_hash_partitions = defaultdict(set)
    for segment in manifest["segments"]:
        frozen = selected[segment["folder"]]
        require(all(segment["member_sha256"].get(field) == checksum for field, checksum in frozen["metadata_sha256"].items()),
                f"Source metadata hash differs: {segment['folder']}")
        video_hash_partitions[segment["member_sha256"]["video.hevc"]].add(segment["eval_partition"])
    require(all(len(partitions) == 1 for partitions in video_hash_partitions.values()),
            "Identical source video occurs across partitions despite different route/date names")
    report = {"schema": "miniworld-optimize-export-audit-v1", "status": "passed", "checks": checks,
              "created_utc": datetime.now(timezone.utc).isoformat(), "elapsed_s": time.monotonic() - started,
              "manifest_sha256": digest(manifest_path), "selection_sha256": digest(selection_path),
              "reservation_sha256": digest(reservation_path), "counts": manifest["counts"],
              "actual_partition_days": {part: sorted(value) for part, value in days.items()},
              "unused_training_days_due_to_fixed_eight_window_segment_rule": sorted(set(reservation["partition_days"]["train"]) - days["train"]),
              "new_test_visual_inspection": False, "new_test_model_results_read": False,
              "test_operations": "Only byte hashes, array shape/dtype/equality and timestamp/provenance validation",
              "code_sha256": {"scripts/audit_miniworld_optimize_data.py": digest(__file__)}}
    save_json(args.run / "data-audit.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
