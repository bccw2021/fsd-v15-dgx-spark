"""Describe observed CAN speeds in training partitions without reading images."""
from __future__ import annotations
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import shlex
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
BINS = ("0_to_0.1_inclusive", "above_0.1_below_3", "3_to_below_10", "10_to_below_20", "20_and_above")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""): digest.update(chunk)
    return digest.hexdigest()


def bin_name(speed):
    if not math.isfinite(speed) or speed < 0 or speed > 70: raise ValueError("Speed outside validated 0..70 m/s range")
    if speed <= .1: return BINS[0]
    if speed < 3: return BINS[1]
    if speed < 10: return BINS[2]
    if speed < 20: return BINS[3]
    return BINS[4]


def distribution(speeds):
    counts = Counter(bin_name(speed) for speed in speeds)
    return {"count": len(speeds), "bin_counts": {key: counts[key] for key in BINS},
            "bin_fractions": {key: counts[key] / len(speeds) for key in BINS},
            "minimum_mps": min(speeds), "maximum_mps": max(speeds),
            "mean_mps": statistics.mean(speeds), "median_mps": statistics.median(speeds)}


def read_training(run, expected_windows):
    data = run / "data"; manifest_path = data / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["status"] != "complete": raise ValueError("Incomplete data manifest")
    train = {row["sample_id"]: row for row in manifest["samples"] if row["eval_partition"] == "train"}
    if len(train) != expected_windows: raise ValueError("Unexpected training window count")
    sidecar_path = data / manifest["motion_inputs"]["file"]
    if sha256(sidecar_path) != manifest["motion_inputs"]["sha256"]: raise ValueError("Sidecar content hash mismatch")
    sidecar = json.loads(sidecar_path.read_text())
    if sidecar["future_pose_or_future_timestamp_used"] is not False: raise ValueError("Unexpected future motion input")
    # Filter before accessing any observation value. Nontraining sidecar rows
    # are neither validated numerically, summarized, inspected, nor emitted.
    inputs = [row for row in sidecar["sample_inputs"] if row["partition"] == "train"]
    if len(inputs) != len(train) or {row["sample_id"] for row in inputs} != set(train):
        raise ValueError("Training sidecar coverage mismatch")
    samples = []
    for row in inputs:
        metadata = train[row["sample_id"]]
        if row["source_sha256"] != metadata["sha256"]: raise ValueError("Sidecar source identity mismatch")
        times, speed_times, speeds = (row[key] for key in ("history_timestamp_s", "history_speed_timestamp_s", "history_speed_mps"))
        if any(len(values) != 4 for values in (times, speed_times, speeds)): raise ValueError("Expected four history observations")
        if not all(math.isfinite(value) for value in [*times, *speed_times, *speeds, row["cutoff_timestamp_s"]]): raise ValueError("Nonfinite observed input")
        if any(b <= a for a, b in zip(times, times[1:])) or any(b < a for a, b in zip(speed_times, speed_times[1:])): raise ValueError("Noncausal history ordering")
        ages = [t - st for t, st in zip(times, speed_times)]
        if min(ages) < -1e-6 or max(ages) > .1 + 1e-6: raise ValueError("Future or stale CAN observation")
        if abs(times[-1] - row["cutoff_timestamp_s"]) > 1e-6 or row["cutoff_timestamp_s"] != metadata["cutoff_timestamp_s"]: raise ValueError("Observation cutoff mismatch")
        for speed in speeds: bin_name(speed)
        samples.append({"sample_id": row["sample_id"], "recording_day": metadata["recording_day"], "route": metadata["route"],
                        "last_observed_speed_mps": speeds[-1], "history_speed_mps": speeds,
                        "max_CAN_age_s": max(ages), "source_sha256": row["source_sha256"]})
    groups = defaultdict(list)
    for sample in samples: groups[sample["recording_day"]].append(sample)
    per_day = [{"recording_day": day, "routes": len({r["route"] for r in rows}),
                "last_observed_speed": distribution([r["last_observed_speed_mps"] for r in rows]),
                "all_four_observed_speeds": distribution([v for r in rows for v in r["history_speed_mps"]])}
               for day, rows in sorted(groups.items())]
    result = {"windows": len(samples), "recording_days": len(groups), "routes": len({r["route"] for r in samples}),
              "window_weighted_last_observed_speed": distribution([r["last_observed_speed_mps"] for r in samples]),
              "equal_day_mean_window_fractions": {key: statistics.mean(day["last_observed_speed"]["bin_fractions"][key] for day in per_day) for key in BINS},
              "days_with_at_least_one_window_in_bin": {key: sum(day["last_observed_speed"]["bin_counts"][key] > 0 for day in per_day) for key in BINS},
              "all_four_observed_speeds_pooled": distribution([v for r in samples for v in r["history_speed_mps"]]),
              "per_recording_day": per_day, "max_CAN_age_s": max(r["max_CAN_age_s"] for r in samples),
              "source": {"manifest": str(manifest_path), "manifest_sha256": sha256(manifest_path),
                         "sidecar": str(sidecar_path), "sidecar_sha256": sha256(sidecar_path)},
              "training_sample_ids": sorted(train)}
    assert sum(result["window_weighted_last_observed_speed"]["bin_counts"].values()) == len(samples)
    assert math.isclose(sum(result["equal_day_mean_window_fractions"].values()), 1., abs_tol=1e-12)
    return result, {r["sample_id"]: r["source_sha256"] for r in samples}


def main():
    new_run = ROOT / "runs/miniworld-optimize-20261207"
    old_run = ROOT / "runs/miniworld-motion-20261207"
    new, new_ids = read_training(new_run, 1024); old, old_ids = read_training(old_run, 192)
    overlap = sorted(set(new_ids) & set(old_ids))
    if any(new_ids[sid] != old_ids[sid] for sid in overlap): raise ValueError("Shared training sample has changed source bytes")
    result = {"schema": "miniworld-training-CAN-speed-distribution-v1", "status": "complete",
              "created_utc": datetime.now(timezone.utc).isoformat(), "new_train_1024": new, "old_train_192": old,
              "overlap": {"identical_source_windows": len(overlap), "all_old_training_windows_retained": set(old_ids) <= set(new_ids)},
              "bin_definitions_mps": {BINS[0]: "0 <= v <= 0.1", BINS[1]: "0.1 < v < 3", BINS[2]: "3 <= v < 10", BINS[3]: "10 <= v < 20", BINS[4]: "20 <= v <= 70 (validated data range)"},
              "primary_measure": "Latest causal CAN speed at each observed RGB cutoff, exactly the speed supplied to the current constant-speed motion condition",
              "day_weighting": "Per-day within-day window proportions, then average each recording day equally; a day can contain several speed bins",
              "secondary_measure": "All four historical CAN values pooled; these are correlated and may reuse CAN packets, so are not independent samples",
              "scope": "Training partitions only. Read manifests and partition-filtered causal-motion sidecars; no NPZ, images, future target values, predictions, or test sample contents opened",
              "interpretation": "Descriptive distribution only. An imbalance can motivate a separately predeclared experiment but does not establish why the video model drifts at stops. No samples are excluded or reselected.",
              "sample_selection_changed": False, "model_inference_performed": False,
              "command": shlex.join([sys.executable, *sys.argv]), "source_sha256": sha256(__file__),
              "environment": {"python": platform.python_version(), "device": "cpu"}}
    output = new_run / "train-motion-distribution.json"; temp = output.with_suffix(".json.tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n"); temp.replace(output)
    print(json.dumps({"file": str(output), "sha256": sha256(output), "new": new["window_weighted_last_observed_speed"],
                      "old": old["window_weighted_last_observed_speed"], "new_days": new["recording_days"], "old_days": old["recording_days"],
                      "equal_day_new": new["equal_day_mean_window_fractions"], "equal_day_old": old["equal_day_mean_window_fractions"],
                      "overlap": result["overlap"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__": main()
