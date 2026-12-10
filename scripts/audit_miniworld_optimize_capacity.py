"""Measure strict timestamp/CAN window capacity without reading any RGB.

This report is a metadata/file-integrity screen, not model evaluation. Optimized
poses are loaded only because the unchanged window validator verifies labels;
they are never provided as model inputs. No video member is opened.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_comma_pilot import digest, save_json
from prepare_miniworld_single import SegmentSource, choose_windows

FIELDS = ("global_pose/frame_times", "global_pose/frame_positions", "global_pose/frame_orientations",
          "processed_log/CAN/speed/t", "processed_log/CAN/speed/value")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/miniworld-optimize-20261207")
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--partitions", nargs="+", choices=("train", "dev", "test"), default=["dev", "test", "train"])
    args = parser.parse_args()
    target = args.run / "metadata-capacity.json"
    if target.exists():
        raise FileExistsError("Capacity screen is immutable; do not replace it")
    reservation = args.run / "data-reservation.json"
    plan = json.loads(reservation.read_text())
    if args.snapshot.name != plan["snapshot_revision"]:
        raise ValueError("Snapshot revision mismatch")
    started = time.monotonic()
    report = {"schema": "miniworld-optimize-metadata-capacity-v1", "status": "screening",
              "created_utc": datetime.now(timezone.utc).isoformat(),
              "command": shlex.join([sys.executable, *sys.argv]),
              "reservation_sha256": digest(reservation), "records": [],
              "code_sha256": {name: digest(ROOT / name) for name in
                              ("scripts/audit_miniworld_optimize_capacity.py", "scripts/prepare_miniworld_single.py")},
              "read_fields": list(FIELDS), "RGB_read": False, "model_results_read": False,
              "device": "cpu", "optimization_poses_are_labels_only": True}
    total = sum(len(route["candidate_segments"]) for part in args.partitions
                for day in plan["candidate_order"][part] for route in day["routes"])
    for part in args.partitions:
        for day in plan["candidate_order"][part]:
            for route in day["routes"]:
                for entry in route["candidate_segments"]:
                    row = {"partition": part, "recording_day": day["recording_day"], **entry,
                           "valid_disjoint_windows": 0, "supports_eight_windows": False}
                    try:
                        with SegmentSource(args.snapshot, entry) as source:
                            arrays = [source.array(field) for field in FIELDS]
                            windows, rejected = choose_windows(*arrays, count=len(arrays[0]))
                            row.update(valid_disjoint_windows=len(windows), supports_eight_windows=len(windows) >= 8,
                                       metadata_sha256=source.hashes, rejected_windows=rejected)
                    except Exception as error:
                        row["error"] = f"{type(error).__name__}: {error}"
                    report["records"].append(row)
                    if len(report["records"]) % 100 == 0:
                        save_json(args.run / "metadata-capacity-progress.json", report)
                        print(json.dumps({"screened_segments": len(report["records"]), "total": total,
                                          "elapsed_s": time.monotonic() - started}), flush=True)
    report["counts"] = {}
    for part in args.partitions:
        rows = [r for r in report["records"] if r["partition"] == part]
        days = sorted({r["recording_day"] for r in rows})
        report["counts"][part] = {
            "screened_segments": len(rows), "days_with_eight_window_segment": len({r["recording_day"] for r in rows if r["supports_eight_windows"]}),
            "total_valid_disjoint_windows": sum(r["valid_disjoint_windows"] for r in rows),
            "eight_window_segments": sum(r["supports_eight_windows"] for r in rows),
            "eight_window_per_segment_capacity": 8 * sum(r["supports_eight_windows"] for r in rows),
            "by_day": {day: {"segments": sum(r["recording_day"] == day for r in rows),
                             "valid_disjoint_windows": sum(r["valid_disjoint_windows"] for r in rows if r["recording_day"] == day),
                             "eight_window_segments": sum(r["supports_eight_windows"] for r in rows if r["recording_day"] == day)}
                       for day in days}}
    report["status"] = "complete"
    report["elapsed_s"] = time.monotonic() - started
    save_json(target, report)
    print(json.dumps({"output": str(target), "sha256": digest(target),
                      "counts": {p: {k: v for k, v in row.items() if k != "by_day"} for p, row in report["counts"].items()},
                      "elapsed_s": report["elapsed_s"]}), flush=True)


if __name__ == "__main__":
    main()
