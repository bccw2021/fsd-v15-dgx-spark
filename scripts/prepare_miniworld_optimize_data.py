"""Freeze a budget from the reserved dates, then export authorized partitions.

Selection depends only on names and the unchanged metadata-quality validator.
Test may be mechanically exported under the caller's explicit scoped release;
it must not be visually inspected or run through the prediction model during
development. Exporting the sealed test is recorded as an amendment to the
original reservation's stricter decode timing, without modifying that file.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from copy import deepcopy
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shlex
import sys
import time
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_comma_pilot import digest, save_json
from prepare_miniworld_expanded import prepare_route
from prepare_miniworld_motion import causal_motion_record


def interleave_route_segments(day):
    """Round-robin routes within a date, preserving their frozen hash order."""
    queues = [deque(route["candidate_segments"]) for route in day["routes"]]
    while any(queues):
        for queue in queues:
            if queue:
                yield queue.popleft()


def select_budget(reservation, capacity, train_windows, eval_windows_per_day=8):
    if train_windows < 8 or train_windows % 8:
        raise ValueError("Train budget must be a positive multiple of eight")
    if eval_windows_per_day != 8:
        raise ValueError("This selection fixes eight evaluation windows per day")
    valid = {r["folder"]: r for r in capacity["records"] if r["supports_eight_windows"]}
    selection = []
    for part in ("train", "dev", "test"):
        queues = []
        for date in reservation["candidate_order"][part]:
            entries = [entry for entry in interleave_route_segments(date) if entry["folder"] in valid]
            queues.append((date["recording_day"], deque(entries)))
            if part != "train" and not entries:
                raise ValueError(f"Reserved {part} day has no valid eight-window segment: {date['recording_day']}")
        needed = train_windows // 8 if part == "train" else len(queues)
        made = 0
        while made < needed:
            added = False
            for date, queue in queues:
                if queue and made < needed:
                    entry = queue.popleft()
                    selection.append({"partition": part, "recording_day": date, "entry": entry,
                                      "windows": 8, "metadata_sha256": valid[entry["folder"]]["metadata_sha256"]})
                    made += 1
                    added = True
            if not added:
                raise ValueError(f"Insufficient data-valid segments for {part} budget")
    return selection


def freeze(args):
    destination = args.run / "data-selection.json"
    if destination.exists():
        raise FileExistsError("Budget selection is immutable")
    reservation_path = args.run / "data-reservation.json"
    capacity_path = args.run / "metadata-capacity.json"
    reservation = json.loads(reservation_path.read_text())
    capacity = json.loads(capacity_path.read_text())
    if capacity["status"] != "complete" or capacity["reservation_sha256"] != digest(reservation_path):
        raise ValueError("Reservation/capacity provenance mismatch")
    selected = select_budget(reservation, capacity, args.train_windows)
    result = {"schema": "miniworld-optimize-budget-v1", "status": "frozen_before_RGB_or_model_results",
              "created_utc": datetime.now(timezone.utc).isoformat(), "seed": reservation["seed"],
              "snapshot_revision": reservation["snapshot_revision"],
              "command": shlex.join([sys.executable, *sys.argv]),
              "reservation_sha256": digest(reservation_path), "metadata_capacity_sha256": digest(capacity_path),
              "train_windows_requested": args.train_windows, "evaluation_windows_per_day": 8,
              "selected_segments": selected,
              "selection_rule": "Round-robin complete dates in reserved hash order, round-robin each date's routes, then their segment hash order; accept only segments with >=8 strict disjoint windows. Take eight evenly spaced valid windows per segment. Train fills its fixed budget; dev/test use one segment per reserved date. No RGB or model results influence selection.",
              "counts": {part: {"windows": sum(r["windows"] for r in selected if r["partition"] == part),
                                 "segments": sum(r["partition"] == part for r in selected),
                                 "routes": len({r["entry"]["route"] for r in selected if r["partition"] == part}),
                                 "recording_days": len({r["recording_day"] for r in selected if r["partition"] == part})}
                         for part in ("train", "dev", "test")},
              "code_sha256": {"scripts/prepare_miniworld_optimize_data.py": digest(__file__)},
              "test_RGB_read": False, "model_results_read": False}
    save_json(destination, result)
    print(json.dumps({"file": str(destination), "sha256": digest(destination), "counts": result["counts"]}), flush=True)


def export(args):
    selection_path = args.run / "data-selection.json"
    selection = json.loads(selection_path.read_text())
    reservation_path = args.run / "data-reservation.json"
    if digest(reservation_path) != selection["reservation_sha256"] or args.snapshot.name != selection["snapshot_revision"]:
        raise ValueError("Selection identity mismatch")
    if "test" in args.partitions and not args.export_sealed_test:
        raise ValueError("Test export requires --export-sealed-test to record its restricted access scope")
    output = args.run / "data"
    if output.exists():
        raise FileExistsError("Export to a new directory; never overwrite samples")
    started = time.monotonic()
    source_path = ROOT / "runs/miniworld-motion-20261207/data/manifest.json"
    source = json.loads(source_path.read_text())
    contract = deepcopy(source["contract"])
    contract.update(split="New complete-date split; fixed data-reservation.json supersedes the original trajectory split",
                    target_view="Future real front-camera view; input motion must be estimated from observations at/before cutoff",
                    future_pose_input=None)
    output.mkdir(parents=True)
    (output / "samples").mkdir()
    if "test" in args.partitions:
        amendment = {"schema": "miniworld-test-export-access-amendment-v1",
                     "created_utc": datetime.now(timezone.utc).isoformat(),
                     "reservation_sha256": selection["reservation_sha256"],
                     "authorization": "Parent task explicitly authorized 1024 train, 32 dev, 64 test CPU export; test may be exported but not run through the prediction model or visually selected.",
                     "change": "Permit mechanical test video decoding, deterministic crop/resize, NPZ writing, file hashes, and later frozen-feature/label encoding before final model selection. The original reservation's later-decode timing is superseded only for these operations.",
                     "unchanged": "Test dates, segments and windows remain fixed from metadata only. No image inspection, metric-based filtering, model prediction, hyperparameter tuning, or checkpoint selection on test is allowed before the final frozen evaluation.",
                     "test_dates_or_samples_changed": False, "model_results_used": False}
        save_json(args.run / "test-export-access-amendment.json", amendment)
    manifest = {"schema": "miniworld-optimize-single-camera-v1", "status": "preparing",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "command": shlex.join([sys.executable, *sys.argv]), "seed": selection["seed"],
                "snapshot": str(args.snapshot), "snapshot_revision": args.snapshot.name,
                "selection_sha256": digest(selection_path), "reservation_sha256": selection["reservation_sha256"],
                "template_manifest_sha256": digest(source_path), "partitions": args.partitions,
                "contract": contract, "camera_profile": deepcopy(source["camera_profile"]),
                "route_selection": [], "selected_segments": [], "segments": [], "samples": [],
                "rejected_segments": [], "failures": [],
                "test_release": ({"file": "test-export-access-amendment.json",
                                  "sha256": digest(args.run / "test-export-access-amendment.json"),
                                  "scope": "mechanical export only; no visual or model inspection"}
                                 if "test" in args.partitions else None),
                "environment": {"device": "cpu", "python": platform.python_version(),
                                "versions": {name: version(name) for name in ("numpy", "av", "pillow")}},
                "code_sha256": {name: digest(ROOT / name) for name in
                                ("scripts/prepare_miniworld_optimize_data.py", "scripts/prepare_miniworld_expanded.py",
                                 "scripts/prepare_miniworld_single.py", "scripts/prepare_miniworld_motion.py")}}
    export_args = SimpleNamespace(snapshot=args.snapshot, output=output, height=256, width=448, seed=selection["seed"])
    for selected in selection["selected_segments"]:
        if selected["partition"] not in args.partitions:
            continue
        entry = {**selected["entry"], "original_split": selected["entry"]["split"],
                 "split": "train" if selected["partition"] == "train" else "val"}
        route = {"route": entry["route"], "recording_day": selected["recording_day"],
                 "split": entry["split"], "eval_partition": selected["partition"], "candidate_segments": [entry]}
        if not prepare_route(export_args, route, manifest, selected["windows"]):
            manifest["failures"].append({"folder": entry["folder"], "reason": "Frozen segment failed export; no RGB-dependent replacement"})
            manifest["status"] = "failed"
            save_json(output / "manifest.json", manifest)
            raise RuntimeError(f"Frozen segment failed RGB/file export: {entry['folder']}")
        actual_metadata = manifest["segments"][-1]["member_sha256"]
        if any(actual_metadata.get(field) != checksum for field, checksum in selected["metadata_sha256"].items()):
            raise ValueError("Metadata changed since the frozen capacity audit")
        manifest["route_selection"].append(route)
        save_json(output / "manifest.json", manifest)
    sidecar = []
    for sample in manifest["samples"]:
        with np.load(output / sample["file"], allow_pickle=False) as arrays:
            inputs = causal_motion_record(sample["sample_id"], arrays)
        sidecar.append({**inputs, "partition": sample["eval_partition"], "source_sha256": sample["sha256"]})
    save_json(output / "causal-motion-inputs.json", {"schema": "causal-measured-CAN-v1", "sample_inputs": sidecar,
                                                     "future_pose_or_future_timestamp_used": False})
    manifest["motion_inputs"] = {"file": "causal-motion-inputs.json", "sha256": digest(output / "causal-motion-inputs.json")}
    manifest["counts"] = {part: {"windows": sum(s["eval_partition"] == part for s in manifest["samples"]),
                                "routes": len({s["route"] for s in manifest["samples"] if s["eval_partition"] == part}),
                                "recording_days": len({s["recording_day"] for s in manifest["samples"] if s["eval_partition"] == part})}
                          for part in args.partitions}
    for part in args.partitions:
        if manifest["counts"][part]["windows"] != selection["counts"][part]["windows"]:
            raise AssertionError("Exported window budget differs from frozen selection")
    manifest["status"] = "complete"
    manifest["elapsed_s"] = time.monotonic() - started
    save_json(output / "manifest.json", manifest)
    print(json.dumps({"file": str(output / "manifest.json"), "sha256": digest(output / "manifest.json"),
                      "counts": manifest["counts"], "elapsed_s": manifest["elapsed_s"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "export"))
    parser.add_argument("--run", type=Path, default=ROOT / "runs/miniworld-optimize-20261207")
    parser.add_argument("--train-windows", type=int, default=1024)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--partitions", nargs="+", choices=("train", "dev", "test"), default=["train", "dev"])
    parser.add_argument("--export-sealed-test", action="store_true")
    args = parser.parse_args()
    if len(args.partitions) != len(set(args.partitions)):
        parser.error("Duplicate partition")
    if args.action == "export" and args.snapshot is None:
        parser.error("--snapshot is required for export")
    freeze(args) if args.action == "freeze" else export(args)


if __name__ == "__main__":
    main()
