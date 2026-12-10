"""Expand the causal single-camera pilot with day-isolated dev and test data.

This exporter preserves the original NPZ interface. It never supplies future
poses or images to the model. The test set is held out from checkpoint selection
and excludes every recording day previously evaluated in the small pilot.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_comma_pilot import digest, rank, save_json, select_segments
from prepare_miniworld_single import SegmentSource, choose_windows, decode_selected


def recording_day(route):
    return route.split("|")[1][:10]


def choose_spread_windows(*metadata, count, video_frames=9, stride=2):
    """Subsample a maximal disjoint chain evenly across the valid segment.

    The original validated builder enforces gaps and causal CAN. Enumerating its
    full chain before choosing quantiles avoids concentrating samples near the
    start. The support interval includes the four-second trajectory labels.
    """
    if count < 1:
        raise ValueError("Positive window count required")
    candidates, rejected = choose_windows(*metadata, count=len(metadata[0]),
                                          video_frames=video_frames, stride=stride)
    if len(candidates) < count:
        raise ValueError(f"Only {len(candidates)} disjoint windows for requested {count}; {rejected}")
    ids = np.rint(np.linspace(0, len(candidates) - 1, count)).astype(int)
    selected = [candidates[i] for i in ids]
    return selected, {**rejected, "valid_disjoint_candidates": len(candidates),
                      "selected_candidate_ordinals": ids.tolist()}


def select_expanded_routes(entries, route_split, *, train_routes=24, dev_routes=4,
                           test_routes=4, seed=17, prior_val_routes=()):
    """Choose one route per day first, maintaining the existing train/val rule.

    Dev/test use distinct complete recording days. Prior validation days are
    forced toward dev and cannot enter test. Selection uses names only, never
    image contents, losses, future trajectories, or successful model outcomes.
    """
    if min(train_routes, dev_routes, test_routes) < 1:
        raise ValueError("Every partition must have at least one route")
    by_route = defaultdict(list)
    for entry in entries:
        by_route[entry["route"]].append(entry)
    day_routes = {part: defaultdict(list) for part in ("train", "val")}
    for route in by_route:
        part = route_split[route]
        if any(e["split"] != part for e in by_route[route]):
            raise ValueError("Source split mismatch")
        day_routes[part][recording_day(route)].append(route)
    prior_val_routes = set(prior_val_routes)
    prior_days = {recording_day(r) for r in prior_val_routes}

    def day_order(days):
        return sorted(days, key=lambda day: rank("miniworld-expanded-day:" + day, seed))

    val_days = day_order(day_routes["val"])
    dev_days = [d for d in val_days if d in prior_days]
    dev_days += [d for d in val_days if d not in prior_days][:max(0, dev_routes - len(dev_days))]
    test_days = [d for d in val_days if d not in set(dev_days) | prior_days]
    if len(dev_days) < dev_routes or len(test_days) < test_routes:
        raise ValueError("Not enough distinct held-out days for isolated dev/test routes")
    dev_days, test_days = dev_days[:dev_routes], test_days[:test_routes]

    def pick_routes(part, days, count, prefer_prior=False):
        queues = {day: sorted(day_routes[part][day],
                             key=lambda r: (r not in prior_val_routes if prefer_prior else False,
                                            rank(r, seed))) for day in days}
        ordered = []
        while len(ordered) < count:
            added = False
            for day in days:
                if queues[day]:
                    ordered.append(queues[day].pop(0))
                    added = True
                    if len(ordered) == count:
                        break
            if not added:
                raise ValueError(f"Only {len(ordered)} eligible routes in {part}")
        return ordered

    parts = {"train": pick_routes("train", day_order(day_routes["train"]), train_routes),
             "dev": pick_routes("val", dev_days, dev_routes, True),
             "test": pick_routes("val", test_days, test_routes)}
    selected = []
    for partition, routes in parts.items():
        for route in routes:
            candidates = sorted(by_route[route], key=lambda e: rank(e["folder"], seed))
            selected.append({"route": route, "recording_day": recording_day(route),
                             "split": route_split[route], "eval_partition": partition,
                             "candidate_segments": candidates})
    partition_days = {p: sorted({recording_day(r) for r in routes}) for p, routes in parts.items()}
    if any(set(partition_days[a]) & set(partition_days[b])
           for a, b in (("train", "dev"), ("train", "test"), ("dev", "test"))):
        raise AssertionError("Recording day leaked across partitions")
    return selected, partition_days


def completion_candidates(entries, prior, seed=17):
    """Fixed replacement ordering based only on names and prior data selection.

    Dates from both successful and rejected original routes are excluded. Test
    also excludes the small pilot's validation days. This function does not read
    video contents, model outputs, metrics, or checkpoints.
    """
    used_days = {r["recording_day"] for r in prior["route_selection"]}
    used_days.update(s["recording_day"] for s in prior["samples"])
    prior_val_days = set(prior["prior_pilot"]["validation_days_excluded_from_test"])
    by_route = defaultdict(list)
    for entry in entries:
        if recording_day(entry["route"]) not in used_days:
            by_route[entry["route"]].append(entry)
    candidates = {}
    for partition in ("train", "dev", "test"):
        source_split = "train" if partition == "train" else "val"
        routes = [r for r in by_route if prior["route_split"][r] == source_split
                  and not (partition == "test" and recording_day(r) in prior_val_days)]
        routes.sort(key=lambda r: (rank("miniworld-expanded-day:" + recording_day(r), seed), rank(r, seed)))
        candidates[partition] = [
            {"route": r, "recording_day": recording_day(r), "split": source_split,
             "eval_partition": partition,
             "candidate_segments": sorted(by_route[r], key=lambda e: rank(e["folder"], seed))}
            for r in routes]
    return candidates


def prepare_route(args, route, manifest, count):
    """Prepare the first data-valid segment in this route's fixed ordering."""
    for candidate in route["candidate_segments"]:
        entry = {**candidate, "recording_day": route["recording_day"], "eval_partition": route["eval_partition"]}
        try:
            with SegmentSource(args.snapshot, entry) as source:
                metadata = [source.array(key) for key in
                            ("global_pose/frame_times", "global_pose/frame_positions", "global_pose/frame_orientations",
                             "processed_log/CAN/speed/t", "processed_log/CAN/speed/value")]
                windows, rejected = choose_spread_windows(*metadata, count=count)
                indices = {i for w in windows for key in ("raw_frame_indices", "history_raw_frame_indices") for i in w[key]}
                rgb, geometry = decode_selected(source, indices, (args.height, args.width))
                source.hash_video()
                segment_key = rank(entry["folder"], args.seed)[:16]
                record = {**entry, "segment_key": segment_key, **geometry,
                          "available_frame_timestamps": len(metadata[0]), "member_sha256": source.hashes,
                          "member_sources": source.locations, "rejected_candidates": rejected,
                          "valid_windows": len(windows),
                          "cutoff_span_from_segment_start_s": [w["cutoff_timestamp_s"] - float(metadata[0].reshape(-1)[0])
                                                               for w in (windows[0], windows[-1])]}
                prepared = []
                for ordinal, window in enumerate(windows):
                    sample_id = f"{segment_key}-{ordinal:03d}"
                    relative = Path("samples") / f"{sample_id}.npz"
                    if (args.output / relative).exists():
                        raise FileExistsError(f"Refusing to overwrite sample {sample_id}")
                    arrays = {key: np.asarray(value, dtype=np.int64 if "indices" in key else np.float64)
                              for key, value in window.items() if isinstance(value, list)}
                    arrays["rgb"] = np.stack([rgb[i] for i in window["raw_frame_indices"]])
                    arrays["history_rgb"] = np.stack([rgb[i] for i in window["history_raw_frame_indices"]])
                    arrays["intrinsic"] = np.asarray(geometry["intrinsic"], dtype=np.float64)
                    arrays["cutoff_timestamp_s"] = np.asarray(window["cutoff_timestamp_s"], dtype=np.float64)
                    if not np.array_equal(arrays["rgb"][0], arrays["history_rgb"][-1]):
                        raise AssertionError("Observed cutoff mismatch")
                    np.savez_compressed(args.output / relative, **arrays)
                    prepared.append({"sample_id": sample_id, "file": str(relative), "sha256": digest(args.output / relative),
                                     "split": entry["split"], "eval_partition": entry["eval_partition"],
                                     "route": entry["route"], "recording_day": entry["recording_day"],
                                     "segment_key": segment_key, "source_folder": entry["folder"],
                                     "target_mode": "causal_future_forecast", **window})
                manifest["samples"].extend(prepared)
                manifest["segments"].append(record)
                manifest["selected_segments"].append(entry)
                print(json.dumps({"prepared_route": entry["route"], "eval_partition": entry["eval_partition"],
                                  "windows": len(windows), "total_windows": len(manifest["samples"]),
                                  "cutoff_span_s": record["cutoff_span_from_segment_start_s"]}), flush=True)
                return True
        except Exception as error:
            failure = {**entry, "error": f"{type(error).__name__}: {error}"}
            manifest["rejected_segments"].append(failure)
            print(json.dumps({"rejected_segment": failure}), flush=True)
    return False


def finish_manifest(manifest, output, started):
    manifest["status"] = "complete" if not manifest["failures"] else "failed"
    manifest["elapsed_s"] = time.monotonic() - started
    manifest["counts"] = {part: {"windows": len([s for s in manifest["samples"] if s["eval_partition"] == part]),
                                "routes": len({s["route"] for s in manifest["samples"] if s["eval_partition"] == part}),
                                "recording_days": len({s["recording_day"] for s in manifest["samples"] if s["eval_partition"] == part})}
                          for part in ("train", "dev", "test")}
    manifest["counts"]["rejected_segments"] = len(manifest["rejected_segments"])
    manifest["counts"]["failed_routes"] = len(manifest["failures"])
    manifest["partition_days"] = {part: sorted({s["recording_day"] for s in manifest["samples"] if s["eval_partition"] == part})
                                  for part in ("train", "dev", "test")}
    save_json(output / "manifest.json", manifest)
    print(json.dumps({"status": manifest["status"], "counts": manifest["counts"], "elapsed_s": manifest["elapsed_s"]}), flush=True)
    if manifest["failures"]:
        raise SystemExit(1)


def complete_preparation(args):
    """Verify and reuse an immutable partial export, then fill route budgets."""
    started = time.monotonic()
    prior_path = args.complete_from / "manifest.json"
    prior = json.loads(prior_path.read_text())
    if prior["seed"] != args.seed or prior["snapshot_revision"] != args.snapshot.name:
        raise ValueError("Completion seed/snapshot mismatch")
    if prior["contract"]["image_hw"] != [args.height, args.width]:
        raise ValueError("Completion image dimensions mismatch")
    entries, route_split = select_segments(args.snapshot, 1, 1, args.seed, all_segments=True)
    if route_split != prior["route_split"]:
        raise ValueError("Completion changed original train/val partition")
    targets = {"train": args.train_routes, "dev": args.dev_routes, "test": args.test_routes}
    windows_per_route = {"train": args.train_windows_per_route, "dev": args.eval_windows_per_route,
                         "test": args.eval_windows_per_route}
    for part in targets:
        route_windows = defaultdict(int)
        for sample in prior["samples"]:
            if sample["eval_partition"] == part:
                route_windows[sample["route"]] += 1
        if len(route_windows) > targets[part] or any(n != windows_per_route[part] for n in route_windows.values()):
            raise ValueError("Completion route budget/window contract mismatch")
    candidates = completion_candidates(entries, prior, args.seed)
    args.output.mkdir(parents=True)
    (args.output / "samples").mkdir()
    (args.output / "provenance").mkdir()
    shutil.copyfile(prior_path, args.output / "provenance/source-manifest.json")
    selection = {"created_utc": datetime.now(timezone.utc).isoformat(), "seed": args.seed,
                 "source_manifest_sha256": digest(prior_path), "target_routes": targets,
                 "windows_per_route": windows_per_route,
                 "rule": "Exclude all original selected/rejected dates; preserve train/val split. Test excludes prior pilot validation dates. Sort unused dates by SHA256('17:miniworld-expanded-day:'+date), routes by SHA256('17:'+route), segments by SHA256('17:'+folder). Accept first route with a segment satisfying the unchanged strict temporal and file-integrity checks. Never inspect model outputs or metrics.",
                 "fixed_candidate_order": candidates}
    save_json(args.output / "completion-selection.json", selection)
    manifest = deepcopy(prior)
    manifest.update(status="preparing", created_utc=datetime.now(timezone.utc).isoformat(),
                    command=shlex.join([sys.executable, *sys.argv]), failures=[],
                    source_preparation={"path": str(prior_path), "sha256": digest(prior_path),
                                        "status": prior["status"], "counts": prior["counts"],
                                        "code_sha256": prior["code_sha256"],
                                        "immutable_source_copy": "provenance/source-manifest.json"},
                    completion={"selection_file": "completion-selection.json",
                                "selection_sha256": digest(args.output / "completion-selection.json"),
                                "prior_failed_routes": prior["failures"], "rejected_routes": [],
                                "reused_samples": len(prior["samples"]), "reuse_mode": "verified immutable hard links",
                                "added_routes": [], "model_results_used_for_selection": False},
                    code_sha256={name: digest(ROOT / name) for name in
                                 ("scripts/prepare_miniworld_expanded.py", "scripts/prepare_miniworld_single.py",
                                  "scripts/prepare_comma_pilot.py")})
    for sample in manifest["samples"]:
        source_path = args.complete_from / sample["file"]
        if digest(source_path) != sample["sha256"]:
            raise ValueError(f"Original sample hash mismatch: {sample['sample_id']}")
        os.link(source_path, args.output / sample["file"])
        sample["reused_from"] = str(source_path)
    save_json(args.output / "manifest.json", manifest)
    for part, target in targets.items():
        current_routes = {s["route"] for s in manifest["samples"] if s["eval_partition"] == part}
        used_days = {s["recording_day"] for s in manifest["samples"]}
        for route in candidates[part]:
            if len(current_routes) >= target:
                break
            if route["recording_day"] in used_days:
                continue
            if prepare_route(args, route, manifest, windows_per_route[part]):
                current_routes.add(route["route"])
                used_days.add(route["recording_day"])
                manifest["route_selection"].append(route)
                manifest["completion"]["added_routes"].append({k: route[k] for k in ("route", "recording_day", "eval_partition")})
            else:
                manifest["completion"]["rejected_routes"].append({"route": route["route"], "recording_day": route["recording_day"],
                                                                   "eval_partition": part, "reason": "All candidate segments failed strict data checks"})
            save_json(args.output / "manifest.json", manifest)
        if len(current_routes) < target:
            manifest["failures"].append({"eval_partition": part, "error": "Candidate routes exhausted before budget"})
    if digest(prior_path) != manifest["source_preparation"]["sha256"]:
        raise AssertionError("Source manifest changed during completion")
    finish_manifest(manifest, args.output, started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--complete-from", type=Path, help="Verify and reuse a partial expanded export in a new directory")
    parser.add_argument("--prior-pilot", type=Path,
                        default=ROOT / "runs/miniworld-single-20261207/data-pilot/manifest.json")
    parser.add_argument("--train-routes", type=int, default=24)
    parser.add_argument("--dev-routes", type=int, default=4)
    parser.add_argument("--test-routes", type=int, default=4)
    parser.add_argument("--train-windows-per-route", type=int, default=8)
    parser.add_argument("--eval-windows-per-route", type=int, default=4)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=448)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new output directory; prior artifacts are immutable")
    if min(args.train_windows_per_route, args.eval_windows_per_route) < 1:
        raise ValueError("Positive window counts required")
    if args.height % 32 or args.width % 32 or min(args.height, args.width) < 32:
        raise ValueError("UVE image dimensions must be positive multiples of 32")
    if args.complete_from:
        complete_preparation(args)
        return
    prior = json.loads(args.prior_pilot.read_text())
    if prior["seed"] != args.seed or prior["snapshot_revision"] != args.snapshot.name:
        raise ValueError("Prior pilot seed/snapshot mismatch")
    entries, route_split = select_segments(args.snapshot, 1, 1, args.seed, all_segments=True)
    if route_split != prior["route_split"]:
        raise ValueError("Prior train/val route partition changed")
    prior_val_routes = {s["route"] for s in prior["samples"] if s["split"] == "val"}
    selected, partition_days = select_expanded_routes(
        entries, route_split, train_routes=args.train_routes, dev_routes=args.dev_routes,
        test_routes=args.test_routes, seed=args.seed, prior_val_routes=prior_val_routes)
    args.output.mkdir(parents=True)
    (args.output / "samples").mkdir()
    contract = deepcopy(prior["contract"])
    contract.update(image_hw=[args.height, args.width],
                    split="original recording-day train/val hash; distinct complete days for dev/test",
                    evaluation="dev selects configurations/checkpoints; test evaluated only after selection",
                    window_selection="even quantiles of maximal valid disjoint intervals over each segment",
                    nonoverlap="history through last trajectory/video supervision frame within each segment")
    manifest = {"schema": "miniworld-single-camera-expanded-v1", "status": "preparing",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "command": shlex.join([sys.executable, *sys.argv]),
                "snapshot": str(args.snapshot), "snapshot_revision": args.snapshot.name,
                "seed": args.seed, "route_split": route_split, "route_selection": selected,
                "partition_days": partition_days, "selected_segments": [], "samples": [],
                "segments": [], "failures": [], "rejected_segments": [], "contract": contract,
                "prior_pilot": {"path": str(args.prior_pilot), "sha256": digest(args.prior_pilot),
                                "validation_routes_excluded_from_test": sorted(prior_val_routes),
                                "validation_days_excluded_from_test": sorted({recording_day(r) for r in prior_val_routes})},
                "camera_profile": deepcopy(prior["camera_profile"]),
                "environment": {"python": platform.python_version(), "device": "cpu",
                                "versions": {name: version(name) for name in ("numpy", "av", "pillow")}},
                "code_sha256": {name: digest(ROOT / name) for name in
                                ("scripts/prepare_miniworld_expanded.py", "scripts/prepare_miniworld_single.py",
                                 "scripts/prepare_comma_pilot.py")}}
    save_json(args.output / "manifest.json", manifest)
    started = time.monotonic()
    for route in selected:
        count = args.train_windows_per_route if route["eval_partition"] == "train" else args.eval_windows_per_route
        if not prepare_route(args, route, manifest, count):
            manifest["failures"].append({"route": route["route"], "eval_partition": route["eval_partition"],
                                         "error": "All candidate segments failed"})
        save_json(args.output / "manifest.json", manifest)
    finish_manifest(manifest, args.output, started)


if __name__ == "__main__":
    main()
