"""Freeze day-isolated MiniWorld reserves without opening images or results.

The historical comma trajectory split exhausted its validation dates in earlier
MiniWorld studies. New reserves therefore come from dates never selected or
screened by MiniWorld, even though other, independently trained models used
those dates. This is a new split for the frozen-official-weight video branch;
it is not a clean holdout for those earlier trajectory models.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import sys

ROOT = Path(__file__).resolve().parents[1]
HISTORICAL_MANIFESTS = (
    "runs/miniworld-single-20261207/data-pilot/manifest.json",
    "runs/miniworld-expanded-20261207/data-pilot/manifest.json",
    "runs/miniworld-expanded-20261207/data-complete/manifest.json",
    "runs/miniworld-motion-20261207/data/manifest.json",
)
SOURCE_INVENTORY = "runs/comma-full-20261202/data/preparation.json"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rank(value, seed=17):
    return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()


def day(route):
    return route.split("|")[1][:10]


def inspect_history(manifests):
    """Candidate lists alone do not mean a date was inspected or rejected."""
    seen = defaultdict(lambda: defaultdict(set))
    actual = defaultdict(set)
    identities = defaultdict(set)
    for source, manifest in manifests:
        for sample in manifest.get("samples", []):
            partition = sample.get("eval_partition", sample.get("split"))
            actual[partition].add(day(sample["route"]))
            identities[partition].add(sample["sample_id"])
            seen[day(sample["route"])]["actual_" + partition].add(source)
        for key in ("segments", "selected_segments", "route_selection", "rejected_segments", "failures",
                    "rejected_routes"):
            for record in manifest.get(key, []):
                if "route" in record:
                    seen[day(record["route"])][key].add(source)
        for key in ("rejected_routes", "prior_failed_routes", "added_routes"):
            for record in manifest.get("completion", {}).get(key, []):
                if "route" in record:
                    seen[day(record["route"])]["completion." + key].add(source)
    return ({date: {role: sorted(sources) for role, sources in sorted(roles.items())}
             for date, roles in sorted(seen.items())},
            {partition: sorted(dates) for partition, dates in sorted(actual.items())},
            {partition: len(ids) for partition, ids in sorted(identities.items())})


def make_plan(entries, history, *, seed=17, test_days=8, dev_days=4):
    by_day = defaultdict(list)
    for entry in entries:
        by_day[day(entry["route"])].append(entry)
    if any(len({e["split"] for e in group}) != 1 for group in by_day.values()):
        raise ValueError("Historical split leaks a recording date")
    fresh = sorted(set(by_day) - set(history),
                   key=lambda date: rank("miniworld-optimize-reserve-day:" + date, seed))
    if len(fresh) < test_days + dev_days:
        raise ValueError("Insufficient untouched dates for the declared reserve")
    reserved = {"test": fresh[:test_days], "dev": fresh[test_days:test_days + dev_days]}
    held_out = set(reserved["test"] + reserved["dev"])
    reserved["train"] = sorted((date for date, group in by_day.items()
                                if group[0]["split"] == "train" and date not in held_out),
                               key=lambda date: rank("miniworld-optimize-train-day:" + date, seed))
    assignments = {date: partition for partition, dates in reserved.items() for date in dates}
    if len(assignments) != sum(len(dates) for dates in reserved.values()):
        raise AssertionError("Day overlaps across the new partitions")
    candidates = {}
    for partition, dates in reserved.items():
        candidates[partition] = []
        for date in dates:
            by_route = defaultdict(list)
            for entry in by_day[date]:
                by_route[entry["route"]].append(entry)
            candidates[partition].append({
                "recording_day": date, "original_split": by_day[date][0]["split"],
                "previously_screened_by_miniworld": date in history,
                "routes": [{"route": route,
                            "candidate_segments": sorted(by_route[route], key=lambda e: rank(e["folder"], seed))}
                           for route in sorted(by_route, key=lambda name: rank(name, seed))],
            })
    return {
        "fresh_days_in_hash_order": fresh,
        "partition_days": reserved,
        "candidate_order": candidates,
        "counts_before_quality_checks": {
            partition: {"recording_days": len(dates),
                        "routes": len({e["route"] for date in dates for e in by_day[date]}),
                        "segments": sum(len(by_day[date]) for date in dates)}
            for partition, dates in reserved.items()},
        "all_original_days": {
            partition: sorted(date for date, group in by_day.items() if group[0]["split"] == partition)
            for partition in ("train", "val")},
        "retired_original_val_days": sorted(date for date, group in by_day.items()
                                            if group[0]["split"] == "val" and date not in held_out),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/miniworld-optimize-20261207")
    args = parser.parse_args()
    output = args.run / "data-reservation.json"
    if output.exists():
        raise FileExistsError("Data reservation is immutable; do not overwrite it")
    manifests = [(name, json.loads((ROOT / name).read_text())) for name in HISTORICAL_MANIFESTS]
    history, actual, identities = inspect_history(manifests)
    source = json.loads((ROOT / SOURCE_INVENTORY).read_text())
    entries = source["selected_segments"]
    plan = make_plan(entries, history)
    if len(history) != 44 or len(plan["fresh_days_in_hash_order"]) != 45:
        raise ValueError("Unexpected historical inventory; audit new inputs before freezing")
    report = {
        "schema": "miniworld-optimize-day-reservation-v1", "status": "frozen_before_data_or_model_results",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": shlex.join([sys.executable, *sys.argv]), "seed": 17,
        "snapshot_revision": source["snapshot_revision"],
        "source_sha256": {name: sha256(ROOT / name) for name in (*HISTORICAL_MANIFESTS, SOURCE_INVENTORY)},
        "code_sha256": {"scripts/plan_miniworld_optimize_data.py": sha256(__file__)},
        "previously_seen_or_screened_days": history,
        "historical_actual_days_by_partition": actual,
        "historical_unique_sample_ids_by_partition": identities,
        **plan,
        "selection_rule": "Unseen dates exclude every actual, selected, or rejected MiniWorld date. Sort by SHA256('17:miniworld-optimize-reserve-day:'+date); reserve the first eight dates as test and next four as dev. Preserve these complete dates across all later training. Sort routes and segments by SHA256('17:'+name). Remaining original-train dates may be trained; all original-val dates remain retired from training.",
        "quality_policy": "Use unchanged native-frame gaps [0.025,0.075] s, sampled cadence tolerance 0.025 s, and latest-past CAN age <=0.1 s. No RGB/model-quality filtering. If a reserved day fails metadata/file quality, report shortfall; do not silently move a training date into test.",
        "test_policy": "No test RGB, reconstruction, model metrics, or inference read during reservation. Test dates are fixed before training. Test may be opened only for the final predeclared evaluation after all hyperparameters, checkpoints, and baselines are frozen.",
        "capacity_note": "Segment counts are exact inventory counts; valid non-overlapping MiniWorld window capacity is not yet measured. Request 1024–4096 training windows only after strict metadata validation.",
        "old_split_change": "All original-val dates have already been used or quality-screened by MiniWorld. New dev/test dates therefore come from the original trajectory-train split, but were never used or screened by MiniWorld. Their complete dates are now permanently removed from new MiniWorld training.",
        "other_model_overlap": "These dates were available to the independently trained comma trajectory model. This is a new holdout for the video branch initialized from official frozen DP2/MiniWorld weights, not a clean holdout for that existing trajectory model or a future jointly evaluated system using its trained weights.",
        "read_scope": ["historical MiniWorld manifests", "comma source segment inventory"],
        "new_test_rgb_read": False, "new_test_model_results_read": False,
    }
    args.run.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"file": str(output), "sha256": sha256(output),
                      "counts": report["counts_before_quality_checks"],
                      "partition_days": {p: report["partition_days"][p] for p in ("test", "dev")}},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
