"""Independent paired route summary for the expanded conditioning experiment.

Input JSON has rows with sample_id, route, partition (train/dev/test), mode
(repeat_current/base/correct/wrong/zero), psnr_db, ssim, lpips and
generation_seconds. Each metric already averages only generated future frames
of one window. Every sample must have exactly one row for every mode.

Optional expected_samples [{sample_id, route, partition}, ...] checks full
coverage. evaluation_contract declares observed_frame0_excluded,
paired_generation_seed, day_disjoint_partitions and
test_used_for_checkpoint_selection. Declarations are recorded, not independently
proven by a table of metrics. No model, GPU or generation code is imported.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
import platform
import shlex
import sys

import numpy as np


MODES = ("repeat_current", "base", "correct", "wrong", "zero")
PARTITIONS = ("train", "dev", "test")
METRICS = ("psnr_db", "ssim", "lpips", "generation_seconds")
GATE_COMPARATORS = ("base", "wrong", "zero")
DECLARATIONS = {"observed_frame0_excluded": True, "paired_generation_seed": True,
                "day_disjoint_partitions": True, "test_used_for_checkpoint_selection": False}


def _label(row, key):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{key} must be a nonempty string without surrounding whitespace")
    return value


def validate_rows(rows, expected_samples=None):
    """Reject ambiguous pairing before computing any aggregate or interval."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("rows must be a nonempty list")
    samples, route_partition = {}, {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be an object")
        sample_id, route, partition, mode = (_label(row, k) for k in ("sample_id", "route", "partition", "mode"))
        if partition not in PARTITIONS or mode not in MODES:
            raise ValueError(f"Unsupported partition/mode: {partition}/{mode}")
        if route in route_partition and route_partition[route] != partition:
            raise ValueError(f"Route crosses partitions: {route}")
        route_partition[route] = partition
        sample = samples.setdefault(sample_id, {"sample_id": sample_id, "route": route,
                                                "partition": partition, "modes": {}})
        if sample["route"] != route or sample["partition"] != partition:
            raise ValueError(f"Mismatched route/partition for sample: {sample_id}")
        if mode in sample["modes"]:
            raise ValueError(f"Duplicate pair: {sample_id}/{mode}")
        metrics = {}
        for metric in METRICS:
            value = row.get(metric)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"Nonfinite or nonnumeric {metric}: {sample_id}/{mode}")
            if metric == "generation_seconds" and value < 0:
                raise ValueError("generation_seconds cannot be negative")
            if metric == "ssim" and not -1.000001 <= value <= 1.000001:
                raise ValueError("SSIM must be in [-1,1]")
            metrics[metric] = float(value)
        sample["modes"][mode] = metrics
    for sample_id, sample in samples.items():
        missing = set(MODES) - set(sample["modes"])
        if missing:
            raise ValueError(f"Missing pairs for {sample_id}: {sorted(missing)}")
    if expected_samples is not None:
        if not isinstance(expected_samples, list) or not expected_samples:
            raise ValueError("expected_samples must be a nonempty list if supplied")
        expected = {}
        for row in expected_samples:
            if not isinstance(row, dict):
                raise ValueError("Each expected sample must be an object")
            sample_id, route, partition = (_label(row, k) for k in ("sample_id", "route", "partition"))
            if sample_id in expected:
                raise ValueError("Duplicate expected sample ID")
            if partition not in PARTITIONS:
                raise ValueError("Unsupported expected partition")
            expected[sample_id] = (route, partition)
        if set(expected) != set(samples):
            raise ValueError(f"Expected sample coverage mismatch; missing={sorted(set(expected)-set(samples))}, "
                             f"extra={sorted(set(samples)-set(expected))}")
        for sample_id, (route, partition) in expected.items():
            if (samples[sample_id]["route"], samples[sample_id]["partition"]) != (route, partition):
                raise ValueError(f"Expected sample route/partition mismatch: {sample_id}")
    return [samples[key] for key in sorted(samples)]


def route_bootstrap(route_values, samples=10000, seed=17):
    """Percentile interval of an equal-route mean; never resample frames/windows."""
    values = np.asarray(route_values, dtype=np.float64)
    if values.ndim != 1 or len(values) < 1 or not np.isfinite(values).all():
        raise ValueError("route_values must be a finite nonempty vector")
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 100:
        raise ValueError("At least 100 bootstrap replicates are required")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    # Seeded draws depend on sorted route order supplied by summarize_report.
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(samples, len(values)))
    distribution = values[draws].mean(axis=1)
    interval = np.quantile(distribution, [.025, .975], method="linear")
    return {"route_equal_mean": float(values.mean()), "route_bootstrap_95pct": interval.tolist(),
            "routes": len(values), "bootstrap_replicates": samples, "bootstrap_seed": seed,
            "resampling_unit": "complete route mean", "estimator": "equal weight per route",
            "positive_routes": int((values > 0).sum()), "negative_routes": int((values < 0).sum()),
            "zero_routes": int((values == 0).sum())}


def _mean_metrics(values):
    return {metric: float(np.mean([v[metric] for v in values])) for metric in METRICS}


def summarize_report(payload, bootstrap_samples=10000, seed=17, min_test_routes=4):
    if not isinstance(payload, dict):
        raise ValueError("Input report must be a JSON object containing rows")
    if isinstance(min_test_routes, bool) or not isinstance(min_test_routes, int) or min_test_routes < 4:
        raise ValueError("The exploratory gate requires at least four test routes")
    windows = validate_rows(payload.get("rows"), payload.get("expected_samples"))
    if not {"dev", "test"}.issubset({w["partition"] for w in windows}):
        raise ValueError("Both dev and held-out test partitions are required")
    partitions = {}
    for partition in PARTITIONS:
        selected = [w for w in windows if w["partition"] == partition]
        if not selected:
            continue
        grouped = defaultdict(list)
        for window in selected:
            grouped[window["route"]].append(window)
        routes = []
        for route in sorted(grouped):
            group = grouped[route]
            routes.append({"route": route, "windows": len(group),
                           "sample_ids": [w["sample_id"] for w in group],
                           "modes": {mode: _mean_metrics([w["modes"][mode] for w in group]) for mode in MODES}})
        result = {"windows": len(selected), "routes": len(routes),
                  "window_equal_means": {mode: _mean_metrics([w["modes"][mode] for w in selected]) for mode in MODES},
                  "route_equal_means": {mode: _mean_metrics([r["modes"][mode] for r in routes]) for mode in MODES},
                  "per_route": routes, "paired_correct_minus_comparator": {}}
        for comparator in ("repeat_current", *GATE_COMPARATORS):
            paired = {}
            for metric in METRICS:
                deltas = [r["modes"]["correct"][metric] - r["modes"][comparator][metric] for r in routes]
                estimate = route_bootstrap(deltas, samples=bootstrap_samples, seed=seed)
                estimate["per_route_delta"] = {r["route"]: value for r, value in zip(routes, deltas)}
                estimate["window_equal_mean"] = float(np.mean([
                    w["modes"]["correct"][metric] - w["modes"][comparator][metric] for w in selected]))
                estimate["favorable_direction"] = "negative" if metric in ("lpips", "generation_seconds") else "positive"
                paired[metric] = estimate
            result["paired_correct_minus_comparator"][comparator] = paired
        partitions[partition] = result

    test = partitions["test"]
    checks = []
    for comparator in GATE_COMPARATORS:
        for metric in ("lpips", "ssim"):
            estimate = test["paired_correct_minus_comparator"][comparator][metric]
            lower, upper = estimate["route_bootstrap_95pct"]
            favorable = upper < 0 if metric == "lpips" else lower > 0
            checks.append({"comparator": comparator, "metric": metric,
                           "correct_minus_comparator": estimate["route_equal_mean"],
                           "route_bootstrap_95pct": [lower, upper],
                           "required": "upper < 0" if metric == "lpips" else "lower > 0", "passed": bool(favorable)})
    sufficient_routes = test["routes"] >= min_test_routes
    numerical_passed = sufficient_routes and all(check["passed"] for check in checks)
    contract = payload.get("evaluation_contract", {})
    if not isinstance(contract, dict):
        raise ValueError("evaluation_contract must be an object")
    declaration_checks = {name: {"required": required, "reported": contract.get(name),
                                 "passed": type(contract.get(name)) is bool and contract[name] is required}
                          for name, required in DECLARATIONS.items()}
    declarations_passed = all(item["passed"] for item in declaration_checks.values())
    if not declarations_passed:
        status = "not_eligible_missing_or_conflicting_declarations"
    elif not sufficient_routes:
        status = "not_eligible_insufficient_test_routes"
    elif numerical_passed:
        status = "passes_this_run_exploratory_gate"
    else:
        status = "does_not_pass"
    repeat_checks = {}
    for metric in ("lpips", "ssim"):
        estimate = test["paired_correct_minus_comparator"]["repeat_current"][metric]
        lower, upper = estimate["route_bootstrap_95pct"]
        repeat_checks[metric] = {"correct_minus_repeat_current": estimate["route_equal_mean"],
                                "route_bootstrap_95pct": [lower, upper],
                                "interval_favorable": bool(upper < 0 if metric == "lpips" else lower > 0)}
    repeat_passed = all(value["interval_favorable"] for value in repeat_checks.values())
    condition_passed = bool(numerical_passed and declarations_passed)
    practical_passed = condition_passed and repeat_passed
    limitations = [
        "With four test routes, a route bootstrap interval is unstable; passing is only a provisional result for this run.",
        "Resampling observed routes does not measure training-seed variability, unseen-route coverage or correlation between routes recorded on the same day.",
        "These are six unadjusted 95% intervals used in a predeclared all-must-pass diagnostic, not a general statistical proof.",
        "Metric rows cannot establish absence of future leakage, day disjointness or test-based checkpoint selection; provenance declarations must be backed by the data and run records.",
        "A condition-use gate does not establish realism, driving safety, FSD equivalence or readiness for deployment."]
    if payload.get("expected_samples") is None:
        limitations.append("No expected_samples inventory was supplied; all present samples are completely paired, but entire omitted samples cannot be detected.")
    return {"schema": "miniworld-expanded-paired-summary-v1", "partitions": partitions,
            "aggregation": {"primary": "within-window future-frame metric, then mean windows within route, then equal-route mean",
                            "secondary": "equal-window mean", "pairing": "identical sample_id, route and partition across all five modes",
                            "bootstrap": "sample complete route means with replacement; preserve method/metric pairing",
                            "confidence": .95, "replicates": bootstrap_samples, "seed": seed},
            "coverage": {"windows": len(windows), "rows": len(payload["rows"]),
                         "expected_samples_verified": payload.get("expected_samples") is not None},
            "gate": {"status": status, "passed": condition_passed,
                     "scope": "condition usefulness only; practical quality has a separate gate",
                     "numerical_criteria_passed": bool(numerical_passed), "partition": "test",
                     "minimum_routes": min_test_routes, "observed_routes": test["routes"],
                     "criteria": checks, "declaration_checks": declaration_checks,
                     "rule": "All six LPIPS/SSIM route-bootstrap intervals for correct versus base/wrong/zero must be strictly favorable; at least four test routes and all provenance declarations required.",
                     "test_policy": "Never select checkpoints, training budgets or hyperparameters from this test result.",
                     "speed_policy": "Speed optimization is eligible only when both condition-use and practical-quality gates pass; time cannot compensate for failed quality."},
            "practical_quality_gate": {
                "passed": practical_passed,
                "status": "passes_this_run_exploratory_gate" if practical_passed else "does_not_pass",
                "rule": "Condition-use gate must pass and test correct-minus-repeat_current 95% route intervals must favor correct for both LPIPS and SSIM.",
                "condition_gate_passed": condition_passed, "repeat_current_comparisons_passed": repeat_passed,
                "scope": "provisional permission to investigate speed; not deployment readiness or general driving ability"},
            "speed_optimization_eligible": practical_passed,
            "repeat_current_diagnostic": repeat_checks, "evaluation_contract": contract,
            "per_window": windows, "limitations": limitations}


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text())
    report = summarize_report(payload, bootstrap_samples=args.bootstrap_samples, seed=args.seed)
    report.update({"created_utc": datetime.now(timezone.utc).isoformat(),
                   "command": shlex.join([sys.executable, *sys.argv]),
                   "input": str(args.input.resolve()), "input_sha256": digest(args.input),
                   "script_sha256": digest(Path(__file__)),
                   "environment": {"python": platform.python_version(), "numpy": np.__version__, "device": "cpu"}})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)
    print(json.dumps({"output": str(args.output), "gate": report["gate"], "coverage": report["coverage"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
