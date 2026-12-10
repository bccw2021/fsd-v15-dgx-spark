"""Independent saved-artifact checks for the CPU old-dev geometry diagnostic."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/miniworld-optimize-20261207/geometry-diagnostic"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    checks = 0
    def check(value, message):
        nonlocal checks
        if not value:
            raise AssertionError(message)
        checks += 1
    plan = json.loads((OUT / "plan.json").read_text())
    metrics = json.loads((OUT / "metrics.json").read_text())
    environment = json.loads((OUT / "environment.json").read_text())
    check(metrics["status"] == "complete", "Completed metric artifact")
    for key, filename in (("plan_sha256", "plan.json"), ("environment_sha256", "environment.json"),
                          ("metric_identity_sha256", "metric-identity.json"), ("rows_sha256", "rows.jsonl")):
        check(metrics[key] == digest(OUT / filename), "Result-bound " + filename)
    for name, expected in metrics["source_sha256"].items():
        check(digest(ROOT / name) == expected == plan["source_sha256"][name], "Source identity " + name)
    check(environment["device"] == "cpu" and environment["cuda_available"] is False and environment["cuda_visible_devices"] == "", "Explicit CPU-only runtime")
    manifest = json.loads((ROOT / "runs/miniworld-motion-20261207/data/manifest.json").read_text())
    dev = {row["sample_id"]: row for row in manifest["samples"] if row["eval_partition"] == "dev"}
    check(set(plan["sample_ids"]) == set(dev) and len(dev) == 16, "Old dev membership")
    rows = metrics["rows"]
    by_key = {(row["sample_id"], row["translation_gain"]): row for row in rows}
    check(len(rows) == len(by_key) == 80, "All unique 16x5 rows")
    check(set(by_key) == {(sid, gain) for sid in dev for gain in plan["translation_gains"]}, "Complete predeclared grid")
    check([json.loads(line) for line in (OUT / "rows.jsonl").read_text().splitlines()] == rows, "JSONL/metrics row equality")
    for row in rows:
        check(row["partition"] == "dev" and row["route"] == dev[row["sample_id"]]["route"], "Row partition identity")
        check(row["evaluated_frame_indices"] == list(range(1, 9)), "Only eight future frames scored")
        meta = row["renderer_metadata"]
        check(meta["query_offsets_s"] == [i/10 for i in range(9)], "Configured query times")
        check(meta["depth_scale"] == 1 and row["depth_scale"] == 1 and meta["translation_gain"] == row["translation_gain"], "Declared geometric scales")
        check(meta["speed_timestamp_s"] <= meta["cutoff_timestamp_s"]+1e-6 and -.000001 <= meta["speed_age_s"] <= .100001, "Causal CAN deadline")
        for key in ("psnr_db", "lpips", "ssim"):
            check(np.isfinite(row[key]) and abs(row[key]-np.mean(row[key+"_per_frame"])) < 1e-12, "Per-frame metric mean")
    for summary in metrics["summaries"]:
        selected = [row for row in rows if row["translation_gain"] == summary["translation_gain"]]
        by_route = defaultdict(list)
        for row in selected:
            by_route[row["route"]].append(row)
        for key in ("psnr_db", "ssim", "lpips", "future_valid_fraction", "renderer_seconds"):
            expected = np.mean([np.mean([row[key] for row in values]) for values in by_route.values()])
            check(abs(expected-summary["equal_route_mean"][key]) < 1e-12, "Equal-route aggregate")
    selected = min(metrics["summaries"], key=lambda row: (row["equal_route_mean"]["lpips"], row["translation_gain"]))
    check(selected["translation_gain"] == metrics["selected_translation_gain"], "Predeclared selection policy")
    preview_ids = {min(sid for sid in dev if dev[sid]["route"] == route) for route in {row["route"] for row in dev.values()}}
    check({row["sample_id"] for row in metrics["artifacts"]} == preview_ids, "Preselected per-route previews")
    for artifact in metrics["artifacts"]:
        check(digest(OUT / artifact["file"]) == artifact["sha256"], "Preview artifact hash")
    maximum_psnr_error = 0.
    for sid in sorted(preview_ids):
        raw_path = ROOT / "runs/miniworld-motion-20261207/data" / dev[sid]["file"]
        check(digest(raw_path) == dev[sid]["sha256"], "Raw sample source hash")
        with np.load(OUT / f"{sid}-frames.npz", allow_pickle=False) as saved, np.load(raw_path, allow_pickle=False) as original:
            truth = saved["truth"]
            check(np.array_equal(truth, original["rgb"]), "Saved truth equals original RGB")
            for gain in plan["translation_gains"]:
                name = "geometry_" + f"{gain:g}".replace(".", "p")
                prediction, raw, valid = saved[name], saved[name+"_raw"], saved[name+"_valid"]
                check(prediction.shape == truth.shape == (9, 256, 448, 3) and prediction.dtype == np.uint8, "Frame shape/dtype")
                check(valid.shape == (9, 256, 448) and valid.dtype == np.bool_, "Validity shape/dtype")
                check(np.array_equal(prediction[0], truth[0]), "Observed seed exact")
                check(np.array_equal(prediction, np.where(valid[..., None], raw, truth[0][None])), "Explicit current-pixel hole fill")
                if gain == 0:
                    check(np.array_equal(prediction, np.repeat(truth[:1], 9, axis=0)) and valid.all(), "Zero gain exact repeat baseline")
                row = by_key[sid, gain]
                check(abs(valid[1:].mean()-row["future_valid_fraction"]) < 1e-12, "Saved coverage mean")
                check(np.allclose(valid.mean((1, 2)), row["renderer_metadata"]["valid_fraction_by_frame"], rtol=0, atol=1e-12), "Saved per-frame coverage")
                a, b = prediction.astype(np.float32)/255, truth.astype(np.float32)/255
                mse = ((a[1:].astype(np.float64)-b[1:])**2).mean((1, 2, 3))
                psnr = -10*np.log10(np.maximum(mse, 1e-12))
                error = float(np.max(np.abs(psnr-row["psnr_db_per_frame"])))
                maximum_psnr_error = max(maximum_psnr_error, error)
                check(error < 1e-10, "Independent PSNR from stored frames")
    unit = subprocess.run([sys.executable, str(ROOT / "tests/test_miniworld_geometry_prior.py")], text=True, capture_output=True)
    check(unit.returncode == 0 and "Ran 16 tests" in unit.stderr and "OK" in unit.stderr, "All geometry CPU tests pass")
    result = {"status": "passed", "checks": checks, "unit_tests": 16, "max_independent_psnr_error_db": maximum_psnr_error,
              "audit_source_sha256": digest(__file__), "test_source_sha256": digest(ROOT / "tests/test_miniworld_geometry_prior.py"),
              "metrics_sha256": digest(OUT / "metrics.json"), "command": "python3 scripts/audit_miniworld_geometry.py",
              "scope": "All 80 metadata/metric rows and hashes; all four per-route preview NPZ files; saved truth, masks/fill, seed, zero gain, PSNR and route aggregation; 16 renderer/causality CPU tests.",
              "unit_test_output": unit.stdout+unit.stderr}
    (OUT / "audit.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
