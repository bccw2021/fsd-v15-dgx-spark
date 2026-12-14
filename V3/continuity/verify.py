"""Read-only audit of saved predictions and detections. Run python3 -B -m V3.continuity.verify ARM [--partial]."""
from __future__ import annotations

import argparse
from collections import Counter
import math
import os

os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                  OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")

import numpy as np

from V3.evaluate import ROOT, read, require, sha
from V3.visibility import verify as prior
from V3.visibility.verify import trip_mean
from . import score as s


def check_schedule(row, meta, manifest):
    """Derive the schedule from the number of steps, without running Torch or the predictor."""
    key, method = row["key"], row["method"]
    count = manifest["steps"]
    n = count[key] if isinstance(count, dict) else count
    require(n in (2, 3, 4) and n == method["steps"] and method == meta["trace"]["method"]
            and meta["checkpoint"] == "onpolicy_epoch_5.safetensors", f"{key} wrong method")
    sigma = 1. - np.arange(n) / n
    expected = 5000. * sigma / (1 + 4 * sigma)
    # Each request has two groups of 3 x 16 x 28 tokens. Each complex pair
    # occupies 16 B for query/key rotation and 8 B for value/output rotation.
    bytes_per_block = (2 * 3 * 16 * 28) * (1536 // 2) * (16 + 8)
    require(len(method["times"]) == n and np.allclose(method["times"], expected, atol=1e-4, rtol=0)
            and method["cache_scope"] == "one forecast" and method["static_modules"] == 4 + 30 * 6
            and method["blocks"] == 30 and method["rotation"] == "fused"
            and method["rotation_bytes"] == 30 * bytes_per_block,
            f"{key} changed sampling schedule or rotation cache")
    if manifest.get("arm") in ("balance", "arc", "drift", "stable"):
        large = abs(row["request_deg"][-1]) > s.cars.LIMIT
        require(n == (4 if large else 2), f"{key} non-causal step selection")
        if not large:
            readout = row["readout"]
            require(readout["mode"] == "half strength within crop" and 0 <= readout["mean"]
                    <= readout["high"] <= .5, f"{key} invalid half-strength readout")


def check_identity(row):
    """Bind every projected vehicle to one trusted, time-ordered local history."""
    track, key = row["tracking_input"], row["key"]
    if "identity" not in track:
        return
    ids = read(s.RUN / "ids" / f"{key}.json")
    trusted = {t["id"]: t for t in ids["tracks"] if t["trusted"]}
    used = set()
    for proposal in track["proposals"]:
        name = proposal["id"]
        require(name in trusted and name not in used, f"{key} untrusted or duplicate vehicle")
        used.add(name)
        source = trusted[name]
        recorded = proposal["memory"]["history"]
        require(source["box"] == proposal["box"] and 0 < len(recorded) == len(source["history"]) <= 3,
                f"{key} mismatched vehicle observation")
        prev = 0
        for before, actual in zip(source["history"], recorded, strict=True):
            lag = before["lag"]
            require(prev < lag <= 3 and lag == actual["lag"]
                    and actual["frame"] == before["frame"] == ids["frame_ids"][-1-lag] < row["cutoff"]
                    and before["time_s"] == ids["times"][-1-lag] < ids["times"][-1]
                    and max(map(abs, before["fb_error"])) <= 2 and actual["used"] >= 0,
                    f"{key} invalid vehicle history")
            prev = lag


def right_measures(rows, stored):
    right = [w for w in rows if w["key"].startswith("curve-") and w["angle"] > 13.61]
    require(stored["keys"] == [w["key"] for w in right], "large-right cohort")
    colour = trip_mean(right, lambda w: [f["sum_absolute_rgb"] / (3 * f["real_pixels"])
                                         for f in w["frames"] if f["real_pixels"]])
    recall = trip_mean(right, lambda w: [f["matched"] / f["real"] for f in w["frames"] if f["real"]])
    for name, value in (("mae", colour), ("recall", recall)):
        actual = stored["route_mean"][name]["mean"]
        require(actual == value or (None not in (actual, value) and abs(actual - value) < 1e-8),
                f"large-right {name} route mean")
    for item in ("real", "matched", "predicted"):
        require(stored["pooled"][item] == sum(f[item] for w in right for f in w["frames"]),
                f"large-right {item} count")
    return colour, recall


def compare(data, report, name, hard):
    arm, partial = data["arm"], data["partial"]
    curves = [w for w in data["windows"] if w["key"].startswith("curve-")]
    base = read(s.OBJECT_SCORES if name == "object" else s.vis.VEHICLES / f"{name}-scores.json")
    keys = set(data["keys"])
    ref = [w for w in base["windows"] if w["key"] in keys]
    a = right_measures(report["windows"], report["groups"]["large_right"])
    b = right_measures(ref, report["references"][name]["large_right"])
    decision = data["acceptance"][name]
    if partial:
        require(decision == dict(eligible=False, passed=None), "partial acceptance")
    if not curves:
        require(partial, "missing curve windows")
        return
    pair = data["groups"]["curves"]["comparisons"][name]
    own, old = [{w["key"] for w in curves if w["stats"][x] is not None} for x in (arm, name)]
    require(set(pair["valid_keys"]) == own & old and sorted(old - own) == pair["lost_keys"]
            and sorted(own - old) == pair["recovered_keys"] and pair["eligible"] == (not partial),
            f"{name} inconsistent angular coverage")
    common = [w for w in curves if w["key"] in own & old]

    def measures(label):
        def image(metric):
            return trip_mean(curves, lambda w: [f[metric] for f in w["images"][label]["frames"]])
        outside = trip_mean(curves, lambda w: [f["metrics"][label]["mae"]
                                               for f in w["outside"]["frames"] if f["pixels"]])
        yaw = trip_mean(common, lambda w: [w["stats"][label]["tracking_mae_deg"]])
        return image("lpips"), image("ssim"), outside, yaw

    u, v = measures(arm), measures(name)
    checks = dict(lpips=u[0] < v[0], ssim=u[1] >= v[1], coverage=old <= own,
                  outside=u[2] < v[2] if u[2] is not None else None, yaw=u[3] <= v[3] if common else None)
    checks["passed"] = None if partial else all(checks.values())
    require(pair["checks"] == checks, f"{name} curve checks")
    if partial:
        return
    expected = dict(gates=checks, lost=sorted(old - own), recovered=sorted(own - old), matched=len(common),
                    right_color=a[0] < b[0], right_match=a[1] >= b[1], valid_matches=a[1] > 0,
                    example_iou=hard, example=hard >= .5)
    expected["passed"] = all((checks["passed"], a[0] < b[0], a[1] >= b[1], a[1] > 0, hard >= .5))
    require(decision == expected, f"{name} acceptance")
    if name == "object":
        speed = data["speed_vs_object"]["passed"]
        require(data["strict_vs_object"] == dict(speed=speed, recall_improved=a[1] > b[1],
                passed=all((speed, a[1] > b[1], expected["passed"]))), "strict object acceptance")


def timing(data, times, base):
    arm = data["arm"]
    stages = data["stages_s"]
    for label, rows in ((arm, times), ("object", base)):
        for stage in ("total", "flashrender", "detector_cpu", "observed_pipeline"):
            values = [w[stage] for w in rows]
            report = stages[label][stage]
            require(np.allclose(np.percentile(values, [50, 95]), [report["median"], report["p95"]],
                                rtol=0, atol=1e-10), f"{label} {stage} percentile")
        latency = data["latency_s"][label]
        require(sum(t["total"] < .8 for t in rows) == latency["within_horizon"]
                and all(latency[k] == stages[label]["total"][k] for k in ("median", "p95", "mean")),
                f"{label} horizon counts")
    a, b = stages[arm], stages["object"]
    speed = dict(total=a["total"]["median"] < b["total"]["median"],
                 flashrender=a["flashrender"]["median"] < b["flashrender"]["median"],
                 p95=a["total"]["p95"] <= b["total"]["p95"])
    speed["passed"] = None if data["partial"] else all(speed.values())
    require(data["speed_vs_object"] == speed, "speed verdict")


def verify(arm, partial=False):
    root = s.arm_path(arm)
    dest, det, scores = s.paths(arm, partial)
    data, boxes, report = (read(p) for p in (dest, det, scores))
    truth = read(s.vis.VEHICLES / "truth-boxes.json")
    require(data["arm"] == boxes["side"] == report["arm"] == arm and data["eligible"] == (not partial)
            and all(p["partial"] == partial for p in (data, boxes, report)), "unexpected replay state")
    require(report["pred_boxes_sha"] == sha(det) and report["reference_boxes_sha"] ==
            sha(s.vis.VEHICLES / "truth-boxes.json") and report["model"] == boxes["model"]
            == dict(truth["model"], threads=2), "unpaired detection sources")
    files, manifest = s.scope(root, partial, data["keys"])
    require(data["files_sha256"] == files and data["inference"] == manifest, "changed manifest or predictions")
    prev = s.old.archive(files)
    refs, sealed, _ = s.controls(prev)
    source = data["source_sha256"]
    require(all(source[k] == v for k, v in sealed.items()) and
            all(sha(ROOT / k) == v for k, v in source.items()), "changed sources")
    rows, vehicles = ({w["key"]: w for w in p["windows"]} for p in (data, report))
    expected = [w["key"] for w in prev["windows"] if w["key"] in files]
    require(data["driver_matches_V3"] == data["n_windows"] == len(data["windows"]) == len(report["windows"])
            == len(rows) == len(files) and list(rows) == data["keys"] == expected
            and rows.keys() == vehicles.keys() == boxes["windows"].keys() <= truth["windows"].keys()
            and data["n_routes"] == len({w["route"] for w in rows.values()})
            and data["future_frames"] == len(rows) * 8, "unpaired replay scope")
    for group, count in (("original", 23), ("curves", 24), ("right", 12), ("large_right", 5)):
        keys = data["groups"][group]["keys"]
        require(keys == report["groups"][group]["keys"] and (partial or len(keys) == count),
                f"{group} group membership")
    times, base = [], []
    for key, row in rows.items():
        meta = read(root / key / "result.json")
        check_schedule(row, meta, manifest)
        s.check_case(root / key, row, prev["protocol"]["K"])
        check_identity(row)
        expected = row.copy()
        s.check_inputs(root, expected, refs, sealed)
        require(row == expected and row["trajectory"] == refs["object"][1][key]["trajectory"],
                f"{key} altered tracking or trajectory")
        for name in s.CONTROLS:
            earlier = refs[name][1][key]
            require(all(row[field][name] == earlier[field][name] for field in ("images", "stats", "flow", "seconds"))
                    and read(refs[name][0] / key / "result.json")["trace"]["camera_hashes"]
                    == meta["trace"]["camera_hashes"], f"{key} changed control {name}")
        times.append(prior.verify_window(root, row, truth["windows"][key], boxes["windows"][key], vehicles[key]))
        base.append(refs["object"][1][key]["stages_s"]["object"])
    timing(data, times, base)
    hard = None
    if "curve-01" in rows:
        last = boxes["windows"]["curve-01"]["frames"][-1]
        hard = max((prior.iou(prior.FIXED, b["xyxy"]) for b in last if b["score"] >= .35), default=0.)
        case = report["example"]["8"]
        require(case["xyxy"] == prior.FIXED and math.isclose(hard, case["generated_best_iou"], abs_tol=1e-9)
                and report["example_success"] == (hard >= .5), "fixed last-frame IoU")
    else:
        require(partial and not report["example"] and report["example_success"] is None, "unexpected hard case")
    for name in s.CONTROLS:
        compare(data, report, name, hard)
    print(arm, "verified", len(rows), "windows", len(rows)*8, "frames",
          dict(Counter(w["method"]["steps"] for w in rows.values())), "curve-01 IoU", hard,
          "passes", {k: v["passed"] for k, v in data["acceptance"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm")
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    verify(args.arm, args.partial)
