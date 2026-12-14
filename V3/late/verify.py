"""Read-only audit of paired RGB, timestamps, motion and detections. python3 -B -m V3.late.verify ARM [--partial]."""
from __future__ import annotations

import argparse
from collections import Counter
import math

from . import score as s
from V3.continuity import verify as continuity
from V3.visibility import verify as old
from V3.evaluate import ROOT, read, require, sha, pixels

import numpy as np


def paired_window(root, row, ref, refs, manifest, sealed):
    key = row["key"]
    baseline = refs["stable"][1][key]
    meta = read(root / key / "result.json")
    reference = read(s.STABLE / key / "result.json")
    require(all(sha(s.STABLE / key / name) == v for name, v in ref["files_sha256"][key].items()),
            f"{key} modified stable prediction")
    continuity.check_schedule(row, meta, manifest)
    s.c.check_case(root / key, row, ref["protocol"]["K"])
    continuity.check_identity(row)
    fresh = row.copy()
    s.c.check_inputs(root, fresh, refs, sealed)
    require(fresh == row and all(row[k] == baseline[k] for k in
            ("key", "route", "source", "cutoff", "input_sha256", "truth_sha256", "trajectory",
             "request_deg", "method", "gate_applied")), f"{key} changed observations or trajectory")
    require(all(meta["trace"][k] == reference["trace"][k] for k in
                ("noise_sha256", "clip_sha256", "camera_hashes", "source_c2w_m", "target_c2w_m")),
            f"{key} changed conditioning controls")
    for field in ("images", "flow", "stats", "seconds", "stages_s"):
        require(row[field]["stable"] == baseline[field]["stable"], f"{key} changed stable {field}")
    track = row["tracking_input"]
    require(track.get("identity") == baseline["tracking_input"].get("identity"),
            f"{key} changed identity packet")
    if not row["gate_applied"]:
        require(np.array_equal(pixels(root / key / "rgb.npy"), pixels(s.STABLE / key / "rgb.npy")),
                f"{key} changed small-turn pixels")
    return meta["seconds"]


def timing(group, rows, arm):
    for name in (arm, "stable"):
        recorded = group["stages_s"][name]
        for phase in ("total", "flashrender", "observed_pipeline", "detector_cpu"):
            values = [r["stages_s"][name][phase] for r in rows]
            require(np.allclose([recorded[phase][k] for k in ("median", "p95")],
                                np.percentile(values, [50, 95]), rtol=0, atol=1e-10), f"{name} {phase} timing")
        latency = group["latency_s"][name]
        require(all(latency[k] == recorded["total"][k] for k in ("median", "p95", "mean"))
                and latency["within_horizon"] == sum(w["seconds"][name] < .8 for w in rows),
                f"{name} horizon count")


def verify_metrics(data, rows, refs):
    arm = data["arm"]
    active = [w for w in rows if w["gate_applied"]]
    require(data["active"] == [w["key"] for w in active] and len(active) == 7, "missing large turns")
    timing(data, rows, arm)
    timing(data["groups"]["large"], active, arm)
    for name, group in [("all", data), *data["groups"].items()]:
        subset = [w for w in rows if w["key"] in group["keys"]]
        computed = s.c.summary(subset, arm, refs, data["partial"])
        require(all(group[k] == v for k, v in computed.items()), f"{name} inconsistent aggregates")
        if not subset:
            continue
        pair = group["comparisons"]["stable"]
        a, b = ({w["key"] for w in subset if w["stats"][label] is not None}
                for label in (arm, "stable"))
        require(set(pair["valid_keys"]) == a & b and pair["lost_keys"] == sorted(b - a)
                and pair["recovered_keys"] == sorted(a - b), f"{name} unpaired tracking")
        for label in (arm, "stable"):
            for metric in ("lpips", "ssim", "mae"):
                mean = old.trip_mean(subset, lambda w: [f[metric] for f in w["images"][label]["frames"]])
                require(math.isclose(mean, group["route_mean"]["images"][label][metric], abs_tol=1e-10),
                        f"{name} {label} {metric} route mean")
            outside = old.trip_mean(subset, lambda w: [f["metrics"][label]["mae"]
                                                       for f in w["outside"]["frames"] if f["pixels"]])
            if outside is not None:
                require(math.isclose(outside, group["outside"]["route_mean"][label]["mae"], abs_tol=1e-10),
                        f"{name} {label} outside route mean")


def verify_cars(report, boxes, rows):
    keys = {w["key"] for w in rows}
    base = read(s.SCORES)
    earlier = [w for w in base["windows"] if w["key"] in keys]
    require(report["references"]["stable"] == dict(**s.vis.vehicle_groups(earlier), example=base["example"]),
            "unpaired stable vehicle scores")
    require(all(w["summary"] == s.cars.aggregate(w["frames"]) for w in report["windows"])
            and s.vis.vehicle_groups(report["windows"]) == report["groups"], "altered vehicle aggregates")
    continuity.right_measures(report["windows"], report["groups"]["large_right"])
    continuity.right_measures(earlier, report["references"]["stable"]["large_right"])
    last = boxes["windows"]["curve-01"]["frames"][-1]
    hard = max((old.iou(old.FIXED, b["xyxy"]) for b in last if b["score"] >= .35), default=0.)
    case = report["example"]["8"]
    require(case["xyxy"] == old.FIXED and math.isclose(hard, case["generated_best_iou"], abs_tol=1e-9)
            and report["example_success"] == (hard >= .5), "changed manual last-frame box")
    return hard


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
    ref = s.stable()
    files, manifest = s.scope(root, partial, ref)
    require(data["files_sha256"] == files and data["inference"] == manifest, "changed manifest or predictions")
    prev = s.old.archive(files)
    refs, sealed = s.controls(prev, ref)
    rows, vehicles = ({w["key"]: w for w in p["windows"]} for p in (data, report))
    expected = ref["active"] if partial else ref["keys"]
    require(data["driver_matches_V3"] == data["n_windows"] == len(data["windows"]) == len(report["windows"])
            == len(rows) == len(files) and list(rows) == data["keys"] == expected
            and rows.keys() == vehicles.keys() == boxes["windows"].keys() <= truth["windows"].keys()
            and data["n_routes"] == len({w["route"] for w in rows.values()})
            and data["future_frames"] == len(rows) * 8, "unpaired replay scope")
    for group, count in (("original", 23), ("curves", 24), ("right", 12), ("large_right", 5)):
        expected = [key for key in ref["groups"][group]["keys"] if key in rows]
        require(expected == data["groups"][group]["keys"] == report["groups"][group]["keys"]
                and (partial or len(expected) == count), f"{group} scope")
    require(data["groups"]["large"]["keys"] == ref["active"], "changed seven-window group")
    for key, row in rows.items():
        seconds = paired_window(root, row, ref, refs, manifest, sealed)
        old.verify_window(root, row, truth["windows"][key], boxes["windows"][key], vehicles[key])
        require(all(row["stages_s"][arm][k] == v for k, v in seconds.items())
                and vehicles[key]["route"] == row["route"] and vehicles[key]["angle"] == row["request_deg"][-1],
                f"{key} unpaired timing or vehicle group")
    source = data["source_sha256"]
    require(all(source[k] == v for k, v in sealed.items()) and
            all(sha(ROOT / k) == v for k, v in source.items()), "changed sources")
    verify_metrics(data, list(rows.values()), refs)
    hard = verify_cars(report, boxes, list(rows.values()))
    print(arm, "verified", len(rows), "windows", len(rows)*8, "frames", data["n_routes"], "routes",
          dict(Counter(w["method"]["steps"] for w in rows.values())), "curve-01 IoU", hard)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm")
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    verify(args.arm, args.partial)
