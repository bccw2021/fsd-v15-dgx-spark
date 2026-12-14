"""Read-only audit from saved RGB, flow and boxes. Run python3 -B -m V3.visibility.verify ARM."""
from __future__ import annotations

import argparse
from collections import defaultdict
import math
import os
from statistics import mean

os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
import numpy as np

from V3.evaluate import JOINT, ROOT, pixels, read, require, sha
from V3.viewer import digest

RUN = ROOT / "runs/v3-visibility-20261214"
MEMORY = ROOT / "runs/v3-memory-20261213"
SENSOR = ROOT / "runs/v3-turn-20261213/sensor"
FIXED = [369, 108, 416, 142]


def iou(a, b):
    def area(box):
        return (box[2] - box[0]) * (box[3] - box[1])
    intersection = math.prod(max(0, min(a[i + 2], b[i + 2]) - max(a[i], b[i])) for i in range(2))
    return intersection / (area(a) + area(b) - intersection)


def matches(real, predicted):
    edges = [(-iou(a["xyxy"], b["xyxy"]), i, j)
             for i, a in enumerate(real) for j, b in enumerate(predicted)]
    found, used = set(), set()
    for d, i, j in sorted(edges):
        if d <= -.5 and i not in found and j not in used:
            found.add(i)
            used.add(j)
    return len(found)


def verify_window(root, row, ref, gen, report):
    arm, key = root.name, row["key"]
    path = root / key
    meta = read(path / "result.json")
    driver, control = (read(p / key / "driver.json") for p in (root, SENSOR))
    require(all(driver[k] == control[k] for k in ("scores", "selected", "trajectories", "camera", "heading",
                                                 "history_ids", "checkpoint_sha256", "seed", "joint")),
            f"{key} driving")
    require(meta["seed"] == 17 and driver["camera"]["yaw_right_deg"][1:] == row["request_deg"]
            and driver["cutoff_frame"] == row["cutoff"], f"{key} angle, seed or cutoff")
    shared = meta["trace"]["shared"]
    if "layer_updates" in shared:
        updates = shared["layer_updates"]
        require(updates == row["layer_updates"] and row["support"] == shared["retrieval"].get("support"),
                f"{key} layer evidence")
        if root.name == "layers" and (path / "object_weight.npy").is_file():
            weight = np.load(path / "object_weight.npy", allow_pickle=False)
            eligible = int(np.any(weight.reshape(2, 16, 2, 28, 2) > 0, axis=(2, 4)).sum())
            require(updates["eligible"] == eligible and updates["blocks_one_based"] == [10, 20, 30]
                    and updates["calls"] == len(updates["changed"]) == len(updates["mse_sum"]) == 12
                    and 0 < updates["max_relative_rms"] <= .11 and sum(updates["changed"]) > 0
                    and all(0 <= count <= eligible for count in updates["changed"]),
                    f"{key} layer interventions")
        elif root.name in ("bound", "object", "layers"):
            require(not updates, f"{key} unexpected layer transfer")
    truth = pixels(JOINT / "truth" / (key + ".npy"))
    clip = pixels(path / "rgb.npy")
    require(digest(truth) == ref["digest"] == row["truth_sha256"]
            and digest(clip) == gen["digest"] == row["rgb_sha256"]
            and digest(truth[0]) == row["input_sha256"], f"{key} RGB identity")
    with np.load(SENSOR / key / "masks.npz") as m, np.load(path / "masks.npz") as z:
        outside = m["outside"]
        require(np.array_equal(outside, z["outside"]), f"{key} changed scoring region")
    for t in range(8):
        err = np.abs(clip[t + 1].astype(np.float64) - truth[t + 1])
        image = row["images"][arm]["frames"][t]
        psnr = 10 * math.log10(255 ** 2 / max((err ** 2).mean(), 1e-12 * 255 ** 2))
        require(abs(err.mean() - image["mae"]) < 1e-8 and abs(psnr - image["psnr_db"]) < 1e-8,
                f"{key} frame {t + 1} image")
        edge = row["outside"]["frames"][t]
        require(outside[t].sum() == edge["pixels"] and (not edge["pixels"] or
                abs(err[outside[t]].mean() - edge["metrics"][arm]["mae"]) < 1e-8), f"{key} outside")
        a, b = ref["frames"][t], gen["frames"][t]
        f = report["frames"][t]
        mask = np.zeros_like(outside[t])
        for det in a:
            x, y, r, d = det["xyxy"]
            mask[int(y):math.ceil(d), int(x):math.ceil(r)] = True
        require(len(a) == f["real"] and len(b) == f["predicted"] and matches(a, b) == f["matched"]
                and mask.sum() == f["real_pixels"] and err[mask].sum() == f["sum_absolute_rgb"]
                and err[mask & outside[t]].sum() == f["sum_outside_rgb"], f"{key} vehicle frame {t + 1}")
    steps = [s["deg"] for s in row["flow"][arm]["steps"]]
    valid = None not in steps and row["flow"]["real"]["angles_deg"] is not None
    require(valid == (row["stats"][arm] is not None), f"{key} coverage")
    if valid:
        mae = abs(np.cumsum(steps) - row["request_deg"]).mean()
        require(abs(mae - row["stats"][arm]["tracking_mae_deg"]) < 1e-8, f"{key} tracking")
    sec = meta["seconds"]
    require(sec["total"] == row["seconds"][arm] == sec["observed_pipeline"] + sec["detector_cpu"],
            f"{key} timing")
    return sec


def trip_mean(windows, metric):
    routes = defaultdict(list)
    for row in windows:
        values = [v for v in metric(row) if v is not None]
        if values:
            routes[row["route"]].append(mean(values))
    return mean(mean(group) for group in routes.values()) if routes else None


def compare(data, vehicles, ref, hard):
    arm = data["arm"]
    curves = [r for r in data["windows"] if r["key"].startswith("curve-")]
    pair = data["groups"]["curves"]["comparisons"][ref]
    own, base = [{w["key"] for w in curves if w["stats"][name] is not None} for name in (arm, ref)]
    require(len(curves) == 24 and set(pair["valid_keys"]) == own & base
            and sorted(base - own) == pair["lost_keys"] and sorted(own - base) == pair["recovered_keys"],
            f"{ref} unpaired angles")
    common = [w for w in curves if w["key"] in own & base]

    def measures(name):
        def image(metric):
            return trip_mean(curves, lambda w: [f[metric] for f in w["images"][name]["frames"]])
        outside = trip_mean(curves, lambda w: [f["metrics"][name]["mae"]
                                               for f in w["outside"]["frames"] if f["pixels"]])
        yaw = trip_mean(common, lambda w: [w["stats"][name]["tracking_mae_deg"]])
        return image("lpips"), image("ssim"), outside, yaw

    a, b = measures(arm), measures(ref)
    checks = dict(lpips=a[0] < b[0], ssim=a[1] >= b[1], outside=a[2] < b[2],
                  yaw=a[3] <= b[3] if common else None, coverage=base <= own)
    checks["passed"] = all(checks.values()) if common else False
    acceptance = data["acceptance"][ref]
    require(checks == pair["checks"] == acceptance["gates"], f"{ref} curve gates")

    def right(report):
        rows = [w for w in report["windows"] if w["key"].startswith("curve-") and w["angle"] > 13.61]
        require(len(rows) == 5, "large-right count")
        colour = trip_mean(rows, lambda w: [f["sum_absolute_rgb"] / (3 * f["real_pixels"])
                                           for f in w["frames"] if f["real_pixels"]])
        recall = trip_mean(rows, lambda w: [f["matched"] / f["real"] for f in w["frames"] if f["real"]])
        stored = report["groups"]["large_right"]["route_mean"]
        require(abs(colour - stored["mae"]["mean"]) < 1e-8
                and abs(recall - stored["recall"]["mean"]) < 1e-8, "right-turn trip averaging")
        return colour, recall

    colour, recall = right(vehicles)
    old_colour, old_recall = right(read(MEMORY / "vehicles" / f"{ref}-scores.json"))
    passed = checks["passed"] and colour < old_colour and recall >= old_recall and recall > 0 and hard >= .5
    require(acceptance["right_color"] == (colour < old_colour) and acceptance["right_match"] == (recall >= old_recall)
            and acceptance["example"] == (hard >= .5) and acceptance["passed"] == passed, f"{ref} acceptance")
    return passed


def verify(arm):
    require(arm.isidentifier(), "expected an arm name")
    root = RUN / arm
    data = read(root / "metrics.json")
    boxes = read(RUN / "vehicles" / f"{arm}-boxes.json")
    cars = read(RUN / "vehicles" / f"{arm}-scores.json")
    truth = read(MEMORY / "vehicles/truth-boxes.json")
    require(data["arm"] == boxes["side"] == cars["arm"] == arm
            and not any(o["partial"] for o in (data, boxes, cars)), "expected complete evidence")
    require(all(sha(ROOT / f) == value for f, value in data["source_sha256"].items()), "changed sources")
    rows = {w["key"]: w for w in data["windows"]}
    vehicles = {w["key"]: w for w in cars["windows"]}
    require(data["driver_matches_V3"] == len(rows) == len(data["windows"]) == 47
            and rows.keys() == vehicles.keys() == boxes["windows"].keys() == truth["windows"].keys()
            and len(data["groups"]["original"]["keys"]) == 23, "unpaired scope")
    times = []
    for key, row in rows.items():
        require(all(sha(root / key / f) == v for f, v in data["files_sha256"][key].items()), f"{key} files")
        times.append(verify_window(root, row, truth["windows"][key], boxes["windows"][key], vehicles[key]))
    for stage in ("total", "detector_cpu", "observed_pipeline"):
        seconds = [t[stage] for t in times]
        reported = data["stages_s"][arm][stage]
        require(np.allclose(np.percentile(seconds, [50, 95]), [reported["median"], reported["p95"]]),
                f"{stage} percentile")
    require(sum(t["total"] < .8 for t in times) == data["latency_s"][arm]["within_horizon"], "deadline count")
    last = boxes["windows"]["curve-01"]["frames"][-1]
    hard = max((iou(FIXED, b["xyxy"]) for b in last if b["score"] >= .35), default=0.)
    require(cars["example"]["8"]["xyxy"] == FIXED and abs(hard - cars["example"]["8"]["generated_best_iou"]) < 1e-8
            and cars["example_success"] == (hard >= .5), "fixed last-frame IoU")
    gates = {name: compare(data, cars, name, hard) for name in ("sensor", "guard")}
    print(arm, "verified", len(rows), "windows", len(rows) * 8, "frames, curve-01 IoU", hard, "passes", gates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm")
    verify(parser.parse_args().arm)
