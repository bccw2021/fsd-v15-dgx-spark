"""CPU audit only, after inference. Run python3 -B -m V3.visibility.score ARM [--partial] [--check]."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import re

# Also apply when launched outside the training container without a wrapper.
os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                  OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")

import numpy as np

from V3 import evaluate as e
from V3.evaluate import pixels, read, require, sha
from V3.memory import score as memory, vehicle_score as cars
from V3.memory import vehicle_detector, vehicle_labels, vehicle_replay
from V3.revision import score as old
from V3.turn import score as turn
from V3.viewer import digest

RUN = e.ROOT / "runs/v3-visibility-20261214"
VEHICLES = memory.RUN / "vehicles"
GUARD = memory.RUN / "guard"
CONTROLS = ("sensor", "guard")
SEALED = {
    GUARD / "metrics.json": "5d31a51e89d5a407b49f25aa9e8779df56603252945375d70ea5e4b72646db8b",
    VEHICLES / "truth-boxes.json": "a4c63d43ce3b8aa36bb4c5c8add0bad15199b5977ce7936407f9e5649ef84eba",
    VEHICLES / "sensor-scores.json": "cee88fd4e0d3f98e0203e64189c47115b4d6a5977eefc07b5ced1099e605fc6a",
    VEHICLES / "guard-scores.json": "054327e2a36f652830120c09da13b611e26c7f27aa5402473c4b95308f32f608",
}


def snapshot(root, keys):
    files = {}
    for key in sorted(keys):
        folder = root / key
        names = [*e.FILES, "K.npy", "masks.npz", "draft.npy", "source_ids.npy"]
        names.extend(sorted(p.name for p in folder.glob("*.npy") if p.name not in names))
        files[key] = {name: sha(folder / name) for name in names}
    return files


def scope(root, partial):
    keys = {p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")
            and p.name not in ("viewer", "viewer-images")}
    require(0 < len(keys) <= 47, f"{root}: no completed windows or unexpected directories")
    require(sha(GUARD / "metrics.json") == SEALED[GUARD / "metrics.json"], "changed guard baseline")
    active = set(read(GUARD / "metrics.json")["active"])
    if partial:
        keys &= active
        require(keys, "no completed large-turn windows yet")
        first = read(root / min(keys) / "result.json")
        manifest = dict(code=first["code"], tuning=first["tuning"])
    else:
        manifest = read(RUN / f"{root.name}-complete.json")
        require(manifest["arm"] == root.name and len(keys) == len(manifest["keys"]) == 47
                and keys == set(manifest["keys"]), "expected all 47 sealed predictions")
    require(manifest["code"], "missing inference code hashes")
    tuning = manifest["tuning"]
    require(tuning["step"] == 50 and tuning["sha256"] == sha(memory.RUN / "fit/adapter.pt")
            and tuning["gate_sha"] == sha(memory.RUN / "readout/gate.pt"), "changed frozen camera or gate")
    if "track_sha" in tuning:
        require(tuning["track_sha"] == sha(RUN / "trackfit/track.pt"), "changed tracking weights")
    for path, value in manifest["code"].items():
        require(not Path(path).is_absolute() and ".." not in Path(path).parts
                and sha(e.ROOT / path) == value, f"changed inference code {path}")
    files = snapshot(root, keys)
    for key in keys:
        meta = read(root / key / "result.json")
        require(meta["code"] == manifest["code"] and meta["tuning"] == manifest["tuning"]
                and meta["key"] == key and meta["seed"] == 17, f"{key} mixed replay")
    return files, manifest


def controls(prev):
    refs, hashes = memory.controls("long", prev, set(prev["keys"]))  # sensor and aligned
    for path, value in SEALED.items():
        require(sha(path) == value, f"changed reference {path}")
        hashes[str(path.relative_to(e.ROOT))] = value
    guard = read(GUARD / "metrics.json")
    table = {w["key"]: w for w in guard["windows"]}
    require(guard["driver_matches_V3"] == len(table) == len(guard["windows"]) == 47
            and table.keys() == set(prev["keys"]) and guard["environment"] == prev["environment"]
            and guard["lpips"] == prev["lpips"], "guard identities")
    refs["guard"] = GUARD, table, guard["files_sha256"]
    return refs, hashes, guard["protocol"]


def check_inputs(root, row, refs):
    """The conditioning features may change, the observation and evaluation support may not."""
    key, arm = row["key"], root.name
    path = root / key
    meta = read(path / "result.json")
    trace, seconds = meta["trace"], meta["seconds"]
    guard = read(GUARD / key / "result.json")
    require(all(sha(GUARD / key / f) == refs["guard"][2][key][f] for f in ("result.json", "masks.npz"))
            and trace["method"] == guard["trace"]["method"]
            and trace["camera_hashes"] == guard["trace"]["camera_hashes"], f"{key} camera or sampler")
    require(all(np.isfinite(t) and t >= 0 for t in seconds.values())
            and abs(seconds["observed_pipeline"] - seconds["renderer"] - seconds["observation_uve_drive"]) < 1e-8
            and seconds["observed_pipeline"] > 0 and 0 <= meta["lookup_s"] <= seconds["source"],
            f"{key} invalid timings")
    # Includes cutoff-only detector provenance, total = observed_pipeline + detector_cpu,
    # exact past samples, bank selection, unchanged outside support and known pixels.
    memory.check_sources(root, arm, row)
    draft = pixels(path / "draft.npy")
    require(meta["masks_sha256"] == sha(path / "masks.npz") and meta["draft_sha256"] == digest(draft)
            and np.array_equal(draft[0], pixels(path / "input.npy", e.VIDEO[1:])),
            f"{key} draft or mask mismatch")
    parts = turn.masks(path, arm)
    require(trace["shared"]["mask_counts"] == {k: v.sum((1, 2)).tolist() for k, v in parts.items()}
            and all(np.array_equal(parts[k], m) for k, m in turn.masks(GUARD / key, "guard").items()),
            f"{key} changed guard mask")
    active = trace["gate_applied"]
    require(active == (abs(row["request_deg"][-1]) > cars.LIMIT), f"{key} gate threshold")
    support = trace["shared"]["retrieval"].get("support")
    if arm == "bound" or not active:
        require(meta["draft_sha256"] == guard["draft_sha256"], f"{key} changed draft")
    if active:
        require(support and 0 <= support["zero"] <= support["total"] == 3584
                and 0 <= support["mean"] <= 1, f"{key} invalid visibility")
        alpha = np.load(path / "alpha.npy", allow_pickle=False)
        require(alpha.shape == (2, 1, 32, 56) and np.all((alpha >= 0) & (alpha <= .970001))
                and abs(alpha.mean() - trace["mean_gate"]) < 1e-5, f"{key} gate values")
        require(digest(pixels(path / "condition.npy")) == trace["condition_rgb_sha"], f"{key} condition")
        if (path / "object_weight.npy").exists():
            weight = np.load(path / "object_weight.npy", allow_pickle=False)
            require(weight.shape == alpha.shape and np.all((weight >= 0) & (weight <= 1))
                    and np.isclose(weight.sum(), support["object_sum"]), f"{key} vehicle support")
        else:
            require(support["object_sum"] == 0, f"{key} missing vehicle support")
    else:
        require(support is None and meta["rgb_sha256"] == guard["rgb_sha256"]
                and trace["source_sha256"] == guard["trace"]["source_sha256"], f"{key} altered small turn")
    row["gate_applied"] = active
    row["support"] = support
    row["layer_updates"] = trace["shared"]["layer_updates"]


def vehicle_groups(rows):
    curves = [w for w in rows if w["key"].startswith("curve-")]
    original = [w for w in rows if not w["key"].startswith("curve-")]
    right = [w for w in curves if w["angle"] > 0]
    large = [w for w in right if w["angle"] > cars.LIMIT]
    return {name: cars.group(group) for name, group in dict(
        all=rows, curves=curves, original=original, right=right, large_right=large).items()}


def vehicles(root, rows, partial):
    """Score the new RGB only. Bind cached reference detections to individual truth digests."""
    ref = read(VEHICLES / "truth-boxes.json")
    det = vehicle_detector.Detector(threads=2)
    require(ref["side"] == "truth" and dict(ref["model"], threads=2) == det.info, "detector changed")
    trial = dict(side=root.name, model=det.info, windows={}, partial=partial)
    vehicle_rows, example = [], {}
    for case in rows:
        key = case["key"]
        truth = pixels(e.JOINT / "truth" / f"{key}.npy")
        clip = pixels(root / key / "rgb.npy")
        real = ref["windows"][key]
        require(digest(clip) == case["rgb_sha256"] and real["route"] == case["route"]
                and digest(truth) == real["digest"] == case["truth_sha256"] and len(real["frames"]) == 8
                and digest(truth[0]) == case["input_sha256"], f"{key} unpaired vehicle evidence")
        pred = [det(frame) for frame in clip[1:]]
        trial["windows"][key] = dict(digest=case["rgb_sha256"], route=case["route"], frames=pred)
        outside = turn.masks(root / key, root.name)["outside"]
        frames = [cars.frame(key, t, truth[t], clip[t], real["frames"][t-1], pred[t-1], outside[t-1])
                  for t in range(1, 9)]
        vehicle_rows.append(dict(key=key, route=case["route"], angle=case["request_deg"][-1],
                                 frames=frames, summary=cars.aggregate(frames)))
        if key == "curve-01":
            example = {str(f["t"]): f["right_vehicle"] for f in frames if "right_vehicle" in f}
        if len(vehicle_rows) % 10 == 0:
            print(root.name, "vehicles", len(vehicle_rows), "/", len(rows), flush=True)
    groups = vehicle_groups(vehicle_rows)
    references = {}
    keys = set(trial["windows"])
    for name in CONTROLS:
        baseline = read(VEHICLES / f"{name}-scores.json")
        require(baseline["reference_boxes_sha"] == SEALED[VEHICLES / "truth-boxes.json"]
                and baseline["limit_deg"] == cars.LIMIT and baseline["model"] == ref["model"],
                f"{name} vehicle baseline")
        matched = vehicle_groups([w for w in baseline["windows"] if w["key"] in keys])
        for group, value in matched.items():
            require(value["keys"] == groups[group]["keys"] and
                    value["pooled"]["real"] == groups[group]["pooled"]["real"], f"{group} coverage")
        references[name] = dict(large_right=matched["large_right"],
                                example=baseline["example"] if example else {})
    if not partial:
        require([v["windows"] for v in groups.values()] == [47, 24, 23, 12, 5], "vehicle scope")
    report = dict(arm=root.name, partial=partial, groups=groups, windows=vehicle_rows, model=det.info,
                  reference_boxes_sha=SEALED[VEHICLES / "truth-boxes.json"], references=references,
                  example=example, example_success=example["8"]["generated_matched"] if example else None,
                  rule=baseline["rule"], limitations=baseline["limitations"], limit_deg=cars.LIMIT)
    return trial, report


def acceptance(curves, vehicles, name):
    pair = curves["comparisons"][name]
    target = vehicles["groups"]["large_right"]
    ref = vehicles["references"][name]["large_right"]
    a, b = target["route_mean"], ref["route_mean"]
    example = vehicles["example"]["8"]
    require(not vehicles["partial"] and pair["eligible"] and target["windows"] == ref["windows"] == 5
            and example["xyxy"] == cars.EXAMPLE[8], "incomplete acceptance cohort")
    checks = dict(gates=pair["checks"], lost=pair["lost_keys"], recovered=pair["recovered_keys"],
                  matched=pair["valid_windows"], right_color=a["mae"]["mean"] < b["mae"]["mean"],
                  right_match=a["recall"]["mean"] >= b["recall"]["mean"],
                  valid_matches=target["pooled"]["matched"] > 0,
                  example_iou=example["generated_best_iou"], example=example["generated_best_iou"] >= .5)
    checks["passed"] = all([checks["gates"]["passed"], checks["right_color"], checks["right_match"],
                            checks["valid_matches"], checks["example"]])
    return checks


def summarize(rows, arm, refs):
    out = memory.summary(rows, arm, refs)
    frames = [f for w in rows for f in w["outside"]["frames"] if f["pixels"]]
    out["outside"]["pooled_mae"] = {
        name: sum(f["pixels"] * f["metrics"][name]["mae"] for f in frames) / out["outside"]["pixels"]
        if frames else None for name in (arm, *refs)}
    out["trajectory"] = old.paired(rows, lambda w: w["trajectory"])
    return out


def evaluate(arm, partial=False):
    require(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", arm)
            and arm not in {*old.CONTROLS, *turn.ARMS, *old.ARMS, *memory.ARMS, "guard", "vehicles"},
            "expected a distinct arm directory name")
    root = RUN / arm
    files, manifest = scope(root, partial)
    prev = old.archive(files)
    refs, sealed, protocol = controls(prev)
    if not partial:
        replay, track = old.metrics()
        track.cv2.setNumThreads(1)
        env = dict(device="CPU", python=platform.python_version(), numpy=np.__version__,
                   torch=replay.torch.__version__, opencv=track.cv2.__version__)
        require(prev["environment"] == env and old.perceptual()[1] == prev["lpips"], "scoring environment")
        jobs = {job["key"]: job for job in read(e.I / "gpu.json")}
    rows = []
    for w in prev["windows"]:
        key = w["key"]
        if key not in files:
            continue
        # Both paths use the same exact candidate, scores, camera, history, input, UVE,
        # noise, checkpoint and sampler checks against the original V3 archive.
        if partial:
            meta, *_ = old.check_case(root / key, arm, w, prev["protocol"]["K"])
            row = {k: w[k] for k in ("key", "route", "cutoff", "input_sha256", "truth_sha256")}
            row.update(request_deg=w["driving"]["V3"]["request_deg"], rgb_sha256=meta["rgb_sha256"])
        else:
            row = old.window(root / key, arm, w, prev["protocol"]["K"], jobs[key])
            turn.extend_window(root, arm, row, refs)
            row["trajectory"] = w["driving"]["V3"]["trajectory"]
        check_inputs(root, row, refs)
        rows.append(row)
        print(arm, "partial" if partial else "full", len(rows), "/", len(files), key, flush=True)
    require(len(rows) == len(files), "missing replay windows")
    boxes, report = vehicles(root, rows, partial)
    require(snapshot(root, files) == files and all(sha(e.ROOT / p) == h for p, h in sealed.items()),
            "predictions or controls changed during scoring")
    if partial:
        report.update(driver_matches_V3=len(rows), eligible=False, files_sha256=files, inference=manifest)
        return None, boxes, report
    groups = {g: summarize([w for w in rows if w["key"] in scope["keys"]], arm, refs)
              for g, scope in report["groups"].items() if g != "all"}
    sources = [*old.SEALED, *(Path(m.__file__).resolve() for m in
               (memory, turn, old, e, cars, vehicle_detector, vehicle_replay, vehicle_labels)),
               Path(__file__).resolve(), RUN / f"{arm}-complete.json", e.ROOT / "V3/memory/PLAN.md"]
    out = summarize(rows, arm, refs)
    out.update(arm=arm, partial=False, active=[w["key"] for w in rows if w["gate_applied"]],
               inference=manifest, arms=(arm, *old.CONTROLS, *refs), groups=groups,
               gates=old.gates(groups["curves"], arm), windows=rows, driver_matches_V3=len(rows),
               environment=env, lpips=prev["lpips"], files_sha256=files,
               acceptance={name: acceptance(groups["curves"], report, name) for name in CONTROLS},
               protocol=dict(protocol, primary="主对照为 sensor。acceptance 同列 guard。车辆评测沿用固定框和 IoU ≥ 0.50。"),
               source_sha256={**prev["source_sha256"], **sealed, **manifest["code"],
                              **{str(p.relative_to(e.ROOT)): sha(p) for p in sources}})
    return out, boxes, report


def write(path, obj, check, partial):
    data = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if check or (path.exists() and not partial):
        require(path.read_text(encoding="utf-8") == data, f"{path} differs from recomputation")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(data, encoding="utf-8")
        tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm")
    parser.add_argument("--partial", action="store_true", help="Vehicle diagnostics on finished large turns only")
    parser.add_argument("--check", action="store_true", help="Read-only recomputation, including detection")
    args = parser.parse_args()
    arm, partial = args.arm, args.partial
    metrics, boxes, report = evaluate(arm, partial)
    prefix = arm + ("-partial" if partial else "")
    detections = RUN / "vehicles" / f"{prefix}-boxes.json"
    scores = RUN / "vehicles" / f"{prefix}-scores.json"
    write(detections, boxes, args.check, partial)
    report["pred_boxes_sha"] = sha(detections)
    write(scores, report, args.check, partial)
    print("partial diagnostics" if partial else "full", scores, len(report["windows"]), "windows")
    for name, group in [(arm, report["groups"]), *report["references"].items()]:
        g = group["large_right"]
        print(name, g["windows"], "large right turns", g["pooled"]["matched"], "/", g["pooled"]["real"],
              "MAE", g["route_mean"]["mae"]["mean"], "recall", g["route_mean"]["recall"]["mean"])
    print("curve-01", report["example"].get("8"))
    if metrics:
        for path in (detections, scores):
            metrics["source_sha256"][str(path.relative_to(e.ROOT))] = sha(path)
        write(RUN / arm / "metrics.json", metrics, args.check, partial)
        print(arm, metrics["latency_s"][arm], metrics["acceptance"])


if __name__ == "__main__":
    main()
