"""Frozen CPU metrics, paired with continuity/stable. python3 -B -m V3.reentry.score ARM [--partial] [--check]."""
from __future__ import annotations

import argparse
from pathlib import Path
import platform

# Sets the CPU-only environment before importing NumPy and any metric implementation.
from V3.continuity import score as c
from V3.continuity.score import (e, old, turn, vis, memory, cars, vehicle_detector,
                                 vehicle_replay, vehicle_labels, np)
from V3.evaluate import read, require, sha

from V3.late import score as prior
from V3.late.score import STABLE, SCORES, BOXES, SEALED, stable, controls, vehicles

RUN = e.ROOT / "runs/v3-reentry-20261214"


def arm_path(arm):
    require(arm not in ("stable", "smooth", "daylight", "identity"), "reserved reference or identity directory")
    c.arm_path(arm)
    return RUN / arm


def scope(root, partial, ref):
    available = {p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")
                 and p.name not in ("viewer", "viewer-images")}
    keys = set(ref["active"] if partial else ref["keys"])
    require(keys <= available <= set(ref["keys"]), f"{root} expected {len(keys)} fixed predictions")
    steps = {k: 4 if k in ref["active"] else 2 for k in sorted(keys)}
    if partial:
        first = read(root / min(keys) / "result.json")
        manifest = dict(arm=root.name, keys=sorted(keys), steps=steps,
                        tuning=first["tuning"], code=first["code"])
    else:
        manifest = read(RUN / f"{root.name}-complete.json")
    require(manifest["arm"] == root.name and len(manifest["keys"]) == len(keys)
            and set(manifest["keys"]) == keys and manifest["steps"] == steps
            and manifest["tuning"] == ref["inference"]["tuning"], "changed steps, weights or cohort")
    require("V3/reentry/predict.py" in manifest["code"]
            and all(manifest["code"].get(k) == v for k, v in ref["inference"]["code"].items()),
            "missing prediction source or changed shared code")
    for name, value in manifest["code"].items():
        require(not Path(name).is_absolute() and ".." not in Path(name).parts and sha(e.ROOT / name) == value,
                f"changed prediction source {name}")
    files = vis.snapshot(root, keys)
    table = {w["key"]: w for w in ref["windows"]}
    for key in keys:
        meta = read(root / key / "result.json")
        require(meta["key"] == key and meta["seed"] == 17 and meta["code"] == manifest["code"]
                and meta["tuning"] == manifest["tuning"] and meta["trace"]["method"] == table[key]["method"],
                f"{key} mixed prediction or method")
        c.check_method(meta, root.name, steps[key])
        if steps[key] == 2:
            require(meta["rgb_sha256"] == table[key]["rgb_sha256"], f"{key} changed small-turn output")
    return files, manifest


def evaluate(arm, partial=False):
    root = arm_path(arm)
    require(sha(Path(prior.__file__)) == "a09d7e025e52bc5db44657ce80588bab81abe6e15ea3236ffccb72dd1fcb5743",
            "changed baseline scoring protocol")
    ref = stable()
    files, manifest = scope(root, partial, ref)
    prev = old.archive(files)
    refs, sealed = controls(prev, ref)
    replay, track = old.metrics()
    track.cv2.setNumThreads(1)
    env = dict(device="CPU", python=platform.python_version(), numpy=np.__version__,
               torch=replay.torch.__version__, opencv=track.cv2.__version__)
    lp, identity = old.perceptual()
    require(prev["environment"] == env and lp is not None and identity == prev["lpips"], "scoring environment")
    jobs = {j["key"]: j for j in read(e.I / "gpu.json")}
    sources = [*old.SEALED, *(Path(m.__file__).resolve() for m in
               (memory, turn, old, e, cars, vehicle_detector, vehicle_replay, vehicle_labels, vis, c, prior)),
               Path(__file__).resolve()]
    if not partial:
        sources.append(RUN / f"{arm}-complete.json")
    sealed.update(prev["source_sha256"])
    sealed.update(manifest["code"])
    sealed.update({str(p.relative_to(e.ROOT)): sha(p) for p in sources})
    for path, name in ((memory.RUN / "fit/adapter.pt", "sha256"), (memory.RUN / "readout/gate.pt", "gate_sha"),
                       (vis.RUN / "trackfit/track.pt", "track_sha")):
        sealed[str(path.relative_to(e.ROOT))] = manifest["tuning"][name]
    rows = []
    for w in prev["windows"]:
        key = w["key"]
        if key not in files:
            continue
        row = c.window(root / key, w, prev["protocol"]["K"], jobs[key])
        turn.extend_window(root, arm, row, refs)
        c.check_inputs(root, row, refs, sealed)
        rows.append(row)
        print(arm, "partial" if partial else "full", len(rows), "/", len(files), key, flush=True)
    require(len(rows) == len(files), "missing replay windows")
    boxes, report = vehicles(root, rows, partial)
    require(vis.snapshot(root, files) == files and all(sha(e.ROOT / k) == v for k, v in sealed.items()),
            "predictions or controls changed during scoring")
    groups = {g: c.summary([w for w in rows if w["key"] in cohort["keys"]], arm, refs, partial)
              for g, cohort in report["groups"].items() if g != "all"}
    groups["large"] = c.summary([w for w in rows if w["gate_applied"]], arm, refs, partial)
    out = c.summary(rows, arm, refs, partial)
    protocol = {k: v for k, v in ref["protocol"].items() if k not in ("primary", "strict", "gates")}
    protocol.update(primary="沿用 stable 的配对协议。与 smooth 的对照在独立判定中给出。全量 47 窗，预览仅含固定 7 个大角度窗口。",
                    gates="comparisons 保留历史指标检查。当前实验的综合判定另报，耗时单列。")
    out.update(arm=arm, partial=partial, eligible=not partial, active=[w["key"] for w in rows if w["gate_applied"]],
               inference=manifest, arms=(arm, *old.CONTROLS, *refs), groups=groups, windows=rows,
               driver_matches_V3=len(rows), environment=env, lpips=identity, files_sha256=files,
               protocol=protocol, source_sha256=sealed)
    return out, boxes, report


def paths(arm, partial):
    root = arm_path(arm)
    prefix = arm + ("-partial" if partial else "")
    return (root / ("partial.json" if partial else "metrics.json"),
            RUN / "vehicles" / f"{prefix}-boxes.json", RUN / "vehicles" / f"{prefix}-scores.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm")
    parser.add_argument("--partial", action="store_true", help="Only the seven fixed large turns")
    parser.add_argument("--check", action="store_true", help="Read-only recomputation including detection")
    args = parser.parse_args()
    dest, det, scores = paths(args.arm, args.partial)
    metrics, boxes, report = evaluate(args.arm, args.partial)
    vis.write(det, boxes, args.check, args.partial)
    report["pred_boxes_sha"] = sha(det)
    vis.write(scores, report, args.check, args.partial)
    for path in (det, scores):
        metrics["source_sha256"][str(path.relative_to(e.ROOT))] = sha(path)
    vis.write(dest, metrics, args.check, args.partial)
    print(dest, metrics["n_windows"], "windows", metrics["n_routes"], "routes")
    for name, g in [(args.arm, report["groups"]), ("stable", report["references"]["stable"])]:
        right = g["large_right"]
        print(name, right["windows"], "large right turns", right["pooled"]["matched"], "/",
              right["pooled"]["real"], "MAE", right["route_mean"]["mae"]["mean"],
              "recall", right["route_mean"]["recall"]["mean"], metrics["latency_s"][name])
    print("curve-01", report["example"].get("8"))
    print("curve checks", metrics["groups"]["curves"]["comparisons"]["stable"]["checks"])


if __name__ == "__main__":
    main()
