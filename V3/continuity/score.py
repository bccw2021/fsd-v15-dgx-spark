"""Offline CPU scoring. Run python3 -B -m V3.continuity.score ARM [--partial] [--check]."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import re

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
from V3.visibility import score as vis

RUN = e.ROOT / "runs/v3-continuity-20261214"
OBJECT = vis.RUN / "object"
OBJECT_SCORES = vis.RUN / "vehicles/object-scores.json"
OBJECT_BOXES = vis.RUN / "vehicles/object-boxes.json"
POLICY = e.ROOT / "weights/FlashRender/adapter/onpolicy_epoch_5.safetensors"
SEALED = {
    OBJECT / "metrics.json": "7f73b635c82902ec958ef3d23aaa93ead6f08ef96934dfd25f5355fc8ed2f6ff",
    OBJECT_SCORES: "d4eeca63866b9628fb22cca6e118fd3afc880e75146b284284ce6f1caa2f6576",
    OBJECT_BOXES: "9d45895652de7876f0bc2505ed1e5fc562c8602a755c77210973209cfb742b80",
    POLICY: "6152ef1bc25fc664674273e628e5a21dbdd9fe9f7a77264c865c3ade8e100a7c",
}
CONTROLS = (*vis.CONTROLS, "object")
# V3.flash.scheduler, shift=5, sigma_min=0, extra_one_step=True. Exact CPU float32 outputs.
TIMES = {2: [1000., 833.3333129882812], 3: [1000., 909.0908813476562, 714.28564453125],
         4: [1000., 937.5, 833.3333129882812, 625.]}
FIXED = {"sprint": 2, "exact": 4, "rotate": 4}


def arm_path(arm):
    require(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", arm)
            and arm not in {*old.CONTROLS, *old.ARMS, *turn.ARMS, *memory.ARMS, *CONTROLS,
                            "vehicles", "ids", "real"}, "expected a distinct arm directory name")
    return RUN / arm


def check_method(meta, arm, steps):
    key, trace = meta["key"], meta["trace"]
    require(type(steps) is int and steps in TIMES and FIXED.get(arm, steps) == steps,
            f"{key} invalid step count for {arm}")
    method = trace["method"]
    require(trace["variant"] == arm and meta["checkpoint"] == POLICY.name and not meta["miniworld_loaded"]
            and type(method["steps"]) is int and method == dict(steps=steps, times=TIMES[steps],
                static_modules=184, cache_scope="one forecast", rotation="fused", blocks=30,
                rotation_bytes=1486356480), f"{key} sampler or checkpoint changed")


def scope(root, partial, frozen=None):
    keys = {f.name for f in root.iterdir() if f.is_dir() and not f.name.startswith(".")
            and f.name not in ("viewer", "viewer-images")}
    require(0 < len(keys) <= 47, f"{root} needs completed predictions")
    if partial:
        # Rechecking an earlier diagnostic must not silently add newly completed windows.
        if frozen is not None:
            require(set(frozen) <= keys and frozen, "missing partial predictions")
            keys = set(frozen)
        first = read(root / min(keys) / "result.json")
        steps = {key: read(root / key / "result.json")["trace"]["method"]["steps"] for key in sorted(keys)}
        manifest = dict(arm=root.name, keys=sorted(keys), code=first["code"], tuning=first["tuning"], steps=steps)
    else:
        manifest = read(RUN / f"{root.name}-complete.json")
        require(manifest["arm"] == root.name and len(keys) == len(manifest["keys"]) == 47
                and keys == set(manifest["keys"]), "expected all 47 sealed predictions")
        steps = manifest["steps"]
        if isinstance(steps, dict):
            require(steps.keys() == keys, "missing per-window schedule")
        else:
            steps = dict.fromkeys(keys, steps)
    require({f"V3/continuity/{name}.py" for name in ("predict", "rotary", root.name)} <= manifest["code"].keys(),
            "missing prediction code hashes")
    for name, value in manifest["code"].items():
        require(not Path(name).is_absolute() and ".." not in Path(name).parts
                and sha(e.ROOT / name) == value, f"changed prediction code {name}")
    tuning = manifest["tuning"]
    require(tuning["step"] == 50 and tuning["sha256"] == sha(memory.RUN / "fit/adapter.pt")
            and tuning["gate_sha"] == sha(memory.RUN / "readout/gate.pt")
            and tuning["track_sha"] == sha(vis.RUN / "trackfit/track.pt"), "changed frozen weights")
    files = vis.snapshot(root, keys)
    for key in keys:
        meta = read(root / key / "result.json")
        require(meta["code"] == manifest["code"] and meta["tuning"] == tuning
                and meta["key"] == key and meta["seed"] == 17, f"{key} mixed replay")
        check_method(meta, root.name, steps[key])
    return files, manifest


def controls(prev):
    refs, sealed, protocol = vis.controls(prev)
    for path, expected in SEALED.items():
        require(sha(path) == expected, f"changed baseline or policy {path}")
        sealed[str(path.relative_to(e.ROOT))] = expected
    obj = read(OBJECT / "metrics.json")
    table = {w["key"]: w for w in obj["windows"]}
    require(obj["arm"] == "object" and not obj["partial"]
            and obj["driver_matches_V3"] == len(table) == len(obj["windows"]) == 47
            and table.keys() == set(prev["keys"]) and obj["environment"] == prev["environment"]
            and obj["lpips"] == prev["lpips"], "object identities")
    refs["object"] = OBJECT, table, obj["files_sha256"]
    return refs, sealed, protocol


def check_case(path, w, K):
    """Apply the original paired checks independently of revision.score's fixed four-step rule."""
    key = w["key"]
    prior = old.PRIOR / key
    meta, before = (read(p / "result.json") for p in (path, prior))
    d, original = (read(p / "driver.json") for p in (path, prior))
    for name in ("key", "seed", "source", "route", "history", "input_sha256", "wide_sha256", "projection"):
        require(meta[name] == before[name], f"{key} changed {name}")
    require(meta["driver_sha256"] == sha(path / "driver.json")
            and np.array_equal(np.load(path / "K.npy", allow_pickle=False), K), f"{key} driver or intrinsics")
    e.check_driver(d, original)
    for name in ("trajectories", "selected", "scores", "heading", "camera", "joint",
                 "encoder_weights_sha256", "checkpoint_sha256", "calibration_sha256"):
        require(d[name] == original[name], f"{key} changed driver {name}")
    trace = meta["trace"]
    shared = trace["shared"]
    require(shared["shared_sha256"] == d["shared"]["sha256"] == original["shared"]["sha256"]
            and d["shared"]["same_storage"] and shared["same_storage"] and shared["call"] == d["shared"]["call"]
            and shared["source_uve_sha"] == trace["source_sha256"] != shared["source_masked_sha"]
            and shared["delta_uve_rms"] > 0, f"{key} changed or unused shared feature")
    for name in ("noise_sha256", "clip_sha256", "target_c2w_m"):
        require(trace[name] == before["trace"][name], f"{key} changed {name}")
    require(trace["source_c2w_m"] == trace["target_c2w_m"], f"{key} source not target-aligned")
    anchor, video = e.checked_rgb(path, meta)
    require(np.array_equal(anchor, pixels(prior / "input.npy", e.VIDEO[1:])), f"{key} changed input")
    return meta, before, anchor, video


def window(path, w, K, job):
    key, arm = w["key"], path.parent.name
    meta, before, anchor, clip = check_case(path, w, K)
    replay, track = old.metrics()
    truth = pixels(e.JOINT / "truth" / f"{key}.npy")
    past = pixels(old.PRIOR / key / "rgb.npy")
    i = pixels(e.I / "cases" / key / "rgb.npy")
    require(digest(truth) == w["truth_sha256"] and np.array_equal(anchor, truth[0])
            and digest(past) == w["rgb_sha256"] and digest(i) == job["rgb_sha"], f"{key} unpaired RGB")
    clips = {arm: clip, "V3": past, "I": i, "repeat": np.broadcast_to(anchor, truth.shape)}
    request = w["driving"]["V3"]["request_deg"]
    flow = {arm: track.measure(clip), **w["flow"]}
    stats = {arm: e.tracking(flow[arm], request, flow["real"]["angles_deg"]), **w["stats"]}
    raw = {arm: replay.image_scores(clip, truth, old.perceptual()[0]), **w["images"]}
    images = {a: dict(v, mean=dict(v["mean"], last_lpips=v["frames"][-1]["lpips"])) for a, v in raw.items()}
    row = {k: w[k] for k in ("key", "route", "source", "cutoff", "speed_mps", "input_sha256", "truth_sha256")}
    row.update(rgb_sha256=meta["rgb_sha256"], source_sha256=meta["trace"]["source_sha256"],
               driver_sha256=meta["driver_sha256"], request_deg=request, method=meta["trace"]["method"],
               seconds={arm: meta["seconds"]["total"], **w["seconds"]},
               stages_s={arm: meta["seconds"].copy(), "V3": before["seconds"]},
               images=images, flow=flow, stats=stats, edge_proxy=old.edges(clips, truth, K, request),
               trajectory=w["driving"]["V3"]["trajectory"])
    return row


def check_detection(meta, row, track, original, sealed):
    key = row["key"]
    cutoff = vis.VEHICLES / f"cutoff-{key}.json"
    det = read(cutoff)
    require(sha(cutoff) == track["det_sha"] == original["det_sha"] and det["cutoff_only"]
            and det["frame"] == row["cutoff"] and det["digest"] == meta["wide_sha256"]
            and det["seconds"] == original["seconds"] and len(det["boxes"]) == track["boxes"],
            f"{key} unpaired cutoff detector")
    sealed[str(cutoff.relative_to(e.ROOT))] = track["det_sha"]
    if meta["trace"]["variant"] == "rotate":
        require(track == original, f"{key} changed rotate tracking")
        return
    info = track["identity"]
    path = RUN / "ids" / f"{key}.json"
    manifest = path.with_name("manifest.json")
    index, ids = read(manifest), read(path)
    packet = e.ROOT / "runs/v2-camera-wide-20261213/wide" / (key + ".npz")
    require(info["file"] == str(path.relative_to(e.ROOT))
            and info["sha256"] == sha(path) == index["sha256"][key]
            and index["code_sha256"] == sha(Path(__file__).with_name("associate.py"))
            and ids["key"] == key and ids["route"] == row["route"]
            and ids["cutoff_sha256"] == track["det_sha"] and ids["packet_sha256"] == sha(packet)
            and ids["frame_ids"] == meta["history"][-4:] and ids["times"][-1] == det["time_s"]
            and ids["images_sha256"][-1] == det["digest"] and info["tracks"] == len(ids["tracks"]),
            f"{key} unpaired identity record")
    with np.load(packet, allow_pickle=False) as wide:
        require(np.array_equal(ids["times"], wide["times"]) and np.array_equal(ids["frame_ids"], wide["ids"])
                and np.all(np.abs(np.diff(wide["times"]) - .1) < .035)
                and [digest(x) for x in wide["rgb"]] == ids["images_sha256"], f"{key} wrong wide history")
    timing = ids["timing"]
    require(all(np.isfinite(t) and t >= 0 for t in timing.values())
            and timing["cutoff_detector_recorded"] == det["seconds"]
            and sum(timing.values()) == ids["seconds"] == info["seconds"] == track["seconds"],
            f"{key} incorrect history timing")
    for p in (path, packet, manifest):
        sealed[str(p.relative_to(e.ROOT))] = sha(p)


def check_inputs(root, row, refs, sealed):
    key, arm = row["key"], root.name
    path = root / key
    meta = read(path / "result.json")
    trace, sec = meta["trace"], meta["seconds"]
    shared = trace["shared"]
    obj = refs["object"][1][key]
    earlier = read(OBJECT / key / "result.json")
    # All four mask components and the long-history assignments are tied to the
    # sealed object run. Only vehicle conditioning and generation may differ.
    parts = turn.masks(path, arm)
    require(all(np.array_equal(parts[k], m) for k, m in turn.masks(OBJECT / key, "object").items())
            and np.array_equal(pixels(path / "draft.npy")[0], pixels(path / "input.npy", e.VIDEO[1:])),
            f"{key} changed support or anchor")
    retrieval = shared["retrieval"]
    bank = retrieval["bank"]
    history = memory.RUN / "history" / (key + ".npz")
    memory.verify_history(history, bank, row["cutoff"])
    require(sha(path / "source_ids.npy") == refs["object"][2][key]["source_ids.npy"]
            and bank == earlier["trace"]["shared"]["retrieval"]["bank"], f"{key} changed long history")
    sealed[str(history.relative_to(e.ROOT))] = bank["sha256"]
    active = trace["gate_applied"]
    require(active == obj["gate_applied"] == (abs(row["request_deg"][-1]) > cars.LIMIT),
            f"{key} changed gate threshold")
    track = retrieval["tracking"]
    stages = ("source", "camera_clip_noise", "flashrender", "feature_gate", "wan_decode")
    require(all(np.isfinite(t) and t >= 0 for t in sec.values())
            and 0 < sec["flashrender"] <= sec["renderer"] <= sec["observed_pipeline"]
            and abs(sec["renderer"] - sum(sec[k] for k in stages)) < 1e-8
            and abs(sec["observed_pipeline"] - sec["renderer"] - sec["observation_uve_drive"]) < 1e-8
            and sec["detector_cpu"] == track["seconds"]
            and sec["total"] == sec["observed_pipeline"] + sec["detector_cpu"], f"{key} invalid timings")
    support = retrieval.get("support")
    if active:
        check_detection(meta, row, track, obj["tracking_input"], sealed)
        require(support and 0 <= support["zero"] <= support["total"] == 3584
                and 0 <= support["mean"] <= 1, f"{key} invalid support")
        alpha = np.load(path / "alpha.npy", allow_pickle=False)
        require(alpha.shape == (2, 1, 32, 56) and np.all((alpha >= 0) & (alpha <= 1))
                and abs(alpha.mean() - trace["mean_gate"]) < 1e-5
                and digest(pixels(path / "condition.npy")) == trace["condition_rgb_sha"],
                f"{key} recorded gate or condition")
        if (path / "object_weight.npy").exists():
            weight = np.load(path / "object_weight.npy", allow_pickle=False)
            require(weight.shape == alpha.shape and np.all((weight >= 0) & (weight <= 1))
                    and np.isclose(weight.sum(), support["object_sum"]), f"{key} vehicle support")
        else:
            require(support["object_sum"] == 0, f"{key} missing vehicle support")
    else:
        require(not track["proposals"] and "identity" not in track and "det_sha" not in track
                and track["seconds"] == 0 and support is None, f"{key} unexpected detection")
    row.update(bank=obj["bank"], tracking_input=track, gate_applied=active, support=support,
               layer_updates=shared["layer_updates"])
    if arm == "rotate":
        require(trace["source_sha256"] == earlier["trace"]["source_sha256"]
                and meta["draft_sha256"] == earlier["draft_sha256"], f"{key} rotate changed conditioning")
        row["identical_to_object"] = dict(prior=trace["prior_latent_sha"] == earlier["trace"]["prior_latent_sha"],
                                          latent=trace["latent_sha256"] == earlier["trace"]["latent_sha256"],
                                          rgb=meta["rgb_sha256"] == earlier["rgb_sha256"])
    for record in (trace, shared):
        if "readout" in record:
            row["readout"] = record["readout"]


def vehicles(root, rows, partial):
    boxes, report = vis.vehicles(root, rows, partial)
    ref = read(OBJECT_SCORES)
    require(ref["arm"] == "object" and ref["model"] == report["model"] and not ref["partial"]
            and ref["pred_boxes_sha"] == SEALED[OBJECT_BOXES] and ref["limit_deg"] == cars.LIMIT
            and ref["reference_boxes_sha"] == report["reference_boxes_sha"], "object vehicle evidence")
    matched = vis.vehicle_groups([w for w in ref["windows"] if w["key"] in boxes["windows"]])
    for name, g in matched.items():
        group = report["groups"][name]
        require(group["keys"] == g["keys"] and group["pooled"]["real"] == g["pooled"]["real"],
                f"object {name} coverage")
    report["references"]["object"] = dict(large_right=matched["large_right"],
                                           example=ref["example"] if report["example"] else {})
    return boxes, report


def summary(rows, arm, refs, partial):
    if rows:
        out = vis.summarize(rows, arm, refs)
    else:
        # Early diagnostics can contain no originals, no curves, or no right turns.
        out = old.summarize([], (arm, *old.CONTROLS, *refs))
        out.update(comparisons={}, outside=turn.regional_summary([]), trajectory=old.paired([], lambda w: w))
    if partial:
        for pair in out["comparisons"].values():
            pair["eligible"] = False
            pair["checks"]["passed"] = None
    return out


def verdicts(out, report):
    arm, partial = out["arm"], out["partial"]
    curves = out["groups"]["curves"]
    out["acceptance"] = {name: (dict(eligible=False, passed=None) if partial else
                                vis.acceptance(curves, report, name)) for name in CONTROLS}
    a, b = (out["stages_s"][name] for name in (arm, "object"))
    speed = dict(flashrender=a["flashrender"]["median"] < b["flashrender"]["median"],
                 total=a["total"]["median"] < b["total"]["median"],
                 p95=a["total"]["p95"] <= b["total"]["p95"])
    speed["passed"] = None if partial else all(speed.values())
    out["speed_vs_object"] = speed
    new = report["groups"]["large_right"]["route_mean"]["recall"]["mean"]
    prev = report["references"]["object"]["large_right"]["route_mean"]["recall"]["mean"]
    improved = new > prev if None not in (new, prev) else None
    out["strict_vs_object"] = dict(recall_improved=improved, speed=speed["passed"],
        passed=None if partial else all((improved, speed["passed"], out["acceptance"]["object"]["passed"])))


def evaluate(arm, partial=False, frozen=None):
    root = arm_path(arm)
    files, manifest = scope(root, partial, frozen)
    prev = old.archive(files)
    refs, sealed, protocol = controls(prev)
    replay, track = old.metrics()
    track.cv2.setNumThreads(1)
    env = dict(device="CPU", python=platform.python_version(), numpy=np.__version__,
               torch=replay.torch.__version__, opencv=track.cv2.__version__)
    lp, identity = old.perceptual()
    require(prev["environment"] == env and lp is not None and identity == prev["lpips"], "scoring environment")
    jobs = {j["key"]: j for j in read(e.I / "gpu.json")}
    sources = [*old.SEALED, *(Path(m.__file__).resolve() for m in
               (memory, turn, old, e, cars, vehicle_detector, vehicle_replay, vehicle_labels, vis)),
               Path(__file__).resolve(), e.ROOT / "V3/memory/PLAN.md", e.ROOT / "V3/continuity/PLAN.md",
               memory.RUN / "fit/adapter.pt", memory.RUN / "readout/gate.pt", vis.RUN / "trackfit/track.pt"]
    if not partial:
        sources.append(RUN / f"{arm}-complete.json")
    sealed.update(prev["source_sha256"])
    sealed.update(manifest["code"])
    sealed.update({str(p.relative_to(e.ROOT)): sha(p) for p in sources})
    rows = []
    for w in prev["windows"]:
        key = w["key"]
        if key not in files:
            continue
        row = window(root / key, w, prev["protocol"]["K"], jobs[key])
        turn.extend_window(root, arm, row, refs)
        check_inputs(root, row, refs, sealed)
        rows.append(row)
        print(arm, "partial" if partial else "full", len(rows), "/", len(files), key, flush=True)
    require(len(rows) == len(files), "missing replay windows")
    boxes, report = vehicles(root, rows, partial)
    require(vis.snapshot(root, files) == files and all(sha(e.ROOT / k) == v for k, v in sealed.items()),
            "predictions or controls changed during scoring")
    groups = {g: summary([w for w in rows if w["key"] in cohort["keys"]], arm, refs, partial)
              for g, cohort in report["groups"].items() if g != "all"}
    out = summary(rows, arm, refs, partial)
    gates = old.gates(groups["curves"], arm)
    if partial:
        gates["eligible"] = False
        for ref in ("vs_V3", "vs_I"):
            gates[ref]["passed"] = None
    out.update(arm=arm, partial=partial, eligible=not partial, active=[w["key"] for w in rows if w["gate_applied"]],
               inference=manifest, arms=(arm, *old.CONTROLS, *refs), groups=groups, gates=gates, windows=rows,
               driver_matches_V3=len(rows), environment=env, lpips=identity, files_sha256=files,
               protocol=dict(protocol, primary="沿用 sensor、guard 的门槛，同列 object。车辆匹配要求 IoU ≥ 0.50。",
                   latency="按窗累加推理链和实际调用的检测及身份预处理，已含截止检测。以秒计。独立诊断与评分不计入。",
                   strict="相对 object 还要求大右转车辆召回严格提高，FlashRender 和全流程中位数下降，全流程 P95 不增。部分回放只做诊断。"),
               source_sha256=sealed)
    verdicts(out, report)
    return out, boxes, report


def paths(arm, partial):
    root = arm_path(arm)
    prefix = arm + ("-partial" if partial else "")
    return (root / ("partial.json" if partial else "metrics.json"),
            RUN / "vehicles" / f"{prefix}-boxes.json", RUN / "vehicles" / f"{prefix}-scores.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm")
    parser.add_argument("--partial", action="store_true", help="All metrics on completed windows, diagnostics only")
    parser.add_argument("--check", action="store_true", help="Read-only recomputation including detection")
    args = parser.parse_args()
    dest, det, scores = paths(args.arm, args.partial)
    frozen = read(dest)["keys"] if args.partial and args.check else None
    metrics, boxes, report = evaluate(args.arm, args.partial, frozen)
    vis.write(det, boxes, args.check, args.partial)
    report["pred_boxes_sha"] = sha(det)
    vis.write(scores, report, args.check, args.partial)
    for path in (det, scores):
        metrics["source_sha256"][str(path.relative_to(e.ROOT))] = sha(path)
    vis.write(dest, metrics, args.check, args.partial)
    print(dest, metrics["n_windows"], "windows", metrics["n_routes"], "routes")
    for name, g in [(args.arm, report["groups"]), *report["references"].items()]:
        right = g["large_right"]
        print(name, right["windows"], "large right turns", right["pooled"]["matched"], "/",
              right["pooled"]["real"], "MAE", right["route_mean"]["mae"]["mean"],
              "recall", right["route_mean"]["recall"]["mean"])
    print("curve-01", report["example"].get("8"))
    print(metrics["latency_s"][args.arm], metrics["acceptance"], metrics["strict_vs_object"])


if __name__ == "__main__":
    main()
