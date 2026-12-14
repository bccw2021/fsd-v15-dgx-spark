"""Offline CPU scoring for completed FlashRender replays.

Run from the project root with python3 -B -m V3.evaluate runs/<experiment>/replay.
This module reads recorded future frames and poses. Keep it out of inference.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import platform
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
JOINT = ROOT / "runs/v2-joint-20261213"
I = ROOT / "runs/v2-camera-i-20261213/final"
REPLAY = ROOT / "runs/v2-driver-rejoin-20261213/score.py"
# The camera-I archive contains predictions. Labels come from the earlier joint replay.
FROZEN = {
    JOINT / "score.json": "bf834dd1199d23114af6eb58a2915897a007357b03e7653d819b554a880113d8",
    JOINT / "track.py": "08bbc013b513f3c31a79e41dded2cde4520fccba028b8b340b8bad25697eb6d2",
    REPLAY: "5e6a48a1c3b51ca0e8658affb715398962bfccb51d09eca2d80c06dc0c3816af",
    I / "gpu.json": "8206f070f65a22ef76695e826ffd4887bd61dfa6b258129ec1ae68cb7d2f5e23",
}
VIDEO = (9, 256, 448, 3)
SHORT = np.arange(9) / 10
LONG = np.arange(1, 9) / 2
FILES = ("result.json", "driver.json", "input.npy", "rgb.npy")
ARMS = ("V3", "I", "repeat")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pixels(path, shape=VIDEO):
    x = np.load(path, allow_pickle=False)
    require(x.shape == shape and x.dtype == np.uint8, f"{path} must be uint8 {shape}")
    return x


def checked_rgb(path, meta):
    """Bind the cut-off RGB and rendered sequence to the same replay record."""
    anchor = pixels(path / "input.npy", VIDEO[1:])
    clip = pixels(path / "rgb.npy")
    for field, value in (("input_sha256", anchor), ("rgb_sha256", clip)):
        digest = hashlib.sha256(np.ascontiguousarray(value)).hexdigest()
        require(meta.get(field) == digest, f"{path.name} V3 {field} mismatch")
    return anchor, clip


def archived_module(path):
    spec = spec_from_file_location(f"v3_offline_{path.stem}", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def snapshot(root):
    """Check completion before opening any labels. Do not silently skip partial windows."""
    dirs = sorted(p for p in root.iterdir() if p.is_dir() and p.name!="viewer-images" and not p.name.startswith("."))
    require(1 <= len(dirs) <= 47, f"{root} needs 1 to 47 replay directories")
    result = {}
    for p in dirs:
        for name in FILES:
            require((p / name).is_file(), f"incomplete replay {p / name}")
        meta = read(p / "result.json")
        require(meta["key"] == p.name and meta["seed"] == 17, f"{p} key or seed mismatch")
        result[p.name] = {name: sha(p / name) for name in FILES}
    return result


def check_driver(driver, original):
    key = original["key"]
    for field in ("key", "cutoff_frame", "source_sha256", "frame", "history_ids", "seed",
                  "history_timestamp_s", "history_speed_mps", "speed_timestamp_s", "horizon_seconds"):
        require(driver[field] == original[field], f"{key} changed {field}")
    heading, camera = driver["heading"], driver["camera"]
    for field in ("input_sha256", "steering_timestamp_s", "steering_angle_deg"):
        require(heading[field] == original["heading"][field], f"{key} changed {field}")
    scores = np.array(driver["scores"])
    paths = np.array(driver["trajectories"])
    selected = driver["selected"]
    require(scores.shape == (3,) and paths.shape == (3, 8, 2) and np.isfinite(scores).all()
            and np.isfinite(paths).all() and type(selected) is int
            and selected == int(scores.argmax()) == camera["selected"], f"{key} invalid top-1 selection")
    require(driver["seed"] == 17 and driver["horizon_seconds"] == LONG.tolist()
            and camera["times_s"] == SHORT.tolist() and heading["right_positive"]
            and heading["trajectory_times_s"] == LONG.tolist()
            and heading["times_s"] == SHORT[1:].tolist(), f"{key} coordinate or horizon mismatch")
    xy = np.array(camera["xy_m"])
    yaw = np.array(camera["yaw_right_deg"])
    angles = np.array(heading["trajectory_yaw_right_deg"])
    require(xy.shape == (9, 2) and yaw.shape == (9,) and angles.shape == (8,)
            and all(np.isfinite(x).all() for x in (xy, yaw, angles))
            and not xy[0].any() and yaw[0] == 0 and np.array_equal(xy[5], paths[selected, 0])
            and yaw[5] == angles[0] and np.array_equal(yaw[1:], heading["yaw_right_deg"]),
            f"{key} camera not aligned with the selected path")


def yaw_error(pred, target):
    return np.abs((np.asarray(pred) - target + 180.) % 360. - 180.)


def driving(driver, ref, recorded, speed):
    """Compute errors from the saved candidates, never using recorded poses to select top-1."""
    paths = np.array(driver["trajectories"])
    distance = np.linalg.norm(paths - ref["trajectory"], axis=-1)
    selected = driver["selected"]
    top = distance[selected]
    best = int(distance.mean(axis=1).argmin())
    cv = np.column_stack((speed * LONG, np.zeros(8)))
    cv_error = np.linalg.norm(cv - ref["trajectory"], axis=1)
    long_yaw = yaw_error(driver["heading"]["trajectory_yaw_right_deg"], ref["recorded_yaw_right_deg"])
    xy = np.array(driver["camera"]["xy_m"])[1:]
    delta = np.linalg.norm(xy - recorded["xy_m"], axis=1)
    yaw = yaw_error(driver["camera"]["yaw_right_deg"][1:], recorded["yaw_right_deg"])
    trajectory = dict(top1_ADE_m=top.mean(), top1_FDE_m=top[-1], oracle_minADE_m=distance[best].mean(),
                      oracle_FDE_at_minADE_m=distance[best, -1], oracle_minFDE_m=distance[:, -1].min(),
                      baseline_ADE_m=cv_error.mean(), baseline_FDE_m=cv_error[-1],
                      yaw_deg=long_yaw.mean(), last_yaw_deg=long_yaw[-1])
    camera = dict(xy_m=delta.mean(), yaw_deg=yaw.mean(), last_xy_m=delta[-1], last_yaw_deg=yaw[-1])
    return dict(selected=selected, scores=driver["scores"], minADE_index=best,
                minFDE_index=int(distance[:, -1].argmin()), trajectory=trajectory, camera=camera,
                selected_xy_m=paths[selected].tolist(), candidate_errors_m=distance.tolist(),
                top1_errors_m=top.tolist(), baseline_errors_m=cv_error.tolist(),
                trajectory_yaw_errors_deg=long_yaw.tolist(), camera_xy_errors_m=delta.tolist(),
                camera_yaw_errors_deg=yaw.tolist(), request_deg=driver["camera"]["yaw_right_deg"][1:])


def references(w, driver, replay):
    key = w["key"]
    # Reread raw frame times, fused poses and historical CAN samples, and check source hashes.
    ref = replay.driver_reference(w["source"], driver)
    require(ref["available"], f'{key} {ref["reason"]}')
    require(ref == w["reference"], f"{key} recorded trajectory or source changed")
    ids = w["cutoff"] + np.arange(9) * 2
    err = np.asarray(w["timestamps_s"]) - ref["cutoff_timestamp_s"] - SHORT
    require(np.array_equal(ids, w["raw_frame_indices"]) and max(abs(err)) <= .025
            and driver["history_speed_mps"][-1] == w["speed_mps"], f"{key} video alignment")
    truth = pixels(JOINT / "truth" / (key + ".npy"))
    require(replay.digest(truth) == w["truth_sha256"], f"{key} altered video reference")
    # The +0.1 ... +0.8 s poses have a different time grid from the 4 s trajectory.
    folder = replay.RAW_CACHE / ref["snapshot"] / "raw_data" / ref["folder"] / "global_pose"
    x, q = [np.load(folder / f, allow_pickle=False)[ids] for f in ("frame_positions", "frame_orientations")]
    pose = replay.relative(x, np.stack([replay.camera_from_ecef(v) for v in q]), np.arange(9))[1:]
    xy = pose[:, [2, 0], 3] * [1., -1.]
    yaw = np.degrees(np.arctan2(pose[:, 0, 2], pose[:, 2, 2]))
    np.testing.assert_allclose(xy, w["recorded"]["xy_m"], rtol=0, atol=1e-8)
    np.testing.assert_allclose(yaw, w["recorded"]["yaw_right_deg"], rtol=0, atol=1e-8)
    return ref, dict(xy_m=xy.tolist(), yaw_right_deg=yaw.tolist()), truth


def tracking(flow, goal, real_angles):
    if flow["angles_deg"] is None or real_angles is None:
        return None
    angle = np.asarray(flow["angles_deg"])
    gap = abs(angle - goal)
    return dict(tracking_mae_deg=gap.mean(), last_gap_deg=gap[-1],
                observed_mae_deg=abs(angle - real_angles).mean(), amplitude_deg=abs(angle[-1]),
                request_deg=abs(goal[-1]))


def window(path, w, job, replay, track, lp):
    key = w["key"]
    old = I / "cases" / key
    require(sha(old / "driver.json") == job["driver_sha256"]
            and sha(old / "result.json") == job["result_sha256"], f"{key} changed camera-I record")
    drivers = {"V3": read(path / "driver.json"), "I": read(old / "driver.json")}
    meta = {"V3": read(path / "result.json"), "I": read(old / "result.json")}
    times = {a: m["seconds"]["total"] for a, m in meta.items()}
    require(all(np.isfinite(x) and x > 0 for x in times.values()), f"{key} invalid timing")
    original = drivers["I"]
    require(original["key"] == key and job["source"] == meta["I"]["source"] == w["source"]
            and meta["I"]["seed"] == 17 and np.array_equal(np.load(old / "K.npy"), replay.K),
            f"{key} camera-I identity")
    for d in drivers.values():
        check_driver(d, original)
    anchor, video = checked_rgb(path, meta["V3"])
    clips = {"V3": video, "I": pixels(old / "rgb.npy")}
    require(replay.digest(clips["I"]) == job["rgb_sha"] == meta["I"]["rgb_sha"], f"{key} camera-I RGB")
    ref, recorded, truth = references(w, original, replay)
    require(np.array_equal(anchor, truth[0]), f"{key} different cutoff image")
    clips["repeat"] = np.repeat(anchor[None], 9, axis=0)
    # The tracker receives only pixels. A broken step invalidates the full angular track.
    flow = {a: track.measure(v) for a, v in {**clips, "real": truth}.items()}
    drive = {a: driving(d, ref, recorded, w["speed_mps"]) for a, d in drivers.items()}
    goals = {a: v["request_deg"] for a, v in drive.items()}
    goals.update(repeat=goals["V3"], real=recorded["yaw_right_deg"])
    stats = {a: tracking(f, goals[a], flow["real"]["angles_deg"]) for a, f in flow.items()}
    images = {a: replay.image_scores(v, truth, lp) for a, v in clips.items()}
    np.testing.assert_allclose(drive["I"]["top1_errors_m"], ref["errors_m"], rtol=0, atol=1e-8)
    np.testing.assert_allclose(drive["I"]["trajectory"]["baseline_ADE_m"], ref["baseline_ade_m"], rtol=0, atol=1e-8)
    checks = {k: drivers["V3"][k] == original[k]
              for k in ("trajectories", "scores", "selected", "camera", "heading", "joint")}
    checks["shared_features"] = drivers["V3"]["shared"]["sha256"] == original["shared"]["sha256"]
    return dict(key=key, route=w["route"], source=w["source"], cutoff=w["cutoff"], speed_mps=w["speed_mps"],
                input_sha256=meta["V3"]["input_sha256"], rgb_sha256=meta["V3"]["rgb_sha256"],
                truth_sha256=w["truth_sha256"], recorded=recorded,
                raw_frame_indices=w["raw_frame_indices"], timestamps_s=w["timestamps_s"],
                reference={f: ref[f] for f in ("folder", "snapshot", "future_frame_indices", "future_timestamp_s",
                           "trajectory", "recorded_yaw_right_deg", "baseline_trajectory", "raw_sha256")},
                matches_I=checks, seconds=times, driving=drive, images=images, flow=flow, stats=stats)


def average(rows):
    """Average identically structured numeric summaries, one vote per row."""
    if not rows:
        return None
    if isinstance(rows[0], dict):
        return {k: average([r[k] for r in rows]) for k in rows[0]}
    return float(mean(rows))


def by_route(rows):
    groups = defaultdict(list)
    for w in rows:
        groups[w["route"]].append(w)
    return dict(sorted(groups.items()))


def summary(w):
    out = {"images": {a: w["images"][a]["mean"] for a in ARMS}}
    for field in ("trajectory", "camera"):
        out[field] = {a: d[field] for a, d in w["driving"].items()}
    return out


def motion_summary(rows):
    arms = (*ARMS, "real")
    failures = {a: [w["key"] for w in rows if w["flow"][a]["angles_deg"] is None] for a in arms}
    valid = [w for w in rows if all(w["stats"][a] is not None for a in arms)]
    routes = {r: average([w["stats"] for w in group]) for r, group in by_route(valid).items()}
    return dict(valid_windows=len(valid), valid_routes=len(routes), valid_keys=[w["key"] for w in valid],
                failed_keys=failures, by_route=routes, route_mean=average(list(routes.values())),
                window_mean=average([w["stats"] for w in valid]))


def summarize(rows):
    grouped = by_route(rows)
    routes = {r: average([summary(w) for w in group]) for r, group in grouped.items()}
    latency = {}
    for a in ("I", "V3"):
        samples = [w["seconds"][a] for w in rows]
        latency[a] = dict(mean=mean(samples), median=float(np.median(samples)),
                          p95=float(np.percentile(samples, 95))) if samples else None
    return dict(n_windows=len(rows), n_routes=len(routes), future_frames=len(rows) * 8,
                keys=[w["key"] for w in rows], route_mean=average(list(routes.values())),
                window_mean=average([summary(w) for w in rows]),
                by_route={r: dict(n_windows=len(grouped[r]), keys=[w["key"] for w in grouped[r]], **s)
                          for r, s in routes.items()}, motion=motion_summary(rows), latency_s=latency)


def evaluate(root):
    files = snapshot(root)
    for path, digest in FROZEN.items():
        require(sha(path) == digest, f"changed archive {path}")
    prior = read(JOINT / "score.json")
    cohorts = {"original": 23, "curves": 24}
    labels = {w["key"]: w for group in cohorts for w in prior[group]["windows"]}
    jobs = {j["key"]: j for j in read(I / "gpu.json")}
    require(len(labels) == len(jobs) == 47 and labels.keys() == jobs.keys()
            and all(len(prior[k]["windows"]) == n for k, n in cohorts.items()), "invalid V2 scope")
    require(files.keys() <= labels.keys(), f"unknown replay keys {files.keys() - labels.keys()}")
    replay = archived_module(REPLAY)  # Disables CUDA before importing torch.
    track = archived_module(JOINT / "track.py")
    lp, identity = replay.metric_loader()
    require(lp is not None and identity == prior["lpips"], f"LPIPS package or weights changed {identity}")
    rows = []
    for key in jobs:
        if key in files:
            w = window(root / key, labels[key], jobs[key], replay, track, lp)
            rows.append(w)
            print(f"{len(rows)}/{len(files)} {key} LPIPS V3/I/repeat",
                  *(round(w["images"][a]["mean"]["lpips"], 5) for a in ARMS), flush=True)
    require(snapshot(root) == files, "replay changed during evaluation")
    out = summarize(rows)
    out["groups"] = {g: summarize([w for w in rows if w["key"] in prior[g]["keys"]]) for g in cohorts}
    out["windows"] = rows
    out["mismatch_keys"] = {k: [w["key"] for w in rows if not w["matches_I"][k]] for k in rows[0]["matches_I"]}
    out["worse_lpips_than"] = {a: [w["key"] for w in rows
                                  if w["images"]["V3"]["mean"]["lpips"] > w["images"][a]["mean"]["lpips"]]
                               for a in ("I", "repeat")}
    out["protocol"] = dict(
        source="comma2k19 前视历史回归，共 47 个可选窗口，24 条行程。所有指标只计列出的窗口。",
        video="448×256 RGB。画质仅计未来 8 帧。重复基线使用截止实拍，排除时刻零重建。",
        coordinate="融合定位估计，相机原点 x 前 y 左，米。朝向角右转为正，度。",
        trajectory="首选按模型分数。oracle 为覆盖诊断。恒速采用截止 CAN 速度直行。",
        aggregation="先按帧、再按窗、最后按行程等权。另列按窗口等权的均值。",
        motion="背景光流从各自第零帧开始估算。仅三组和实拍都可测时汇总。重复基线对照 V3 的请求。画质保留跟踪失败窗。",
        latency="各自 result.json 的 seconds.total，逐窗统计。I 使用已有计时，两个流程的计时边界可能不同。",
        seed=17, horizon_seconds=prior["horizon_seconds"], K=prior["K"])
    out["lpips"] = identity
    out["environment"] = dict(device="CPU", python=platform.python_version(), numpy=np.__version__,
                              torch=replay.torch.__version__, opencv=replay.cv2.__version__)
    out["files_sha256"] = files
    out["source_sha256"] = {str(p.relative_to(ROOT)): sha(p) for p in (*FROZEN, Path(__file__).resolve())}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--check", action="store_true", help="Recompute and compare without writing")
    args = parser.parse_args()
    out = evaluate(args.replay)
    path = args.replay / "scores.json"
    raw = json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.check:
        require(path.read_text(encoding="utf-8") == raw, "scores differ from recomputation")
    else:
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(raw, encoding="utf-8")
        tmp.replace(path)
    print(path, out["n_windows"], "windows", out["n_routes"], "routes")
    print(json.dumps(out["route_mean"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
