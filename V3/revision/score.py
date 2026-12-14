"""CPU comparison of completed causal replays against frozen V3, V2 I and repeat.

From the repository root: python3 -B -m V3.revision.score memory fast [--check]
Only this offline process reads the recorded future video.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path
import platform
from statistics import mean

import numpy as np

from V3 import evaluate as e
from V3.evaluate import average, by_route, pixels, read, require, sha

RUN = e.ROOT / "runs/v3-control-20261213"
PRIOR = e.ROOT / "runs/v3-flashrender-20261213/replay"
ARMS = ("memory", "fast", "aligned", "basefast", "meanflow")
CONTROLS = ("V3", "I", "repeat")
SEALED = {
    PRIOR / "scores.json": "702a2adf29e91e7c4058daed95ec46626c498f0a4428bbae95d532cda5c657e0",
    PRIOR / "verification.json": "49f2a224fcd8777d0d006d26914ae793951676a889b93111c6daf45f084ae7a4",
}


def snapshot(root):
    files = e.snapshot(root)
    for key, hashes in files.items():
        hashes["K.npy"] = sha(root / key / "K.npy")
    return files


@lru_cache(maxsize=1)
def metrics():
    # Archived scoring loads local LPIPS on CPU and sets torch to two threads.
    return e.archived_module(e.REPLAY), e.archived_module(e.JOINT / "track.py")


@lru_cache(maxsize=1)
def perceptual():
    return metrics()[0].metric_loader()


def archive(files):
    for path, digest in SEALED.items():
        require(sha(path) == digest, f"prior seal changed {path}")
    prev = read(PRIOR / "scores.json")
    verify = read(PRIOR / "verification.json")
    require(prev["n_windows"] == verify["windows"] == verify["shared_feature_matches"] == 47
            and verify["same_driving_as_I"] and not any(prev["mismatch_keys"].values()),
            "V3 driving identity or scope")
    require(files.keys() <= prev["files_sha256"].keys(), "unknown replay keys")
    for name, digest in prev["source_sha256"].items():
        require(sha(e.ROOT / name) == digest, f"changed scoring source {name}")
    for key in files:
        for name, digest in prev["files_sha256"][key].items():
            require(sha(PRIOR / key / name) == digest, f"{key} changed V3 {name}")
    return prev


def edge_mask(K, yaw_right_deg):
    """Target columns whose rays leave the cutoff horizontal FOV under yaw alone."""
    fx, cx = K[0][0], K[0][2]
    width = e.VIDEO[2]
    theta = np.arctan((np.arange(width) - cx) / fx) + np.deg2rad(yaw_right_deg)
    lo, hi = np.arctan((np.array([-.5, width - .5]) - cx) / fx)
    return (theta < lo) | (theta > hi)


def edges(clips, truth, K, request):
    frames, samples = [], []
    for i, yaw in enumerate(request, 1):
        cols = edge_mask(K, yaw)
        mae = None
        if cols.any():
            actual = truth[i][:, cols].astype(np.int16)
            mae = {a: float(np.abs(rgb[i][:, cols] - actual).mean()) for a, rgb in clips.items()}
            samples.append({a: {"mae": value} for a, value in mae.items()})
        frames.append(dict(columns=int(cols.sum()), mae=mae))
    return dict(frames=frames, mean=average(samples))


def check_case(path, arm, w, K):
    """Check identities before reading truth. Encoder call numbers can change between replays."""
    key = w["key"]
    prior = PRIOR / key
    meta, old = (read(p / "result.json") for p in (path, prior))
    d, original = (read(p / "driver.json") for p in (path, prior))
    for name in ("key", "seed", "source", "route", "history", "input_sha256", "wide_sha256", "projection"):
        require(meta[name] == old[name], f"{key} changed {name}")
    require(meta["driver_sha256"] == sha(path / "driver.json"), f"{key} driver hash")
    for p in (path, prior):
        require(np.array_equal(np.load(p / "K.npy", allow_pickle=False), K), f"{p} intrinsics")
    e.check_driver(d, original)
    for name in ("trajectories", "selected", "scores", "heading", "camera", "joint",
                 "encoder_weights_sha256", "checkpoint_sha256", "calibration_sha256"):
        require(d[name] == original[name], f"{key} changed driver {name}")
    trace, before = meta["trace"], old["trace"]
    require(trace["variant"] == arm and not meta.get("miniworld_loaded"), f"{key} arm mismatch")
    expected = "meanflow_epoch_20.safetensors" if arm == "meanflow" else "onpolicy_epoch_5.safetensors"
    steps = 2 if arm in ("basefast", "fast") else 4
    require(meta["checkpoint"] == expected and trace["method"]["steps"] == steps, f"{key} checkpoint or steps")
    shared = trace["shared"]
    require(shared["shared_sha256"] == d["shared"]["sha256"] == original["shared"]["sha256"]
            and d["shared"]["same_storage"] and shared["same_storage"] and shared["call"] == d["shared"]["call"]
            and shared["source_uve_sha"] == trace["source_sha256"] != shared["source_masked_sha"]
            and shared["delta_uve_rms"] > 0, f"{key} changed or unused shared cutoff feature")
    for name in ("noise_sha256", "clip_sha256", "target_c2w_m"):
        require(trace[name] == before[name], f"{key} changed {name}")
    if arm in ("basefast", "meanflow"):
        for name in ("source_sha256", "source_c2w_m", "camera_hashes"):
            require(trace[name] == before[name], f"{key} changed {name}")
    else:
        require(trace["source_c2w_m"] == trace["target_c2w_m"], f"{key} source not target-aligned")
    elapsed = meta["seconds"]["total"]
    require(np.isfinite(elapsed) and elapsed > 0, f"{key} invalid elapsed seconds")
    anchor, video = e.checked_rgb(path, meta)
    require(np.array_equal(anchor, pixels(prior / "input.npy", e.VIDEO[1:])), f"{key} changed input")
    return meta, old, anchor, video


def window(path, arm, w, K, job):
    key = w["key"]
    meta, baseline, anchor, clip = check_case(path, arm, w, K)
    replay, track = metrics()
    lp, _ = perceptual()
    truth = pixels(e.JOINT / "truth" / f"{key}.npy")
    require(replay.digest(truth) == w["truth_sha256"] and np.array_equal(anchor, truth[0]),
            f"{key} misaligned truth")
    # Reuse the sealed per-frame scores and tracks of the three controls. Only the
    # new edge diagnostic needs their RGB, verified against the original hashes.
    old = pixels(PRIOR / key / "rgb.npy")
    i = pixels(e.I / "cases" / key / "rgb.npy")
    require(replay.digest(old) == w["rgb_sha256"] and replay.digest(i) == job["rgb_sha"],
            f"{key} changed control pixels")
    clips = {arm: clip, "V3": old, "I": i, "repeat": np.broadcast_to(anchor, truth.shape)}
    request = w["driving"]["V3"]["request_deg"]
    flow = {arm: track.measure(clip), **w["flow"]}
    stats = {arm: e.tracking(flow[arm], request, flow["real"]["angles_deg"]), **w["stats"]}
    raw = {arm: replay.image_scores(clip, truth, lp), **w["images"]}
    images = {a: dict(v, mean=dict(v["mean"], last_lpips=v["frames"][-1]["lpips"])) for a, v in raw.items()}
    return dict(key=key, route=w["route"], source=w["source"], cutoff=w["cutoff"], speed_mps=w["speed_mps"],
                input_sha256=w["input_sha256"], rgb_sha256=meta["rgb_sha256"], truth_sha256=w["truth_sha256"],
                source_sha256=meta["trace"]["source_sha256"], driver_sha256=meta["driver_sha256"],
                request_deg=request, seconds={arm: meta["seconds"]["total"], **w["seconds"]},
                stages_s={arm: meta["seconds"], "V3": baseline["seconds"]},
                images=images, flow=flow, stats=stats, edge_proxy=edges(clips, truth, K, request))


def paired(rows, values):
    """Average the same rows for every column, first within each route."""
    routes = {r: average([values(w) for w in group]) for r, group in by_route(rows).items()}
    return dict(valid_windows=len(rows), valid_routes=len(routes), valid_keys=[w["key"] for w in rows],
                by_route=routes, route_mean=average(list(routes.values())),
                window_mean=average([values(w) for w in rows]))


def motion_summary(rows, arms):
    tracked = (*arms, "real")
    valid = [w for w in rows if all(w["stats"][a] is not None for a in tracked)]
    result = paired(valid, lambda w: {a: w["stats"][a] for a in tracked})
    result["failed_keys"] = {a: [w["key"] for w in rows if w["flow"][a]["angles_deg"] is None]
                             for a in tracked}
    # A model's coverage must be evaluated against the recording alone. Using the
    # joint intersection for both counts would hide every newly failed track.
    result["individual"] = {}
    for a in arms:
        own = [w for w in rows if w["stats"][a] is not None and w["stats"]["real"] is not None]
        result["individual"][a] = paired(own, lambda w: w["stats"][a])
    return result


def timing(seconds):
    require(all(np.isfinite(t) and t >= 0 for t in seconds), "invalid stage time")
    return dict(mean=mean(seconds), median=float(np.median(seconds)), p95=float(np.percentile(seconds, 95)))


def summarize(rows, arms):
    """Also usable for a report's intersection of multiple arms."""
    images = paired(rows, lambda w: {"images": {a: w["images"][a]["mean"] for a in arms}})
    edge_rows = [w for w in rows if w["edge_proxy"]["mean"] is not None]
    edge = paired(edge_rows, lambda w: {a: w["edge_proxy"]["mean"][a] for a in arms})
    columns = [f["columns"] for w in rows for f in w["edge_proxy"]["frames"]]
    edge.update(valid_frames=sum(c > 0 for c in columns), pixels=sum(columns) * e.VIDEO[1])
    latency, stages = {}, {}
    for a in arms:
        if a != "repeat":
            sec = [w["seconds"][a] for w in rows]
            latency[a] = dict(**timing(sec), within_horizon=sum(t < .8 for t in sec)) if sec else None
        if rows and a in rows[0].get("stages_s", {}):
            stages[a] = {name: timing([w["stages_s"][a][name] for w in rows])
                         for name in rows[0]["stages_s"][a]}
    return dict(n_windows=len(rows), n_routes=images["valid_routes"], keys=images["valid_keys"],
                future_frames=len(rows) * 8, route_mean=images["route_mean"], window_mean=images["window_mean"],
                by_route=images["by_route"], motion=motion_summary(rows, arms), edge_proxy=edge,
                latency_s=latency, stages_s=stages)


def gates(curves, arm):
    """A subset gives diagnostics only. Old valid V3 windows must stay measurable."""
    motion = curves["motion"]
    valid = motion["individual"]
    base, new = (set(valid[a]["valid_keys"]) for a in ("V3", arm))
    full = set(curves["keys"]) == {f"curve-{i:02}" for i in range(24)}
    coverage = dict(v3_valid=len(base), arm_valid=len(new), lost_keys=sorted(base-new),
                    recovered_keys=sorted(new-base), count_at_least_v3=len(new) >= len(base),
                    retained_all=base <= new)
    result = dict(eligible=full, coverage=coverage)
    means, yaw = curves["route_mean"], motion["route_mean"]
    for control in ("V3", "I"):
        i = means["images"] if means else None
        checks = dict(lpips=i[arm]["lpips"] < i[control]["lpips"] if i else None,
                      ssim=i[arm]["ssim"] >= i[control]["ssim"] if i else None,
                      yaw=yaw[arm]["tracking_mae_deg"] <= yaw[control]["tracking_mae_deg"] if yaw else None,
                      coverage=coverage["retained_all"] if i else None)
        result["vs_" + control] = dict(**checks, passed=all(checks.values()) if full else None)
    return result


def evaluate(root, arm):
    require(arm in ARMS, f"unknown arm {arm}")
    files = snapshot(root)
    prev = archive(files)
    replay, track = metrics()
    lp, identity = perceptual()
    require(lp is not None and identity == prev["lpips"], "changed LPIPS package or weights")
    env = dict(device="CPU", python=platform.python_version(), numpy=np.__version__,
               torch=replay.torch.__version__, opencv=track.cv2.__version__)
    require(env == prev["environment"], "different scoring environment from V3 controls")
    jobs = {j["key"]: j for j in read(e.I / "gpu.json")}
    rows = []
    arms = (arm, *CONTROLS)
    for w in prev["windows"]:
        key = w["key"]
        if key not in files:
            continue
        row = window(root / key, arm, w, prev["protocol"]["K"], jobs[key])
        rows.append(row)
        print(arm, f"{len(rows)}/{len(files)}", key, "LPIPS",
              *(round(row["images"][a]["mean"]["lpips"], 5) for a in arms), flush=True)
    require(len(rows) == len(files) and files == snapshot(root), "incomplete or changing replay")
    out = summarize(rows, arms)
    groups = {g: summarize([w for w in rows if w["key"] in prev["groups"][g]["keys"]], arms)
              for g in ("original", "curves")}
    out.update(arm=arm, arms=arms, groups=groups, windows=rows, gates=gates(groups["curves"], arm),
               driver_matches_V3=len(rows), environment=env, lpips=identity, files_sha256=files,
               source_sha256={**prev["source_sha256"], **{str(p.relative_to(e.ROOT)): sha(p)
                              for p in (*SEALED, Path(__file__).resolve())}})
    out["protocol"] = dict(
        video="448×256 RGB，只计未来 +0.1 到 +0.8 秒。last_lpips 只计末帧。先按帧、再按窗、最后按行程等权。",
        motion="从各自的第零帧开始跟踪，累计背景转角与驾驶请求比较。共同可测仅计所有方案和实拍均成功的窗。各方案另与实拍单独统计。",
        edge_proxy="按驾驶请求右正转角，只计水平射线超出截止中央视野的整列像素。RGB 绝对误差以 0 到 255 码值计，跳过无覆盖帧。仅为纯旋转方向近似，不判断平移、遮挡和宽图可见性。",
        gates="仅全 24 个弯道窗判定。LPIPS 严降、SSIM 不降、共同可测转角误差不增，同时原 V3 可测窗全部保留。时间另列。",
        latency="逐窗 seconds.total，V3 与 I 采用原有记录，计时边界可能不同。within_horizon 为耗时低于 0.8 秒的窗口数。",
        seed=17, K=prev["protocol"]["K"])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", nargs="+", choices=ARMS)
    parser.add_argument("--check", action="store_true", help="Read-only recomputation and byte comparison")
    args = parser.parse_args()
    for arm in args.arms:
        root = RUN / arm
        out = evaluate(root, arm)
        dest = root / "metrics.json"
        data = json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.check:
            require(dest.read_text(encoding="utf-8") == data, f"{arm} metrics changed")
        else:
            tmp = dest.with_suffix(".json.tmp")
            tmp.write_text(data, encoding="utf-8")
            tmp.replace(dest)
        print(dest, out["n_windows"], "windows", out["n_routes"], "routes", out["gates"])


if __name__ == "__main__":
    main()
