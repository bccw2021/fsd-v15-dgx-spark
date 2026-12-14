"""Offline CPU audit after scoring. Use python3 -B -m V3.late.identity ARM [--partial] [--check]."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import platform
import re
from statistics import mean

import numpy as np
import PIL

from V3.continuity import identity_eval as original
from V3.evaluate import JOINT, ROOT, pixels, read, require, sha
from V3.viewer import digest, png

RUN = ROOT / "runs/v3-late-20261214"
OUT = RUN / "identity"
OLD = original.RUN
FROZEN = {
    original.TRUTH: original.SEALED[original.TRUTH],
    Path(original.__file__).resolve(): "a836f201d2ca5725676c4ff46b85ef60191c2ec6f0b1da1b5723155f2774afbc",
    OLD / "identity/protocol.json": "bbc1e0091db30924701adeae86a4c65e9a44be20f56f9ca54cfed47452a5a19d",
    OLD / "identity/stable.json": "14264829f4309837841f6cea69c0c71b798f62724239764aaf2da760845b8043",
    OLD / "ids/manifest.json": "8733dd1c2c310726cd85de034f2f09c1bb66aba01ac16b3eb2ca5d9d7c4acf78",
    OLD / "stable/metrics.json": "9d2e133172c30fb3db686e88ed7717a16654d5e218a54dff3454e6be680bfb77",
    OLD / "vehicles/stable-boxes.json": "311e84698aa1acd59f95e7f659ead7a44006ecb70f2964d75a9734334d33719f",
    OLD / "vehicles/stable-scores.json": "dc2c487099e4eaf16951fb89c286fbf5d70633fd790a1de8d8232707b6254b6a",
}

RULES = dict(
    scope="沿用旧协议和固定 8 段实拍目视框。预览限 7 个大角度窗，正式统计为 47 窗。仅供回放评分。",
    late="late 只用第 5 至 8 帧与其中 5→6、6→7、7→8 三步。按原规则截断片段，至少连续 3 帧才计段。末帧丢失分母为延至第 8 帧且此前曾匹配的段。全段与后四帧各自计算。",
    end="end 为第 8 帧全部实拍框。独立于连续片段和之前是否匹配，不用预测结果筛选实拍分母。",
    recall="行程等权先按有实拍框的帧求召回，再按窗口和完整行程逐层等权。合并按框计数。目视框只覆盖选取车辆，不计查准率。",
    shift="先按 IoU ≥ 0.50 一对一配对。剩余框按原顺序降至 0.30 计入 near，中心差为生成减实拍，单位像素。其余为低重叠或无框，不能认定车辆消失。",
    changes="gained、lost 记录相对 stable 新命中和失配的实拍框下标，从 0 起。未配对预测另记 extra。身份跳变仅指固定协议下疑似换车的相邻对，断链也可能源于误检、漏检或运动估计误差。",
    IDs="输入端采用原有截止宽图关联记录。独立复核来源，不把输入编号当成生成后的身份。实拍未来仅用于评分。",
)


def assignments(real, pred):
    """Independent ordered greedy matching. Relaxing the gate keeps all prior matches."""
    candidates = sorted((-original.iou(a, b), i, j) for i, a in enumerate(real) for j, b in enumerate(pred))
    strict, near, taken = {}, {}, set()
    for neg, i, j in candidates:
        if neg > -.30:
            break
        if i in strict or i in near or j in taken:
            continue
        (strict if neg <= -.50 else near)[i] = j
        taken.add(j)
    return strict, near


def offset(a, b, i, j):
    return dict(real_index=i, pred_index=j, iou=original.iou(a, b),
                dx_px=(b[0]+b[2]-a[0]-a[2])/2, dy_px=(b[1]+b[3]-a[1]-a[3])/2)


def diagnose(t, real, pred, baseline, official=None):
    strict, near = assignments(real, pred)
    previous = original.match(real, baseline)
    if official is not None:
        pairs = official["pairs"]
        require(official["t"] == t and official["real"] == len(real) and official["predicted"] == len(pred)
                and official["matched"] == len(pairs) == len(strict)
                and official["matched_loose"] == len(strict)+len(near)
                and {p["real_index"]: p["pred_index"] for p in pairs} == strict
                and all(math.isclose(p["overlap"], original.iou(real[p["real_index"]], pred[p["pred_index"]]),
                                     abs_tol=1.e-12) for p in pairs), f"frame {t} disagrees with vehicle scoring")
    row = dict(t=t, real=len(real), matched=len(strict), near=[offset(real[i], pred[j], i, j) for i, j in near.items()],
               gained=sorted(strict.keys()-previous.keys()), lost=sorted(previous.keys()-strict.keys()),
               low_or_absent=sorted(set(range(len(real)))-strict.keys()-near.keys()))
    if official is not None:
        row.update(predicted=len(pred), extra=sorted(set(range(len(pred)))-set(strict.values())))
    return row


def detection(rows, first, reviewed):
    """Macro recall and pooled box counts have different denominators."""
    frames = [f for w in rows for f in w["frames"][first-1:]]
    routes = defaultdict(list)
    for w in rows:
        valid = [f["matched"]/f["real"] for f in w["frames"][first-1:] if f["real"]]
        if valid:
            routes[w["route"]].append(mean(valid))
    real = sum(f["real"] for f in frames)
    hits = sum(f["matched"] for f in frames)
    predicted = None if reviewed else sum(f["predicted"] for f in frames)
    near = [pair for f in frames for pair in f["near"]]
    by_route = {route: mean(vals) for route, vals in routes.items()}
    return dict(real=real, matched=hits, recall=hits/real if real else None,
                route_mean=mean(by_route.values()) if by_route else None, by_route=by_route,
                valid_windows=sum(map(len, routes.values())), valid_routes=len(routes),
                predicted=predicted, extra=None if reviewed else predicted-hits,
                precision=hits/predicted if predicted else None,
                near=len(near), low_or_absent=real-hits-len(near),
                near_abs_dx_px=mean(abs(q["dx_px"]) for q in near) if near else None,
                near_abs_dy_px=mean(abs(q["dy_px"]) for q in near) if near else None,
                gained=sum(len(f["gained"]) for f in frames), lost=sum(len(f["lost"]) for f in frames))


def late_paths(paths):
    if paths is None:
        return None
    return [(max(4, start), ids[max(4-start, 0):], name)
            for start, ids, name in paths if start + len(ids) > 4]


def measure(w, real, pred, baseline, official=None, paths=None):
    key, route, yaw = w["key"], w["route"], w["request_deg"]
    require(len(real) == len(pred) == len(baseline) == len(yaw) == 8, f"{key} eight target frames required")
    row = original.window(key, route, real, pred, yaw, paths)
    # Mask both sides before t5. Keep absolute frame numbering for end-eligibility.
    empty = [[] for _ in range(4)]
    late = original.window(key, route, empty+real[4:], empty+pred[4:], yaw, late_paths(paths))
    frames = [diagnose(i+1, r, p, b, None if official is None else official[i])
              for i, (r, p, b) in enumerate(zip(real, pred, baseline))]
    for first, result in [(1, row), (5, late)]:
        counts = result["counts"]
        require(counts["real_boxes"] == sum(f["real"] for f in frames[first-1:])
                and counts["matched_boxes"] == sum(f["matched"] for f in frames[first-1:]),
                f"{key} inconsistent segment totals")
    row.update(cutoff=w["cutoff"], frames=frames, late=dict(counts=late["counts"], tracks=late["tracks"]))
    return row


def summary(rows, reviewed=False):
    result = original.group(rows)
    late = original.group([dict(route=r["route"], counts=r["late"]["counts"]) for r in rows])
    late["detection"] = detection(rows, 5, reviewed)
    result.update(late=late, end=detection(rows, 8, reviewed), detection=detection(rows, 1, reviewed))
    return result


def check_ids(folder, w, manifest):
    """Record the exact input chain, independently of the generated-side diagnostics."""
    key = w["key"]
    p = OLD / "ids" / f"{key}.json"
    record = read(p)
    expected = manifest["sha256"][key]
    require(sha(p) == expected and record["key"] == key and record["route"] == w["route"]
            and record["frame_ids"] == [w["cutoff"]+2*j for j in range(-3, 1)],
            f"{key} changed historical observations")
    tracking = folder["trace"]["shared"]["retrieval"]["tracking"]
    if not w["gate_applied"]:
        require(not tracking["proposals"], f"{key} unexpected historical proposals")
        return []
    require(tracking["identity"]["sha256"] == expected, f"{key} unverified historical tracks")
    ids = [t["id"] for t in tracking["proposals"]]
    require(len(ids) == len(set(ids)) and set(ids) <= {tr["id"] for tr in record["tracks"] if tr["trusted"]},
            f"{key} unexpected input IDs")
    return ids


def audit(arm, partial=False):
    require(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", arm), "invalid arm")
    root = OLD if arm == "stable" else RUN
    prefix = arm + ("-partial" if partial else "")
    boxes_path = root / f"vehicles/{prefix}-boxes.json"
    score_path = root / f"vehicles/{prefix}-scores.json"
    metrics_path = root / arm / ("partial.json" if partial else "metrics.json")
    for path, expected in FROZEN.items():
        require(sha(path) == expected, f"changed reference {path}")
    require(original.PROTOCOL == read(OLD / "identity/protocol.json"), "changed original protocol")
    stable, history = read(OLD / "stable/metrics.json"), read(OLD / "ids/manifest.json")
    prev = read(OLD / "vehicles/stable-boxes.json")
    archived = read(OLD / "identity/stable.json")
    real, pred, scores, metrics = read(original.TRUTH), read(boxes_path), read(score_path), read(metrics_path)
    require(scores["arm"] == metrics["arm"] == pred["side"] == arm and scores["partial"] is partial
            and metrics["partial"] is partial and scores["model"] == pred["model"] == prev["model"]
            and scores["pred_boxes_sha"] == sha(boxes_path)
            and scores["reference_boxes_sha"] == FROZEN[original.TRUTH], "unpaired detections")
    for path in (boxes_path, score_path):
        require(metrics["source_sha256"][str(path.relative_to(ROOT))] == sha(path), f"stale {path}")
    scope = set(stable["active"] if partial else stable["keys"])
    scored = {w["key"]: w for w in scores["windows"]}
    cases = {w["key"]: w for w in metrics["windows"]}
    require(len(scope) == (7 if partial else 47) and scope == cases.keys() == scored.keys() == pred["windows"].keys()
            and len(metrics["windows"]) == len(scores["windows"]) == len(scope), "incomplete cohort")
    rows, reviewed, crops = [], [], {}
    for w in stable["windows"]:
        key = w["key"]
        if key not in scope:
            continue
        trial, official = cases[key], scored[key]
        folder = root / arm / key
        meta = read(folder / "result.json")
        a, b = real["windows"][key], pred["windows"][key]
        require(all(w[k] == trial[k] for k in ("route", "cutoff", "input_sha256", "request_deg",
                                               "method", "truth_sha256", "gate_applied"))
                and meta["key"] == key and meta["history"][-1] == w["cutoff"] and meta["seed"] == 17
                and meta["trace"]["variant"] == arm and meta["input_sha256"] == w["input_sha256"]
                and a["route"] == b["route"] == w["route"] == official["route"] == meta["route"]
                and len(official["frames"]) == 8, f"{key} unpaired replay")
        clip = pixels(folder / "rgb.npy")
        truth = pixels(JOINT / "truth" / f"{key}.npy")
        require(digest(clip) == b["digest"] == meta["rgb_sha256"] == trial["rgb_sha256"]
                and digest(truth) == a["digest"] == w["truth_sha256"]
                and digest(truth[0]) == w["input_sha256"], f"{key} unpaired RGB")
        generated, baseline = original.boxes(b), original.boxes(prev["windows"][key])
        row = measure(w, original.boxes(a), generated, baseline, official["frames"])
        row["input_ids"] = check_ids(meta, w, history)
        rows.append(row)
        refs, paths = original.review_paths(key)
        if paths:
            reviewed.append(measure(w, refs, generated, baseline, paths=paths))
            crops[key] = truth, clip
    if arm == "stable":
        for actual, reference in ((rows, archived["windows"]), (reviewed, archived["review"]["windows"])):
            for item, old in zip(actual, (r for r in reference if r["key"] in scope), strict=True):
                require(all(item[k] == old[k] for k in ("key", "route", "counts", "tracks"))
                        and json.loads(json.dumps(item["generated_links"])) == old["generated_links"],
                        f"{item['key']} changed reference associations")
    groups = {}
    for name, cohort in read(OLD / "vehicles/stable-scores.json")["groups"].items():
        keys = scope.intersection(cohort["keys"])
        require(keys == set(scores["groups"][name]["keys"]), f"changed {name} group")
        if keys:
            groups[name] = summary([w for w in rows if w["key"] in keys])
    right = set(scores["groups"]["large_right"]["keys"])
    review = dict(summary=summary(reviewed, True), large_right=summary([w for w in reviewed if w["key"] in right], True),
                  windows=reviewed)
    require(len(right) == 5 and groups["large_right"]["pooled"]["real_pairs"] == 81
            and review["summary"]["pooled"]["real_pairs"] == 42
            and review["large_right"]["pooled"]["real_pairs"] == 28, "changed fixed associations")
    paths = [*FROZEN, boxes_path, score_path, metrics_path, Path(__file__).resolve()]
    report = dict(arm=arm, partial=partial, protocol=RULES, groups=groups, windows=rows, review=review,
                  command=f"python3 -B -m V3.late.identity {arm}" + (" --partial" if partial else ""),
                  sha256={str(p.relative_to(ROOT)): sha(p) for p in paths},
                  environment=dict(device="CPU", python=platform.python_version(), numpy=np.__version__,
                                   pillow=PIL.__version__))
    return report, crops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm")
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report, crops = audit(args.arm, args.partial)
    if not args.check:
        OUT.mkdir(parents=True, exist_ok=True)
    prefix = args.arm + ("-partial" if args.partial else "")
    original.write(OUT / f"{prefix}.json", report, args.check)
    png(OUT / f"{prefix}.png", original.sheet(report, crops), args.check)
    for name, g in (("large_right", report["groups"]["large_right"]), ("reviewed", report["review"]["large_right"])):
        late, end = g["late"]["pooled"], g["end"]
        print(prefix, name, "late pairs", late["continuous_pairs"], "/", late["real_pairs"],
              "late hits", late["matched_boxes"], "/", late["real_boxes"],
              "end", end["matched"], "/", end["real"], "loss", g["pooled"]["end_loss"], "/", g["pooled"]["end_eligible"])


if __name__ == "__main__":
    main()
