"""CPU-only evaluation after replay. Never import this file into prediction or training."""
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
from PIL import Image, ImageDraw, ImageFont

from V3.evaluate import JOINT, ROOT, pixels, read, require, sha
from V3.viewer import digest, png

RUN = ROOT / "runs/v3-continuity-20261214"
OUT = RUN / "identity"
PREV = ROOT / "runs/v3-visibility-20261214"
TRUTH = ROOT / "runs/v3-memory-20261213/vehicles/truth-boxes.json"
SEALED = {
    TRUTH: "a4c63d43ce3b8aa36bb4c5c8add0bad15199b5977ce7936407f9e5649ef84eba",
    PREV / "vehicles/object-boxes.json": "9d45895652de7876f0bc2505ed1e5fc562c8602a755c77210973209cfb742b80",
    PREV / "vehicles/object-scores.json": "d4eeca63866b9628fb22cca6e118fd3afc880e75146b284284ce6f1caa2f6576",
    PREV / "object/metrics.json": "7f73b635c82902ec958ef3d23aaa93ead6f08ef96934dfd25f5355fc8ed2f6ff",
}

# Visually reviewed consecutive recorded images at 10 Hz in the original 448 x 256 crop.
# The observer was Codex, not an independent human annotator. Detector outlines were
# visible during review. Keep the existing curve-01 right-hand coordinates unchanged.
REVIEW = [
    dict(key="curve-01", name="深色轿车", start=1,
         evidence="左向车头、浅色前灯、双轮和窗线一路向左，+0.8 秒只剩尾角，止于 +0.7 秒。",
         boxes=[[166,108,296,156], [121,108,259,159], [76,108,224,161], [30,110,184,165],
                [0,112,145,167], [0,112,107,170], [0,111,69,167]]),
    dict(key="curve-01", name="右方银色车", start=6,
         evidence="沿用既有目视框。深色后窗、两侧尾灯和保险杠从右边缘向内移动。+0.5 秒仅露出 8 列，身份不确定。",
         boxes=[[413,109,448,145], [390,109,439,143], [369,108,416,142]]),
    dict(key="curve-03", name="白色轿车", start=1,
         evidence="夜景中间横穿的白车。车顶、侧窗和后轮持续向左，未与其他车交叉。",
         boxes=[[244,105,399,157], [215,97,374,149], [189,90,349,142], [162,88,324,140],
                [136,90,297,141], [112,90,276,145], [90,89,259,145], [65,87,233,140]]),
    dict(key="curve-04", name="路旁白车", start=4,
         evidence="左缘进入的白车，黑色侧窗、白色车尾和右侧深车之间的空隙连续。+0.3 秒只露出一角。",
         boxes=[[0,112,42,133], [7,109,67,130], [34,108,91,128], [58,107,116,127], [84,104,142,125]]),
    dict(key="curve-05", name="红色厢式车", start=2,
         evidence="暗红车头、浅色前灯、斜风挡由右向左移动并变大。+0.1 秒只露出车头。",
         boxes=[[380,101,440,132], [332,101,395,134], [283,101,349,135], [236,100,304,136],
                [184,99,258,136], [133,94,216,139], [76,95,170,139]]),
    dict(key="curve-06", name="米色轿车", start=1,
         evidence="宽后窗和水平红尾灯带清晰，位于右车道。车尾整体右移，始终在另一辆银车右边。",
         boxes=[[137,77,225,139], [157,74,244,135], [177,76,264,139], [198,81,282,140],
                [215,82,301,143], [236,82,321,144], [254,81,340,142], [270,83,356,143]]),
    dict(key="curve-06", name="银色 SUV", start=5,
         evidence="从左缘进入，侧面和深后窗逐渐露出，右上角红色尾灯延续。+0.4 秒只见极窄边缘。",
         boxes=[[0,90,39,133], [0,89,66,133], [6,89,90,132], [28,90,109,134]]),
    dict(key="curve-07", name="灰色轿车", start=1,
         evidence="紧随深色圆灯车，车头、斜风挡和右前轮从中间偏右移向左缘，始终在圆灯车后方。",
         boxes=[[229,104,314,148], [188,104,274,149], [145,104,242,152], [105,104,205,155],
                [67,106,167,158], [32,106,133,162], [0,112,105,169], [0,112,86,167]]),
]

PROTOCOL = dict(
    scope="comma2k19 同一批 47 个开发回放窗，未来 1 至 8 帧，名义 10 Hz。仅用于离线评分。",
    match="所有车辆合并一类。冻结检测器分数 ≥ 0.35。逐帧按原坐标 IoU 从高到低一对一配对，≥ 0.50 才计入。并列按实拍框、生成框序号升序。",
    association="实拍和生成各自只关联相邻帧。先按共同驾驶请求的转角差将上一帧框中心水平旋转，焦距 650.5432366、主点 223.5，宽高不变并裁至画面。双向最佳 IoU ≥ 0.30 且两端次优差均 ≥ 0.10 才连接。不跨漏检，不跨窗。不对实拍与生成间的配对做位移校正。",
    primary="continuous_pairs / real_pairs。实拍相邻对两端均匹配，且生成侧也独立连成同一对。另报每窗先求比例，再按有分母窗口和行程逐层等权。无分母记 null。",
    segments="至少连续 3 个实拍框的片段。full 为每帧均匹配且生成侧每步均连续。never 为全程未匹配。internal_gap 为两次匹配之间有漏帧。late_start 为首帧未匹配但之后匹配。tail_loss 为曾匹配、段尾未匹配。三类丢帧可重叠。end_loss 只看延至 +0.8 秒且曾匹配的片段。",
    risk="两端都有匹配，生成却未连为同一对，计入 unlinked_pairs。若生成端至少一端连向另一辆已匹配的实拍车，另计 switch_risk_pairs。可能由检测框漂移、校正误差引起。断链和零风险计数都无法证明真实身份。",
    review="单列实拍目视子集，按下列连续框直接连接。选择依据为相邻实拍图像里可区分的外观和运动。Codex 目视复核时可见实拍检测框。沿用 curve-01 右车原目视框。未使用新组输出选例。此子集非盲标，无人工身份真值。部分入画的起止帧仅限能辨认的区间。",
    limitations="同一检测器的弱标签。快速转动、近车运动、遮挡、画面裁切和模糊都能造成漏检或错配。片段可重复计入同一辆车，断开实拍关联也会减少分母。不能验证跨窗身份或由此推断真实车辆消失。与输入端轨迹编号无一一对应。",
    reviewed_tracks=REVIEW,
)


def write(path, data, check=False):
    encoded = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if check or path.exists():
        require(path.read_text(encoding="utf8") == encoded, f"recomputed results differ: {path}")
    else:
        with path.open("x", encoding="utf8") as f:
            f.write(encoded)


def iou(a, b):
    x, y, r, d = a
    u, v, s, t = b
    intersection = max(0, min(r, s) - max(x, u)) * max(0, min(d, t) - max(y, v))
    return intersection / ((r-x)*(d-y) + (s-u)*(t-v) - intersection)


def match(real, pred):
    """Reimplement frame-level matching without importing training or scoring modules."""
    candidates = sorted((-iou(a, b), i, j) for i, a in enumerate(real) for j, b in enumerate(pred))
    pairs, used = {}, set()
    for neg, i, j in candidates:
        if neg > -.5:
            break
        if i not in pairs and j not in used:
            pairs[i] = j
            used.add(j)
    return pairs


def project(box, delta_deg):
    x, y, r, d = box
    centre = .5 * (x + r)
    angle = math.atan((centre - 223.5) / 650.5432366) - math.radians(delta_deg)
    dx = 223.5 + 650.5432366 * math.tan(angle) - centre
    return [min(448, max(0, x + dx)), y, min(448, max(0, r + dx)), d]


def best(scores):
    """Strictly unambiguous choice among all candidates, even subthreshold runners-up."""
    order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    if order and scores[order[0]] >= .30 and (len(order) == 1 or scores[order[0]] - scores[order[1]] >= .10):
        return order[0]
    return None


def associate(before, after, delta_deg):
    scores = [[iou(project(a, delta_deg), b) for b in after] for a in before]
    backward = [best(col) for col in zip(*scores)]
    return {i: j for i, row in enumerate(scores) if (j := best(row)) is not None and backward[j] == i}


def chains(frames, links):
    """Partition every real detection once. A missing association always starts a new chain."""
    current, paths = {}, []
    for t, frame in enumerate(frames):
        previous = {j: current[i] for i, j in links[t-1].items()} if t else {}
        current = {}
        for i in range(len(frame)):
            if i not in previous:
                paths.append((t, []))
            current[i] = previous[i] if i in previous else paths[-1][1]
            current[i].append(i)
    return paths


def classify(a, b, links, first, second):
    if a is None or b is None:
        return "miss"
    if links.get(a) == b:
        return "continuous"
    if links.get(a) in second.values() or any(links.get(j) == b for j in first.values()):
        return "switch_risk"
    return "unlinked"


def segment(start, pred, states):
    """start is zero-based in the eight target images. No credit across a gap."""
    hits = [k for k, value in enumerate(pred) if value is not None]
    tail = bool(hits) and hits[-1] < len(pred)-1
    eligible = start + len(pred) == 8 and any(i < len(pred)-1 for i in hits)
    return dict(full=len(hits) == len(pred) and all(v == "continuous" for v in states),
                never=not hits, internal_gap=bool(hits) and hits[-1]-hits[0]+1 > len(hits),
                late_start=bool(hits) and hits[0] > 0, tail_loss=tail,
                end_eligible=eligible, end_loss=eligible and tail)


def window(key, route, real, pred, yaw, reviewed=None):
    require(len(real) == len(pred) == len(yaw) == 8, f"{key} expects eight futures")
    pairs = [match(a, b) for a, b in zip(real, pred)]
    deltas = [b-a for a, b in zip(yaw, yaw[1:])]
    generated = [associate(a, b, d) for a, b, d in zip(pred, pred[1:], deltas)]
    if reviewed is None:
        reference = [associate(a, b, d) for a, b, d in zip(real, real[1:], deltas)]
        paths = [(t, indices, None) for t, indices in chains(real, reference)]
    else:
        paths = reviewed
    tracks = []
    for start, indices, name in paths:
        observed = [pairs[start+k].get(i) for k, i in enumerate(indices)]
        states = [classify(a, b, generated[t], pairs[t], pairs[t+1])
                  for t, (a, b) in enumerate(zip(observed, observed[1:]), start)]
        item = dict(start=start+1, real=indices, pred=observed, edges=states)
        if name:
            item["name"] = name
        if len(indices) >= 3:
            item["segment"] = segment(start, observed, states)
        tracks.append(item)
    edges = [v for tr in tracks for v in tr["edges"]]
    segments = [tr["segment"] for tr in tracks if "segment" in tr]
    counts = dict(real_boxes=sum(map(len, real)), matched_boxes=sum(map(len, pairs)),
                  real_pairs=len(edges), continuous_pairs=edges.count("continuous"),
                  missed_pairs=edges.count("miss"), unlinked_pairs=edges.count("unlinked")+edges.count("switch_risk"),
                  switch_risk_pairs=edges.count("switch_risk"), segments=len(segments))
    for k in ("full", "never", "internal_gap", "late_start", "tail_loss", "end_eligible", "end_loss"):
        counts[k] = sum(s[k] for s in segments)
    require(counts["real_boxes"] == sum(len(tr["real"]) for tr in tracks), f"{key} real coverage")
    return dict(key=key, route=route, counts=counts, tracks=tracks, generated_links=generated)


def group(rows):
    pooled = {k: sum(r["counts"][k] for r in rows) for k in rows[0]["counts"]}
    routes = defaultdict(list)
    for w in rows:
        counts = w["counts"]
        if counts["real_pairs"]:
            routes[w["route"]].append(counts["continuous_pairs"] / counts["real_pairs"])
    route_scores = {r: mean(v) for r, v in routes.items()}
    rate = pooled["continuous_pairs"] / pooled["real_pairs"] if pooled["real_pairs"] else None
    return dict(windows=len(rows), routes=len({w["route"] for w in rows}),
                paired_windows=sum(map(len, routes.values())), paired_routes=len(routes),
                pooled=pooled, rate=rate, route_mean=mean(route_scores.values()) if route_scores else None,
                by_route=route_scores)


def review_paths(key):
    real, paths = [[] for _ in range(8)], []
    for tr in REVIEW:
        if tr["key"] == key:
            first = tr["start"]-1
            indices = []
            for t, box in enumerate(tr["boxes"], first):
                indices.append(len(real[t]))
                real[t].append(box)
            paths.append((first, indices, tr["name"]))
    return real, paths


def boxes(record):
    frames = record["frames"]
    for frame in frames:
        for box in frame:
            x, y, r, d = box["xyxy"]
            require(0 <= x < r <= 448 and 0 <= y < d <= 256 and .35 <= box["score"] <= 1
                    and box["label"] in ("car", "bus", "truck"), "invalid vehicle detection")
    return [[box["xyxy"] for box in frame] for frame in frames]


def audit(arm):
    require(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", arm) and arm != "protocol", "invalid arm")
    root = PREV if arm == "object" else RUN
    path = root / "vehicles" / f"{arm}-boxes.json"
    for p, expected in SEALED.items():
        require(sha(p) == expected, f"changed control {p}")
    real, pred = read(TRUTH), read(path)
    baseline = read(PREV / "vehicles/object-scores.json")
    cases = read(PREV / "object/metrics.json")["windows"]
    keys = {w["key"] for w in cases}
    require(pred["side"] == arm and pred["model"] == baseline["model"], "detector or arm changed")
    require(len(cases) == len(keys) == 47 and keys == pred["windows"].keys() == real["windows"].keys(),
            "expected 47 identical windows")
    rows, reviewed, crops = [], [], {}
    for w in cases:
        key, route = w["key"], w["route"]
        a, b = real["windows"][key], pred["windows"][key]
        folder = root / arm / key
        meta = read(folder / "result.json")
        require(a["route"] == b["route"] == route == meta["route"] and key == meta["key"]
                and meta["history"][-1] == w["cutoff"] and w["input_sha256"] == meta["input_sha256"]
                and meta["seed"] == 17 and meta["trace"]["variant"] == arm, f"{key} misaligned replay")
        clip = pixels(folder / "rgb.npy")
        truth = pixels(JOINT / "truth" / f"{key}.npy")
        require(digest(clip) == b["digest"] == meta["rgb_sha256"]
                and digest(truth) == a["digest"] == w["truth_sha256"], f"{key} changed RGB")
        trial = boxes(b)
        current = window(key, route, boxes(a), trial, w["request_deg"])
        rows.append(current)
        manual, paths = review_paths(key)
        if paths:
            item = window(key, route, manual, trial, w["request_deg"], paths)
            item["cutoff"] = w["cutoff"]
            reviewed.append(item)
            crops[key] = (truth, clip)
    groups = {name: group([w for w in rows if w["key"] in cohort["keys"]])
              for name, cohort in baseline["groups"].items()}
    if arm == "object":
        for w, old in zip(rows, baseline["windows"]):
            require(old["key"] == w["key"], "different scoring order")
            expected = [{hit["real_index"]: hit["pred_index"] for hit in f["pairs"]} for f in old["frames"]]
            for tr in w["tracks"]:
                require(tr["pred"] == [expected[t].get(i) for t, i in enumerate(tr["real"], tr["start"]-1)],
                        f"{w['key']} frame match differs from original scoring")
    tracked = [*SEALED, path, OUT / "protocol.json", Path(__file__).resolve()]
    report = dict(arm=arm, command=f"python3 -B -m V3.continuity.identity_eval {arm}",
                  environment=dict(device="CPU", python=platform.python_version(),
                                   numpy=np.__version__, pillow=PIL.__version__),
                  sha256={str(p.relative_to(ROOT)): sha(p) for p in tracked},
                  groups=groups, windows=rows, review=dict(summary=group(reviewed), windows=reviewed))
    return report, crops


def sheet(report, frames):
    """Show identical, unshifted recorded coordinates in both rows, including missed frames."""
    arm = report["arm"]
    paper = Image.new("RGB", (1592, 1680), "#111b28")
    pen = ImageDraw.Draw(paper)
    font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    light, dim, hit, miss, broken = "#edf4fa", "#9cb3ca", "#61d6b3", "#fc917d", "#f7cc62"

    def label(x, y, value, size=18, color=light):
        pen.text((x, y), value, fill=color, font=ImageFont.truetype(font, size, index=2), anchor="lm")

    counts = report["review"]["summary"]["pooled"]
    label(30, 34, f"弯道车辆连续性  /  {arm}", 29)
    label(1180, 34, f'连续匹配 {counts["continuous_pairs"]} / {counts["real_pairs"]} 对', 24, hit)
    label(30, 83, "实拍与生成使用相同取景范围。暗格为未纳入目视区间。", 18, dim)
    label(650, 83, "绿线  本帧有匹配", 18, hit)
    label(880, 83, "红线  本帧无匹配", 18, miss)
    label(1120, 83, "黄线  两帧均匹配，跨帧未连上", 18, broken)
    for t in range(8):
        label(245 + t*168 + 45, 127, f"+0.{t+1} 秒", 18)
    lookup = {(w["key"], tr["name"]): tr for w in report["review"]["windows"] for tr in w["tracks"]}
    for i, case in enumerate(REVIEW):
        key, name = case["key"], case["name"]
        tr = lookup[key, name]
        y = 152 + i*181
        label(30, y+22, key, 19, dim)
        label(30, y+59, name, 21)
        label(30, y+119, f'{tr["edges"].count("continuous")} / {len(tr["edges"])} 对', 18, dim)
        label(187, y+37, "实拍", 17, dim)
        label(187, y+116, "生成", 17)
        for t in range(8):
            x = 245 + t*168
            pen.rectangle([x, y, x+159, y+154], fill="#19283a")
        for j, (a, b, c, d) in enumerate(case["boxes"]):
            t = tr["start"] + j
            x = 245 + (t-1)*168
            # A 40:19 crop includes a small border. Slide only to avoid out-of-bounds.
            scale = math.ceil(1.15 * max((c-a)/40, (d-b)/19))
            w, h = 40*scale, 19*scale
            u = max(0, min(448-w, (a+c-w)//2))
            v = max(0, min(256-h, (b+d-h)//2))
            for index, side in enumerate(frames[key]):
                crop = Image.fromarray(side[t, v:v+h, u:u+w])
                paper.paste(crop.resize((160, 76), Image.Resampling.BILINEAR), (x, y + index*79))
            pen.rectangle([x, y+155, x+159, y+158], fill=hit if tr["pred"][j] is not None else miss)
            if j and tr["edges"][j-1] in ("unlinked", "switch_risk"):
                pen.rectangle([x-6, y+79, x-3, y+158], fill=broken)
    label(30, 1620, "连续对要求实拍目视车框与生成检测框逐帧交并比 ≥ 0.50，且生成端能独立关联。画面统一双线性缩放。", 17, dim)
    label(30, 1650, "来源为 comma2k19 开发回放的 6 个弯道窗。仅供目视复核。模糊、错位和漏检都可能断开关联，不能据此认定车辆身份。", 17, dim)
    return np.asarray(paper)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", help="object for the previous replay, or the name of a scored continuity arm")
    parser.add_argument("--check", action="store_true", help="Check the saved protocol, results and pixels read-only")
    args = parser.parse_args()
    if not args.check:
        OUT.mkdir(exist_ok=True, parents=True)
    write(OUT / "protocol.json", PROTOCOL, args.check)
    report, frames = audit(args.arm)
    write(OUT / f"{args.arm}.json", report, args.check)
    png(OUT / f"{args.arm}.png", sheet(report, frames), args.check)
    for name, summary in (*report["groups"].items(), ("review", report["review"]["summary"])):
        c = summary["pooled"]
        print(args.arm, name, c["continuous_pairs"], "/", c["real_pairs"], "route mean", summary["route_mean"],
              "gaps", c["internal_gap"], "end loss", c["end_loss"], "/", c["end_eligible"])


if __name__ == "__main__":
    main()
