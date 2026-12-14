"""Build or check a local synchronized replay from complete, scored evidence on the CPU.

python3 -B -m V3.visibility.viewer bound [--check]
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from statistics import mean

import numpy as np

from V3.evaluate import JOINT, ROOT, pixels, read, require, sha
from V3.viewer import digest, png
from .visual import media

RUN = ROOT / "runs/v3-visibility-20261214"
OLD = ROOT / "runs/v3-memory-20261213"
SENSOR = ROOT / "runs/v3-turn-20261213/sensor"
ARCHIVE = ROOT / "runs/v3-flashrender-20261213/replay/scores.json"
LABEL = {"bound": "限制视觉校正", "object": "车辆记忆", "layers": "多层车辆记忆"}
GROUPS = dict(all="全部窗口", curves="弯道", large_right="大右转", right="右弯", original="常规路段")


def index(report):
    rows = {w["key"]: w for w in report["windows"]}
    require(len(rows) == len(report["windows"]) == 47 and all(k.replace("-", "").isalnum() for k in rows),
            "need all 47 unique replay windows")
    return rows


def by_trip(rows, metric):
    values = defaultdict(list)
    for row in rows:
        x = metric(row)
        if x is not None:
            values[row["route"]].append(x)
    return mean(mean(xs) for xs in values.values()) if values else None


def summaries(master, cars, arms):
    windows = index(master)
    groups = {}
    for group, label in GROUPS.items():
        keys = sorted(cars["sensor"]["groups"][group]["keys"],
                      key=lambda k: (-abs(windows[k]["request_deg"][-1]), k))
        rows = [windows[k] for k in keys]
        should = {"all": 47, "curves": 24, "large_right": 5, "right": 12, "original": 23}
        require(len(set(keys)) == len(keys) == should[group], f"{group} scope")
        common = [w for w in rows if all(w["stats"][a] for a in ("real", *arms))]
        frames = [f for w in rows for f in w["outside"]["frames"] if f["pixels"]]
        area = sum(f["pixels"] for f in frames)
        results = {}
        for a in arms:
            veh = cars[a]["groups"][group]
            require(set(keys) == set(veh["keys"]), f"{a} vehicle scope")
            m, p = veh["route_mean"], veh["pooled"]
            s = results[a] = dict(
                lpips=by_trip(rows, lambda w: w["images"][a]["mean"]["lpips"]),
                ssim=by_trip(rows, lambda w: w["images"][a]["mean"]["ssim"]),
                border=by_trip(rows, lambda w: w["outside"]["mean"][a]["mae"] if w["outside"]["mean"] else None),
                pooled=sum(f["pixels"]*f["metrics"][a]["mae"] for f in frames)/area if area else None,
                turn=by_trip(common, lambda w: w["stats"][a]["tracking_mae_deg"]),
                lost=[w["key"] for w in rows if not w["stats"][a] or not w["stats"]["real"]],
                color=m["mae"]["mean"], recall=m["recall"]["mean"], matched=p["matched"],
                real=p["real"], extra=p["extra"])
            if group in ("curves", "original", "all"):
                ref = master if group == "all" else master["groups"][group]
                require(set(keys) == set(ref["keys"]) and
                        all(abs(s[x]-ref["route_mean"]["images"][a][x]) < 1e-7 for x in ("ssim", "lpips"))
                        and (not area or abs(s["border"] - ref["outside"]["route_mean"][a]["mae"]) < 1e-6),
                        f"{group}/{a} different scope or aggregation")
        groups[group] = dict(label=label, keys=keys, routes=len({w["route"] for w in rows}),
                            common=len(common), commonRoutes=len({w["route"] for w in common}),
                            carWindows=veh["with_real_windows"], carRoutes=m["recall"]["routes"],
                            pixels=area, results=results)
    return groups


def verdicts(metrics, cars, arm):
    """Keep pairwise tracking separate from the all-version intersection shown in the table."""
    out = {}
    for trial, ref in (("guard", "sensor"), (arm, "sensor"), (arm, "guard")):
        report = metrics[trial]
        pair = report["groups"]["curves"]["comparisons"][ref]
        tests = {k: pair["checks"][k] for k in ("lpips", "ssim", "outside", "coverage", "yaw")}
        a, b = [cars[k]["groups"]["large_right"] for k in (trial, ref)]
        for name, metric in (("color", "mae"), ("recall", "recall")):
            x, y = [g["route_mean"][metric]["mean"] for g in (a, b)]
            tests[name] = (x is not None and y is not None and
                           (x < y if name == "color" else x >= y and a["pooled"]["matched"] > 0))
        tests["example"] = cars[trial]["example_success"]
        passed = all(tests.values())
        if "acceptance" in report:
            require(passed == report["acceptance"][ref]["passed"], "acceptance mismatch")
        turn = pair["route_mean"]
        out[trial+"-"+ref] = dict(trial=trial, ref=ref, checks=tests, passed=passed, count=pair["valid_windows"],
                                  angles=[turn[k]["tracking_mae_deg"] if turn else None for k in (ref, trial)])
    return out


def region(key, request, detected):
    # One fixed field of view per replay, shared by all models and all times.
    # On the hard case keep the entire visible path of the right-side vehicle in view.
    if key == "curve-01":
        return (336, 94)
    x, y = (392 if request > 1 else 56 if request < -1 else 224), 128
    if detected:
        def priority(b):
            l, _, r, _ = b
            return abs((l+r)/2-x)
        left, top, right, bottom = min(detected, key=priority)
        x, y = (left+right)/2, (top+bottom)/2
    return max(0, min(336, round(x-56))), max(0, min(192, round(y-32)))


def export(folder, check, archive, paths, metrics, cases, detections, vehicles):
    key = archive["key"]
    out = folder / "frames" / key
    require(not out.is_symlink(), "linked window")
    if not check:
        out.mkdir(exist_ok=True)
    truth = pixels(JOINT / "truth" / (key+".npy"))
    require(digest(truth) == archive["truth_sha256"] and digest(truth[0]) == archive["input_sha256"],
            f"{key} wrong recorded frames")
    ids, times = archive["raw_frame_indices"], np.array(archive["timestamps_s"])
    require(ids == list(range(archive["cutoff"], archive["cutoff"]+17, 2)) and
            np.all(abs(times-times[0]-np.arange(9)/10) <= .025), f"{key} alignment")
    request = archive["driving"]["V3"]["request_deg"]
    frames = [dict(target=ids[i+1], request=request[i], recorded=archive["recorded"]["yaw_right_deg"][i],
                   views={}, manual=None) for i in range(8)]
    for side, boxes in detections.items():
        evidence = boxes["windows"][key]
        require(evidence["route"] == archive["route"] and len(evidence["frames"]) == 8, "detection scope")
        if side == "truth":
            clip = truth
        else:
            w, v = cases[side][key], vehicles[side][key]
            require(all(w[k] == archive[k] for k in ("route", "input_sha256", "truth_sha256", "cutoff", "source"))
                    and w["request_deg"] == request and v["route"] == w["route"] and len(v["frames"]) == 8,
                    f"{key} unpaired {side}")
            path = paths[side] / key / "rgb.npy"
            require(sha(path) == metrics[side]["files_sha256"][key]["rgb.npy"], f"changed {path}")
            clip = pixels(path)
            require(digest(clip) == w["rgb_sha256"], f"{key} changed prediction")
        require(digest(clip) == evidence["digest"], f"{key} box evidence drift")
        for i, frame in enumerate(frames):
            png(out / f"{side}-{i+1}.png", clip[i+1], check)
            item = frame["views"][side] = dict(boxes=[b["xyxy"] for b in evidence["frames"][i]])
            if side == "truth":
                continue
            f, im = v["frames"][i], w["images"][side]["frames"][i]
            require(f["t"] == i+1 and f["real"] == len(frame["views"]["truth"]["boxes"])
                    and f["predicted"] == len(item["boxes"]) and f["matched"] == len(f["pairs"])
                    and abs(abs(truth[i+1].astype(np.int16)-clip[i+1]).mean()-im["mae"]) < 1e-6,
                    f"{key} {side} frame drift")
            if "right_vehicle" in f:
                manual = f["right_vehicle"]
                require(frame["manual"] in (None, manual["xyxy"]), "inconsistent manual region")
                frame["manual"] = manual["xyxy"]
                item.update(iou=manual["generated_best_iou"], patch=manual["rgb_mae"])
            angles = w["flow"][side]["angles_deg"]
            item.update(lpips=im["lpips"], angle=angles[i] if angles else None,
                        matched=[p["pred_index"] for p in f["pairs"]],
                        color=f["sum_absolute_rgb"]/f["real_pixels"]/3 if f["real_pixels"] else None)
    roi = region(key, request[-1], frames[-1]["views"]["truth"]["boxes"])
    for f in frames:
        f["roi"] = roi
    return dict(route=archive["route"], cutoff=ids[0], frames=frames)


def build(arm, check=False):
    require(arm.isidentifier() and arm not in ("sensor", "guard", "truth"), "invalid arm")
    paths = {"sensor": SENSOR, "guard": OLD/"guard", arm: RUN/arm}
    folder = RUN / arm / "viewer"
    require(not any(p.is_symlink() for p in (RUN, RUN/arm, folder, folder/"frames", folder/"index.html")),
            "linked viewer folder")
    archive = index(read(ARCHIVE))
    reference = OLD / "vehicles/truth-boxes.json"
    boxes = {"truth": read(reference)}
    metrics, cases, cars, vehicles, links = {}, {}, {}, {}, {}
    for a, path in paths.items():
        dest = (RUN if a == arm else OLD) / "vehicles"
        bp, vp = dest/f"{a}-boxes.json", dest/f"{a}-scores.json"
        s = metrics[a] = read(path/"metrics.json")
        c = cars[a] = read(vp)
        b = boxes[a] = read(bp)
        cases[a], vehicles[a] = index(s), index(c)
        require(s["arm"] == b["side"] == c["arm"] == a and s["driver_matches_V3"] == 47 and
                cases[a].keys() == vehicles[a].keys() == archive.keys() == b["windows"].keys() and
                b["model"] == c["model"] == dict(boxes["truth"]["model"], threads=b["model"]["threads"])
                and not c.get("partial") and c["pred_boxes_sha"] == sha(bp)
                and c["reference_boxes_sha"] == sha(reference), f"{a} mismatched evidence")
        links[a] = [os.path.relpath(p, folder) for p in (path/"metrics.json", vp)]
    groups = summaries(metrics[arm], cars, paths)
    verdict = verdicts(metrics, cars, arm)
    if not check:
        (folder/"frames").mkdir(parents=True, exist_ok=True)

    def job(key):
        return key, export(folder, check, archive[key], paths, metrics, cases, boxes, vehicles)

    with ThreadPoolExecutor(max_workers=3) as pool:
        windows = dict(pool.map(job, sorted(archive)))
    example = windows["curve-01"]["frames"][-1]
    require(example["manual"] == [369, 108, 416, 142] and
            all((example["views"][a]["iou"] >= .5) == cars[a]["example_success"] for a in paths),
            "changed curve-01 check")
    names = {"truth": "未来实拍", "sensor": "扩幅基线", "guard": "特征保留", arm: LABEL.get(arm, arm)}
    data = dict(arm=arm, names=names, cases=windows, groups=groups, verdict=verdict, links=links,
                times={a: metrics[a]["latency_s"][a] for a in paths})
    data["video_sha256"] = media(folder, data, check)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    html = HTML.replace("@@DATA@@", payload)
    page = folder/"index.html"
    if check:
        require(page.read_text(encoding="utf-8") == html, "page or media drift")
    else:
        tmp = page.with_suffix(".tmp")
        with tmp.open("x", encoding="utf-8") as f:
            f.write(html)
        tmp.replace(page)
    print(page, "47 windows, 8 frames × 4 views, 5 turns in video", sha(page))


HTML = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>转弯时的车辆可见性 · V3</title>
<style>
*{box-sizing:border-box}
:root{--ink:#12293c;--dim:#536a79;--teal:#08695d;--line:#d6e1e6;--warning:#9b4212}
body{margin:0;color:var(--ink);background:#f0f4f5;font:14px/1.6 "Noto Sans CJK SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main,.wrap{width:min(96%,1840px);margin:auto}
header{background:#102333;color:white;padding:15px 0}
header p{font-size:13px;color:#bfd1dc;margin:2px 0 0}
h1,h2{margin:0;font-weight:650;font-size:22px}h2{font-size:18px}
a{color:var(--teal);text-underline-offset:4px}header a{color:#a9efdc}
.row,.bar{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.bar{justify-content:space-between}
nav.row{gap:20px}
small,.note{font-size:13px;font-weight:400;color:var(--dim)}
.note{margin:6px 0}.muted{color:var(--dim)}
#message{border-left:4px solid currentColor;margin:12px 0;padding:8px 14px;font-weight:550}
.ok{color:var(--teal)}.bad{color:var(--warning)}
#message.ok{background:#ddf2eb}#message.bad{background:#fff1e2}
button,select{background:white;color:var(--ink);font:inherit;cursor:pointer;border:1px solid #bacbd3;border-radius:6px;min-height:34px;padding:3px 11px}
select{max-width:100%;min-width:0}button:hover,select:hover{border-color:var(--teal);color:var(--teal)}
button:disabled{opacity:.42;cursor:default}
input{cursor:pointer;accent-color:var(--teal)}
label{display:inline-flex;align-items:center;gap:5px;cursor:pointer}
:focus-visible{outline:3px solid #27a6a2;outline-offset:2px}
#case{max-width:min(260px,100%)}#play{background:var(--teal);color:white;border-color:var(--teal);min-width:74px}
#transport{padding:10px 0 6px}#slider{flex:1;min-width:110px}
#clock{color:var(--teal);font-size:18px}
#tiles{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin-top:10px}
article{min-width:0;background:#fff;border-radius:9px;overflow:hidden;border:1px solid var(--line)}
article:last-child{border-color:#52a794}
article .bar{font-weight:600;padding:8px 11px;gap:5px;overflow-wrap:anywhere}
article:last-child .bar{background:#daf2eb;color:#105a4b}
canvas{width:100%;height:auto;display:block;background:#132b3c}canvas.full{cursor:crosshair}
canvas.detail{border-top:4px solid white;image-rendering:pixelated}
.stats{padding:7px 11px;font-size:13px}.stats b{display:block;font-size:14px;margin-bottom:4px}
#caption,#place,#status{overflow-wrap:anywhere}
section{background:white;border:1px solid var(--line);border-radius:10px;margin:14px 0;padding:16px 20px}
#examples{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin-top:10px}
#examples button{text-align:left;padding:10px 13px;overflow-wrap:anywhere}
#examples span{display:block;font-size:13px;color:var(--dim)}
.scroll{overflow:auto;margin:9px 0}
table{border-collapse:collapse;width:100%;white-space:nowrap}
td,th{font-size:13px;text-align:right;border-bottom:1px solid var(--line);padding:9px 10px}
td:first-child,th:first-child{text-align:left;font-weight:600}
th{color:#435665;background:#f0f5f7;font-weight:550}
tr.highlight{background:#e9f7f3}
details{margin:8px 0}summary{color:var(--teal);cursor:pointer}
.links{display:flex;flex-wrap:wrap;gap:7px 18px;padding-top:7px}
footer{margin-bottom:26px;color:var(--dim)}
@media(max-width:1050px){#tiles{grid-template-columns:repeat(2,minmax(0,1fr))}#examples{grid-template-columns:1fr}}
@media(max-width:650px){
main,.wrap{width:94%}h1{font-size:20px}h2{font-size:16px}
section{padding:13px}#message{font-size:13px}.row,.bar{gap:6px}
article .bar,.stats{padding:6px 7px;font-size:12px}.stats b{font-size:12px}
#tiles{gap:6px}article small{display:none}#slider{order:10;flex-basis:100%}
#case{width:200px}button,select{padding:4px 8px}#caption,.note{font-size:12px}}
@media(max-width:350px){#tiles{grid-template-columns:1fr}}
</style></head>
<body><header><div class="bar wrap">
<div><h1>转弯时的车辆可见性</h1>
<p>V3　/　comma2k19 单前视　·　47 窗离线回放　·　未来 0.8 秒　·　重复开发样本，无独立测试</p></div>
<nav class="row"><a href="curve-01.png">末帧对照图</a><a href="comparison.mp4">五倍慢放</a><a href="#results">验收与指标 ↓</a></nav>
</div></header>
<main>
<div id="message"></div>
<div class="bar" id="view">
<div class="row"><select aria-label="回放范围" id="group"></select>
<div class="row"><button id="prev" aria-label="上一窗">‹</button><select id="case" aria-label="窗口"></select><button id="next" aria-label="下一窗">›</button></div></div>
<div class="row"><label><input type="checkbox" id="boxes">显示车框</label><button id="reset">重置放大位置</button></div>
</div>
<div id="transport" class="row">
<button id="back" aria-label="上一帧">−</button><button id="play">▶ 慢放</button><button id="forward" aria-label="下一帧">＋</button>
<input type="range" min="1" max="8" step="1" value="8" id="slider" aria-label="未来帧">
<b id="clock"></b><select aria-label="播放速度" id="speed"><option value="2">每秒 2 帧</option><option value="5">每秒 5 帧</option><option value="10">每秒 10 帧</option></select>
</div>
<div class="bar"><b id="place"></b><span id="status" role="status"></span></div>
<div id="tiles"></div>
<p class="note" id="caption"></p>
<p class="note">未来实拍仅供评分和查看，预测端只用截止帧及此前的信息。点击任意整图可同步放大同一处。用 ← → 逐帧查看，空格播放或暂停。</p>
<section><h2>定位失配与误差较大的画面</h2>
<p class="note">按本次预测的逐帧结果定位。按下按钮可跳至相应画面并显示车框。单帧只供排查，验收使用完整分组。</p>
<div id="examples"></div></section>
<section id="results">
<div class="bar"><h2>固定验收条件</h2><a href="../../../../V3/visibility/PLAN.md">实验计划 ↗</a></div>
<p class="note">主对照为扩幅基线，另与上轮特征保留比较。弯道 24 窗要求 LPIPS 和越界色差下降，SSIM 不降，共同可测的转角跟随误差不升，原有可测窗全部保留。</p>
<p class="note">5 个大右转还须实拍车框色差下降、召回不降且有实际匹配。另核查 curve-01 末帧右侧车，按固定目视框计算交并比（IoU），达到 0.50 才算通过。</p>
<div class="scroll"><table id="checks"></table></div>
<p class="note">验收表按每对版本与实拍共同可跟踪的弯道比较。下表的跟随误差只统计三版与实拍都能跟踪的窗口。跟踪缺测时，画质仍计分。</p>
</section>
<section><div class="bar"><h2>同窗得分</h2><select id="scope" aria-label="统计范围"></select></div>
<p class="note" id="sample"></p>
<div class="scroll"><table id="scores"></table></div>
<p class="note" id="counts"></p>
<details><summary>展开跟踪失败的窗口与按像素汇总的越界色差</summary><div class="scroll"><table id="missing"></table></div></details>
<p class="note">按有效帧、窗口、完整行程逐级等权。LPIPS 衡量感知差异，SSIM 衡量结构相似度。色差均为 RGB 平均绝对误差（0～255）。越界指采样位置落在截止宽图外。车框色差取实拍检测框并集。空区域不计分。跟随误差比较光流估算的背景转角与驾驶请求。</p>
<p class="note">YOLOv5s 将小汽车、公交车和卡车合并，置信分至少 0.35，按 IoU 从高到低一对一匹配，门槛 0.50。召回只计有实拍框的帧。匹配框和额外预测框按帧合计，同一辆车可反复出现。检测框是弱标签，匹配不能确认车辆身份。</p>
</section>
<section><h2>每窗生成八帧的耗时</h2>
<div class="scroll"><table id="timing"></table></div>
<p class="note">DGX Spark · NVIDIA GB10。以 47 窗的单次总耗时计，包含适用的主机检测和推理链，未计原片预抽帧、初始化、写盘、评分与网页展示。慢放速度与推理速度无关。</p>
</section>
<section><h2>来源与限制</h2>
<p class="note">原片每秒 20 帧，每隔两帧取样，实拍与预测均为 448 × 256 像素。各版共用冻结驾驶请求、种子 17 和 4 步采样。Wan 解码输出直接评分。记录机位与请求机位存在差异。没有按角度移动参考车框。画面用于离线研究，不能据此判断新行程表现。</p>
<div id="links" class="links"></div></section>
<footer>V3　/　FlashRender　·　单前视研究原型　·　仅供离线回放</footer></main>
<script id="payload" type="application/json">@@DATA@@</script>
<script>
'use strict';
const $=id=>document.getElementById(id), d=JSON.parse($('payload').textContent);
const sides=Object.keys(d.names), models=sides.slice(1), arm=d.arm, name=k=>d.names[k];
const n=(x,p=2)=>x==null?'缺测':Number(x).toFixed(p), deg=x=>x==null?'缺测':(x<0?'左 ':'右 ')+n(Math.abs(x))+'°';
const value=(x,unit,p=2)=>x==null?'缺测':n(x,p)+unit;
const menu=(id,rows)=>$(id).replaceChildren(...rows.map(([k,label])=>new Option(label,k)));
let key='curve-01', t=8, pin=null, rev=0, current=null, playing=false, timer;
function pause(){clearTimeout(timer);playing=false;$('play').textContent='▶ 慢放'}
function box(ctx,rect,color,dashed=false){
 const [l,t,r,b]=rect;ctx.setLineDash(dashed?[6,4]:[]);
 ctx.lineWidth=3;ctx.strokeStyle='#00162699';ctx.strokeRect(l,t,r-l,b-t);
 ctx.lineWidth=1.8;ctx.strokeStyle=color;ctx.strokeRect(l,t,r-l,b-t)
}
function draw(){
 if(!current)return;
 const {frame,images}=current, [x,y]=pin||frame.roi, show=$('boxes').checked;
 for(const [j,a] of sides.entries()){
  const item=frame.views[a], full=$('full-'+a).getContext('2d'), detail=$('detail-'+a).getContext('2d');
  full.drawImage(images[j],0,0);
  detail.imageSmoothingEnabled=false;detail.drawImage(images[j],x,y,112,64,0,0,448,256);
  if(show){
   item.boxes.forEach((rect,i)=>box(full,rect,!j?'#66e2ff':item.matched.includes(i)?'#69ffae':'#ffa860'));
   if(frame.manual)box(full,frame.manual,'#ffdb6a',true)
  }
  box(full,[x+1,y+1,x+111,y+63],'#fff',true)
 }
 $('caption').textContent='白色虚线内为放大区域（112 × 64 像素）。'+(pin?'已固定自选位置，计分区域不变。':'下排为同位置放大细节。')+
  (show?'蓝框为实拍检测，绿框为已匹配预测，橙框为未匹配预测。'+(frame.manual?'黄虚线为实拍目视框。':''):'')+
  (frame.manual?'右侧车 IoU 单独对照实拍目视框。':'')+'行程 '+d.cases[key].route
}
function card(a,frame){
 const v=frame.views[a], real=frame.views.truth.boxes.length;
 let primary='实拍检测 '+real+' 框', sub='仅作对照 · 不输入预测端';
 let info=frame.manual?'固定右侧车目视框':'整帧匹配采用实拍检测框';
 if(a!=='truth'){
  primary=frame.manual?'右侧车 IoU '+n(v.iou,3)+(v.iou>=.5?' · 已匹配':' · 未匹配'):'实拍框色差 '+n(v.color);
  sub='整帧匹配 '+v.matched.length+' / '+real+'　额外预测 '+(v.boxes.length-v.matched.length);
  info='LPIPS '+n(v.lpips,4)+'　背景 '+deg(v.angle)
 }
 const tone=frame.manual&&a!=='truth'?(v.iou>=.5?'ok':'bad'):'';
 return '<article><div class="bar">'+name(a)+'<small>'+(a==='truth'?'仅作参照':a)+'</small></div>'+
  '<canvas class="full" width="448" height="256" aria-label="'+name(a)+'整图" id="full-'+a+'"></canvas>'+
  '<canvas class="detail" width="448" height="256" aria-label="'+name(a)+'放大区域" id="detail-'+a+'"></canvas>'+
  '<div class="stats"><b class="'+tone+'">'+primary+'</b>'+sub+'<br><span class="muted">'+info+'</span></div></article>'
}
async function display(){
 const sequence=++rev, start=performance.now(), w=d.cases[key], frame=w.frames[t-1];
 clearTimeout(timer);current=null;$('status').dataset.state='busy';$('status').textContent='同步读取中';
 $('slider').value=t;$('back').disabled=t===1;$('forward').disabled=t===8;
 // While decoding, keep the last complete set and its original time and caption together.
 try{
  const images=await Promise.all(sides.map(async a=>{
   const img=new Image();img.src='frames/'+key+'/'+a+'-'+t+'.png';await img.decode();return img
  }));
  if(sequence!==rev)return;
  $('clock').textContent='+0.'+t+' 秒';
  $('tiles').innerHTML=sides.map(a=>card(a,frame)).join('');
  current={frame,images};draw();
  $('place').textContent=key+'　·　截止原帧 '+w.cutoff+' → '+frame.target+'　·　请求 '+deg(frame.request)+'　·　记录 '+deg(frame.recorded);
  $('status').textContent='已同步　'+t+' / 8';$('status').dataset.state='ready';
  if(playing)timer=setTimeout(step,Math.max(0,1000/+$('speed').value-performance.now()+start))
 }catch(e){
  if(sequence!==rev)return;
  pause();$('tiles').replaceChildren();$('clock').textContent=$('place').textContent=$('caption').textContent='';
  $('status').dataset.state='error';$('status').textContent='无法同步，请检查 frames/'+key+' 中的第 '+t+' 帧。';console.error(e)
 }
}
function step(){t=t%8+1;display()}
function seek(frame){pause();t=Math.min(8,Math.max(1,frame));display()}
function select(k){
 pause();pin=null;
 const keys=d.groups[$('group').value].keys;
 key=keys.includes(k)?k:keys[0];
 menu('case',keys.map(x=>[x,x+' · '+deg(d.cases[x].frames[7].request)]));$('case').value=key;display()
}
function move(dir){const list=d.groups[$('group').value].keys;select(list[(list.indexOf(key)+list.length+dir)%list.length])}
function examples(){
 const rows=Object.entries(d.cases).flatMap(([id,w])=>w.frames.map((f,i)=>{
  const v=f.views[arm], real=f.views.truth.boxes.length;
  return {id,i,missed:real-v.matched.length,real,lpips:v.lpips,delta:v.lpips-f.views.guard.lpips,color:v.color}
 }));
 const worst=metric=>rows.filter(r=>r[metric]!=null).sort((a,b)=>b[metric]-a[metric])[0];
 function add(title,row,describe){
  if(!row)return;
  const b=document.createElement('button');b.innerHTML='<b>'+title+'</b><span>'+row.id+'　+0.'+(row.i+1)+' 秒　·　'+describe(row)+'</span>';
  b.onclick=()=>{$('group').value='all';$('boxes').checked=true;t=row.i+1;select(row.id);$('view').scrollIntoView()};
  $('examples').append(b)
 }
 add('整帧未匹配实拍框最多',worst('missed'),r=>r.missed+' / '+r.real+' 框');
 add('实拍框区域色差最大',worst('color'),r=>'RGB 误差 '+n(r.color));
 const r=worst('delta');
 if(r.delta>0)add('比上轮退步最多',r,x=>'LPIPS 增加 '+n(x.delta,5));
 else add('感知差异最大',worst('lpips'),x=>'LPIPS '+n(x.lpips,5))
}
function table(id,headers,rows){
 $(id).innerHTML='<thead><tr>'+headers.map(h=>'<th scope="col">'+h+'</th>').join('')+'</tr></thead><tbody>'+
 rows.map(([a,...cells])=>'<tr class="'+(a===arm?'highlight':'')+'">'+cells.map(s=>'<td>'+s+'</td>').join('')+'</tr>').join('')+'</tbody>'
}
function stats(){
 const g=d.groups[$('scope').value], rows=Object.entries(g.results);
 $('sample').textContent=g.keys.length+' 窗，'+g.routes+' 个行程。共同可跟踪 '+g.common+' 窗，'+g.commonRoutes+' 个行程。有实拍车框 '+g.carWindows+' 窗，'+g.carRoutes+' 个行程。';
 table('scores',['版本','LPIPS ↓','SSIM ↑','越界色差 ↓','跟随误差 ↓','车框色差 ↓','召回 ↑','匹配 / 实拍框','额外预测框'],
  rows.map(([a,m])=>[a,name(a),n(m.lpips,5),n(m.ssim,5),n(m.border),value(m.turn,'°',4),n(m.color),
   m.recall==null?'缺测':n(100*m.recall)+'%',m.matched+' / '+m.real,m.extra]));
 $('counts').textContent='本组有 '+g.pixels.toLocaleString('zh-CN')+' 个越界像素。大右转按末帧请求右转超过 13.61° 划分。';
 table('missing',['版本','越界色差（像素等权）','跟踪失败（含实拍）'],
  rows.map(([a,m])=>[a,name(a),n(m.pooled),m.lost.join('、')||'无']))
}
function results(){
 const labels={lpips:'LPIPS',ssim:'SSIM',outside:'越界色差',yaw:'跟随误差',coverage:'跟踪覆盖',color:'车框色差',recall:'车辆召回',example:'右侧车匹配'};
 const main=d.verdict[arm+'-sensor'], other=d.verdict[arm+'-guard'];
 const verdict=g=>g.passed?'通过':'未通过';
 $('message').className=main.passed?'ok':'bad';
 $('message').textContent=name(arm)+'与扩幅基线比较，'+verdict(main)+'验收。与上轮特征保留比较，'+verdict(other)+'验收。curve-01 末帧右侧车 IoU 为 '+n(d.cases['curve-01'].frames[7].views[arm].iou,3)+'，门槛为 0.50。';
 table('checks',['版本 / 对照','共同弯道','跟随误差（对照 → 该版）','未通过或缺测','结论'],
  Object.values(d.verdict).map(g=>[g.trial,name(g.trial)+' / '+name(g.ref),g.count+' 窗',g.angles.map(x=>value(x,'°',5)).join(' → '),
   Object.keys(labels).filter(k=>!g.checks[k]).map(k=>labels[k]).join('、')||'无',
   '<b class="'+(g.passed?'ok':'bad')+'">'+verdict(g)+'</b>']));
 table('timing',['版本','中位数','P95','0.8 秒内完成'],
  Object.entries(d.times).map(([a,m])=>[a,name(a),value(m.median,' 秒',3),value(m.p95,' 秒',3),m.within_horizon+' / 47']));
 for(const a of models){
  d.links[a].forEach((href,i)=>{const link=document.createElement('a');link.href=href;link.textContent=name(a)+(i?'车辆':'画面')+'评分 ↗';$('links').append(link)})
 }
}
const ranges=Object.entries(d.groups).map(([k,g])=>[k,g.label+' · '+g.keys.length+' 窗']);
menu('group',ranges);menu('scope',ranges);$('scope').value='curves';$('scope').onchange=stats;
$('group').onchange=()=>select(key);$('case').onchange=e=>select(e.target.value);
$('prev').onclick=()=>move(-1);$('next').onclick=()=>move(1);
$('slider').oninput=e=>seek(+e.target.value);$('back').onclick=()=>seek(t-1);$('forward').onclick=()=>seek(t+1);
$('play').onclick=()=>{if(playing)pause();else{playing=true;$('play').textContent='Ⅱ 暂停';step()}};
$('boxes').onchange=draw;$('reset').onclick=()=>{pin=null;draw()};
$('tiles').onclick=e=>{
 if(!e.target.classList.contains('full')||!current)return;
 const rect=e.target.getBoundingClientRect();
 pin=[Math.max(0,Math.min(336,Math.round(448*(e.clientX-rect.left)/rect.width)-56)),
      Math.max(0,Math.min(192,Math.round(256*(e.clientY-rect.top)/rect.height)-32))];draw()
};
document.addEventListener('keydown',e=>{
 if(e.altKey||e.metaKey||e.ctrlKey||['SELECT','INPUT','SUMMARY','A'].includes(e.target.tagName))return;
 if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();seek(t+(e.key==='ArrowRight'?1:-1))}
 if(e.code==='Space'&&e.target.tagName!=='BUTTON'){e.preventDefault();$('play').click()}
});
document.addEventListener('visibilitychange',()=>{if(document.hidden)pause()});
examples();stats();results();select(key);
</script></body></html>'''


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm")
    parser.add_argument("--check", action="store_true", help="verify the exported evidence without writing")
    args = parser.parse_args()
    build(args.arm, args.check)
