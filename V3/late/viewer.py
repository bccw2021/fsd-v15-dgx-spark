"""Portable, score-checked late-frame replay. python3 -B -m V3.late.viewer ARM [--check]."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
from statistics import mean

import numpy as np

from V3.evaluate import JOINT, ROOT, pixels, read, require, sha
from V3.viewer import digest, png
from V3.visibility.viewer import ARCHIVE, index
from V3.continuity.identity_eval import window as continuity
from .visual import SIDES, mask_png, media

RUN = ROOT/"runs/v3-late-20261214"
REFERENCE = ROOT/"runs/v3-continuity-20261214"
TRUTH = ROOT/"runs/v3-memory-20261213/vehicles/truth-boxes.json"
SCOPE = {"large_right": ("大右转", 5), "curves": ("弯道", 24), "original": ("常规", 23),
         "right": ("右弯", 12), "all": ("全部", 47)}
GENERATED = SIDES[1:]


def evidence(root, arm, truth):
    folder = root/arm
    vp, bp = (root/"vehicles"/f"{arm}-{suffix}.json" for suffix in ("scores", "boxes"))
    report, scores, boxes = read(folder/"metrics.json"), read(vp), read(bp)
    rows, videos = index(report), index(scores)
    require(report["arm"] == scores["arm"] == boxes["side"] == arm
            and report["eligible"] and not report["partial"] and not scores["partial"]
            and report["driver_matches_V3"] == 47 and report["n_routes"] == 24
            and rows.keys() == videos.keys() == boxes["windows"].keys() == truth["windows"].keys()
            and scores["model"] == boxes["model"] == dict(truth["model"], threads=boxes["model"]["threads"])
            and scores["pred_boxes_sha"] == sha(bp) and scores["reference_boxes_sha"] == sha(TRUTH)
            and all(sha(p) == report["source_sha256"][str(p.relative_to(ROOT))] for p in (vp, bp)),
            f"unpaired or incomplete {arm}")
    return dict(folder=folder, arm=arm, windows=rows, videos=videos, boxes=boxes["windows"],
                files=report["files_sha256"], groups=scores["groups"], time=report["latency_s"][arm],
                links=[folder/"metrics.json", vp])


def load_arm(bundle, key, original, truth, record):
    arm = bundle["arm"]
    row = bundle["windows"][key]
    path = bundle["folder"]/key
    boxes = bundle["boxes"][key]
    video = bundle["videos"][key]
    require(all(row[k] == original[k] for k in ("route", "cutoff", "input_sha256", "source", "truth_sha256"))
            and row["request_deg"] == original["driving"]["V3"]["request_deg"]
            and row["route"] == boxes["route"] == video["route"]
            and all(sha(path/n) == bundle["files"][key][n] for n in ("rgb.npy", "masks.npz")),
            f"{arm}/{key} incompatible replay")
    rgb = pixels(path/"rgb.npy")
    require(digest(rgb) == row["rgb_sha256"] == boxes["digest"], f"{key} modified generated frames")
    with np.load(path/"masks.npz", allow_pickle=False) as arrays:
        outside, void = arrays["outside"], arrays["void"]
    require(outside.shape == void.shape == (8, 256, 448)
            and outside.dtype == void.dtype == np.bool_ and not (void & ~outside).any(),
            f"{key} invalid masks")
    items = []
    for i, (frame, det, region) in enumerate(zip(video["frames"], boxes["frames"],
                                                    row["outside"]["frames"], strict=True)):
        error = np.abs(truth[i+1].astype(np.int16)-rgb[i+1])
        image = row["images"][arm]["frames"][i]
        require(frame["t"] == i+1 and frame["real"] == len(record[i]) and frame["predicted"] == len(det)
                and abs(image["mae"]-error.mean()) < 1e-6 and frame["matched"] == len(frame["pairs"]),
                f"{key} unpaired measurement")
        entry = dict(boxes=[b["xyxy"] for b in det], lpips=image["lpips"],
                     pairs=[[p["real_index"], p["pred_index"], p["overlap"]] for p in frame["pairs"]])
        for field, mask, region_key in (("mae", outside[i], ""), ("voidMae", void[i], "void_")):
            count = int(mask.sum())
            metric = region[region_key+"metrics"]
            require(count == region[region_key+"pixels"] and (metric is None) == (count == 0),
                    f"{key} inconsistent mask support")
            entry[field] = None if not count else metric[arm]["mae"]
            if count:
                require(abs(float(error[mask].mean())-entry[field]) < 1e-6, f"{key} wrong masked error")
        if frame.get("right_vehicle"):
            right = frame["right_vehicle"]
            entry.update(manual=right["xyxy"], iou=right["generated_best_iou"])
        items.append(entry)
    identity = continuity(key, row["route"], record, [f["boxes"] for f in items], row["request_deg"])
    for tr in identity["tracks"]:
        for j, index_real in enumerate(tr["real"]):
            current = items[tr["start"]-1+j]
            require(tr["pred"][j] == next((b for a, b, _ in current["pairs"] if a == index_real), None),
                    f"{key} changed matches")
    return rgb, outside, void, items, identity["tracks"]


def export(folder, key, original, ref, models, check):
    out = folder/"frames"/key
    require(not out.is_symlink(), "linked output")
    if not check:
        out.mkdir(exist_ok=True)
    truth = pixels(JOINT/"truth"/(key+".npy"))
    frame_ids = original["raw_frame_indices"]
    offsets = np.asarray(original["timestamps_s"])
    require(digest(truth) == original["truth_sha256"] == ref["digest"]
            and digest(truth[0]) == original["input_sha256"] and ref["route"] == original["route"]
            and frame_ids == list(range(original["cutoff"], original["cutoff"]+17, 2))
            and np.all(abs(offsets-offsets[0]-np.arange(9)/10) < .025), f"{key} changed real frames")
    boxes = [[b["xyxy"] for b in group] for group in ref["frames"]]
    frames = [dict(truth=boxes[i], target=frame_ids[i+1], request=original["driving"]["V3"]["request_deg"][i],
                   recorded=original["recorded"]["yaw_right_deg"][i]) for i in range(8)]
    common, tracks = None, {}
    for side in GENERATED:
        rgb, outside, void, items, tracks[side] = load_arm(models[side], key, original, truth, boxes)
        if common is None:
            common = outside, void
        else:
            require(np.array_equal(common[0], outside) and np.array_equal(common[1], void), f"{key} changed mask")
        for i, item in enumerate(items):
            png(out/f"{side}-{i+1}.png", rgb[i+1], check)
            frames[i][side] = item
    for i, frame in enumerate(frames):
        png(out/f"truth-{i+1}.png", truth[i+1], check)
        for field, stack, color in (("outside", common[0], (63, 214, 255)), ("void", common[1], (255, 153, 55))):
            frame[field] = int(stack[i].sum())
            mask_png(out/f"{field}-{i+1}.png", stack[i], color, check)
    segments = []
    for a, b in zip(tracks["baseline"], tracks["trial"], strict=True):
        require((a["start"], a["real"]) == (b["start"], b["real"]), "different reference associations")
        if len(a["real"]) >= 3:
            segments.append(dict(start=a["start"], real=a["real"], baseline=a["pred"], trial=b["pred"],
                                 edges=[a["edges"], b["edges"]]))
    segments.sort(key=lambda s: -(s["start"]+len(s["real"])))
    return dict(route=ref["route"], cutoff=frame_ids[0], frames=frames, segments=segments)


def summary(cases, keys, side, indices):
    per_trip = defaultdict(lambda: defaultdict(list))
    hits = total = proposed = 0
    for key in keys:
        case = cases[key]
        values = defaultdict(list)
        for i in indices:
            frame = case["frames"][i]
            item = frame[side]
            real, matched = len(frame["truth"]), len(item["pairs"])
            total += real
            hits += matched
            proposed += len(item["boxes"])
            if real:
                values["recall"].append(matched / real)
            for k in ("mae", "voidMae", "lpips"):
                if item[k] is not None:
                    values[k].append(item[k])
        for k, vals in values.items():
            per_trip[k][case["route"]].append(mean(vals))
    result = dict(hits=hits, total=total, extra=proposed-hits, precision=hits/proposed if proposed else None)
    for name in ("mae", "voidMae", "lpips", "recall"):
        grouped = per_trip[name]
        result[name] = mean(map(mean, grouped.values())) if grouped else None
        result[name+"Trips"] = len(grouped)
    return result


def build(arm, check=False, *, folder=None, trial_root=RUN):
    require(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", arm) and
            (arm != "stable" or (trial_root == REFERENCE and folder is not None)), "invalid arm")
    folder = folder or RUN/arm/"viewer"
    require(not any(p.is_symlink() for p in (RUN, RUN/arm, folder, folder/"frames", folder/"index.html")),
            "linked output folder")
    real = read(TRUTH)
    models = dict(baseline=evidence(REFERENCE, "stable", real), trial=evidence(trial_root, arm, real))
    archive = index(read(ARCHIVE))
    require(archive.keys() == real["windows"].keys(), "different real window set")
    if not check:
        (folder/"frames").mkdir(parents=True, exist_ok=True)

    def job(k):
        return k, export(folder, k, archive[k], real["windows"][k], models, check)

    with ThreadPoolExecutor(max_workers=2) as pool:
        cases = dict(pool.map(job, sorted(archive)))
    groups = {}
    for g, (label, count) in SCOPE.items():
        keys = models["baseline"]["groups"][g]["keys"]
        require(len(keys) == len(set(keys)) == count and set(keys) == set(models["trial"]["groups"][g]["keys"]),
                f"wrong cohort {g}")
        groups[g] = dict(keys=keys, label=label, routes=len({cases[k]["route"] for k in keys}))
        for side in GENERATED:
            group = models[side]["groups"][g]
            full = summary(cases, keys, side, range(8))
            require(full["hits"] == group["pooled"]["matched"] and full["extra"] == group["pooled"]["extra"]
                    and full["recall"] == group["route_mean"]["recall"]["mean"], "changed cohort weighting")
            groups[g][side] = dict(all=full, late=summary(cases, keys, side, range(4, 8)),
                                   time=[summary(cases, keys, side, [i]) for i in range(8)])
    data = dict(cases=cases, groups=groups, arm=arm, times={s:b["time"] for s, b in models.items()},
                links={s:[os.path.relpath(p, folder) for p in b["links"]] for s, b in models.items()})
    data["video_sha256"] = media(folder, data, check)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    html = HTML.replace("@@DATA@@", payload)
    dest = folder/"index.html"
    if check:
        require(dest.read_text(encoding="utf-8") == html, "viewer or media changed")
    else:
        temp = dest.with_suffix(".tmp")
        with temp.open("x", encoding="utf-8") as f:
            f.write(html)
        temp.replace(dest)
    print(dest, "47 paired windows, 376 frames, RGB and two registered masks", sha(dest))


HTML = r"""<!doctype html><html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>转弯后的最后四帧 · V3 开发回放</title>
<style>
:root{--navy:#10283c;--ink:#142f42;--dim:#526a7b;--line:#d6e2e8;--teal:#006d61;--blue:#405d9e;--rust:#a54715;--mint:#e0f4ed}
*{box-sizing:border-box}
body{margin:0;background:#f0f4f6;color:var(--ink);font:14px/1.55 system-ui,"Noto Sans CJK SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main,.wrap{width:min(96%,1520px);margin:auto}
header{background:var(--navy);color:#fff;padding:17px 0}
header p{font-size:13px;color:#bfcedc;margin:3px 0 0}
h1,h2,p,figure{margin:0}h1{font-size:23px;letter-spacing:.03em}h2{font-size:17px}
a{color:var(--teal);text-underline-offset:4px}header a{color:#afeada}
.row,.bar,nav,label{display:flex;align-items:center;flex-wrap:wrap;gap:9px}.bar{justify-content:space-between}
nav{gap:18px}b,strong{font-weight:650}
button,select{min-height:35px;cursor:pointer;padding:4px 11px;border:1px solid #b6cad4;border-radius:6px;background:white;color:var(--ink);font:inherit}
button:hover,select:hover{border-color:var(--teal)}button:disabled{cursor:default;opacity:.44}
select{max-width:100%;min-width:0}input{accent-color:var(--teal)}label,input{cursor:pointer}
:focus-visible{outline:3px solid #46bfa9;outline-offset:2px}
#case{max-width:min(265px,100%)}#play{min-width:80px;background:var(--teal);color:white}
#status{color:var(--dim)}#status[data-state=error]{color:var(--rust)}
.note,small{font-weight:400;color:var(--dim);font-size:13px;overflow-wrap:anywhere}
.note{margin:6px 0}article,#stage,section{background:white;border:1px solid var(--line);border-radius:10px}
#stage,section{padding:15px 18px;margin:14px 0}
#kpi,#tiles,#plots,#events{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-top:14px}
#kpi>div{padding:11px 16px;background:#fff;border-radius:8px;border:1px solid var(--line)}
#kpi b{font-size:20px;margin-right:10px}#kpi .metric{color:var(--teal)}
#kpi small{display:block;margin-bottom:3px}
#transport{padding:11px 0 10px;gap:9px}
#timeline{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:6px;flex:1}
#timeline button{font-weight:600;padding:2px 1px;min-height:38px;border:none;background:#edf3f6;color:#425d70}
#timeline button.late{background:#d9f1eb;color:var(--teal)}
#timeline button.active{background:var(--navy);color:white}
#clock{color:var(--teal);font-size:18px;min-width:65px}
#place,#status,#summary{overflow-wrap:anywhere}
#tiles{margin-top:10px}
article{overflow:hidden;min-width:0}article>.bar{padding:7px 11px;background:#f5f8fa}
article:last-child>.bar{color:var(--teal);background:#e4f6f0}
article:last-child{border-color:#70bfae}
canvas{display:block;width:100%;height:auto;background:var(--navy)}
.full{cursor:crosshair}.detail{border-top:3px solid #fff;image-rendering:pixelated}
.detail[hidden]{display:none}.stats{padding:8px 11px;font-size:13px;overflow-wrap:anywhere}
.stats b{font-size:14px}.stats small{display:block;margin-top:2px}
.ok{color:var(--teal)}.bad{color:var(--rust)}
#events button{padding:10px;text-align:left}#events small{display:block}
.scroll{overflow:auto;margin:10px 0}
table{border-collapse:collapse;min-width:100%;white-space:nowrap}
td,th{text-align:right;border-bottom:1px solid var(--line);padding:9px 11px;font-size:13px}
th:first-child,td:first-child{text-align:left;font-weight:600}
th{background:#eef4f7;color:#455d71}
td.late,th.late{background:#ebf8f4}tr.trial td{background:#edf8f6}
td.selected,th.selected{box-shadow:inset 0 -3px #008978}
td button{border:none;background:transparent;min-height:28px;padding:0 2px;font-size:13px}
#trackGrid td:not(:first-child),#trackGrid th:not(:first-child){text-align:center}
#trackGrid td{padding:5px 9px}
#trackGrid td a{color:inherit}
#plots{grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}
#plots svg{display:block;width:100%;height:auto}
figcaption{font-size:15px;font-weight:650}.legend{gap:18px;font-size:13px}
.legend span:first-child{color:var(--blue)}.legend span:last-child{color:var(--teal)}
footer{margin:16px 0 24px}.swatch{display:inline-block;width:10px;height:10px;border-radius:3px;margin:0 4px 0 8px}
@media(max-width:1000px){#kpi b{display:block}#plots{grid-template-columns:1fr}#events{grid-template-columns:1fr}#timeline{order:5;flex-basis:100%}#tiles{gap:6px}#kpi{gap:6px}}
@media(max-width:750px){#tiles{grid-template-columns:1fr}#kpi{grid-template-columns:1fr}#kpi>div{padding:7px 11px}#kpi b{display:inline;font-size:17px}
#stage,section{padding:11px}#timeline{gap:3px}#timeline button{font-size:12px}#case{max-width:200px}
button,select{padding:4px 8px}.row,.bar{gap:7px}header{padding:13px 0}h1{font-size:19px}nav{font-size:13px;gap:12px}
#tiles article{display:grid;grid-template-columns:1fr 1fr}#tiles article>.bar,#tiles article>.stats{grid-column:1/-1}
#tiles article:has(.detail[hidden]) .full{grid-column:1/-1}
.detail{height:100%;object-fit:contain;border:none;border-left:2px solid #fff}}
</style></head><body>
<header><div class="wrap bar"><div><h1>V3　转弯后的最后四帧</h1>
<p>同一批开发回放　·　comma2k19 单前视　·　47 窗，24 个行程　·　未来 0.8 秒</p></div>
<nav><a href="curve-07.png">末帧对照图</a><a href="comparison.mp4">五倍慢放</a><a href="#tracks">车辆片段</a><a href="#scores">曲线与统计</a></nav>
</div></header>
<main>
<div id="kpi"></div>
<div id="stage">
<div class="bar">
<div class="row"><select id="group" aria-label="回放分组"></select>
<button id="prev" aria-label="上一窗口">‹</button><select id="case" aria-label="回放窗口"></select><button id="next" aria-label="下一窗口">›</button></div>
<div class="row"><label><input type="checkbox" id="boxes" checked>车框</label><label><input type="checkbox" id="zoom">局部放大</label>
<select id="layer" aria-label="区域叠加"><option value="none">原图区域</option><option value="outside">新露出区域</option>
<option value="void">无来源区域</option><option value="both">区分两类区域</option></select></div>
</div>
<div class="row" id="transport"><button id="play">▶ 慢放</button>
<select id="speed" aria-label="回放速度"><option value="2">每秒 2 帧</option><option value="5">每秒 5 帧</option><option value="10">每秒 10 帧</option></select>
<div id="timeline"></div><strong id="clock"></strong></div>
<div class="bar"><b id="place"></b><span id="status" role="status"></span></div>
<div id="tiles"></div>
<p class="note" id="summary"></p>
<p class="note">点击整图可同步放大同一位置。青框为实拍检测，绿框为匹配预测，橙框为未配对预测。浅紫虚线为选中片段的实拍位置。方向键逐帧查看，空格播放或暂停。</p>
<p class="note"><span class="swatch" style="background:#38bfe5"></span>新露出区 outside 的投影越过截止宽图（832 × 256）。
<span class="swatch" style="background:#ff992e"></span>无来源区 void 是其中原检索未找到可用观测的部分。两组沿用同一掩码。叠加颜色只供查看。</p>
</div>
<section id="tracks">
<div class="bar"><h2>同一窗口，车辆在哪一帧失配？</h2><select id="segment" aria-label="实拍车辆片段"></select></div>
<p class="note" id="trackNote"></p><div class="scroll"><table id="trackGrid"></table></div>
<p class="note">点击列内数据跳至对应画面。整帧行显示匹配数和实拍框数。片段仅取实拍端至少连续关联三帧的车辆。若两帧都匹配，生成端未能独立关联则标为断链。疑似换车表示两帧连到了不同的已匹配实拍车。检测框漂移也可能引起断链。</p>
<div id="events"></div>
</section>
<section id="scores">
<div class="bar"><h2>分组对照　·　末帧与后四帧</h2>
<div class="row"><div class="row legend"><span>■ 上轮 stable</span><span id="trialName"></span></div><select id="scope" aria-label="统计范围"></select></div></div>
<div id="plots"></div><p id="denom" class="note"></p>
<div class="scroll"><table id="metrics"></table></div>
<p class="note">淡绿色区域为 +0.5 至 +0.8 秒。逐帧先按窗计算，再按行程等权。多帧统计在各窗内先平均有效帧。没有实拍框或有效区域时不计对应指标。色差为 RGB 通道平均绝对误差，范围 0 至 255。框数直接累加，查准率为合并匹配框数除以生成框数。</p>
<p class="note">小汽车、公交车和卡车合并。冻结 YOLOv5s 检测分数至少 0.35，交并比至少 0.50，逐帧一对一匹配。漏检、模糊或位置偏差都会造成失配。连续片段是弱标签，没有车辆身份真值。</p>
</section>
<section><h2>回放与耗时</h2><p class="note" id="timing"></p>
<p class="note">同一批开发回放已反复用于排错，不能据此判断新行程表现。预测只用截止时已知数据，未来实拍仅供评分和展示。两组共用驾驶请求、种子 17 及相同采样步数。视频经过压缩，评分使用无损原始帧。</p>
<nav id="links"></nav></section>
<footer class="note">V3　/　离线研究回放　·　图像为 448 × 256 像素，原片每隔两帧取样。</footer>
</main>
<script id="payload" type="application/json">@@DATA@@</script>
<script>
'use strict';
const $=id=>document.getElementById(id), d=JSON.parse($('payload').textContent);
const sides=['truth','baseline','trial'], arms=sides.slice(1), names={truth:'未来实拍',baseline:'上轮 stable',trial:'本轮 '+d.arm};
const n=(x,k=2)=>x==null?'—':Number(x).toFixed(k), pct=x=>x==null?'—':n(x*100)+'%';
const deg=v=>v==null?'缺测':(v<0?'左 ':'右 ')+n(Math.abs(v))+'°', sec=i=>'+0.'+(i+1);
const menu=(id,entries)=>$(id).replaceChildren(...entries.map(([k,s])=>new Option(s,k)));
const ranges=Object.entries(d.groups).map(([id,g])=>[id,g.label+' · '+g.keys.length+' 窗']);
let key='curve-07', t=7, pin=null, seq=0, current=null, timer=null, playing=false;
const active=()=>d.cases[key], segment=()=>active().segments[+$('segment').value];
function pause(){clearTimeout(timer);playing=false;$('play').textContent='▶ 慢放'}
function box(ctx,rect,color,dashed=false){
 const [x,y,r,b]=rect;ctx.setLineDash(dashed?[5,3]:[]);ctx.strokeStyle='#0f2237bc';ctx.lineWidth=3;ctx.strokeRect(x,y,r-x,b-y);
 ctx.strokeStyle=color;ctx.lineWidth=1.7;ctx.strokeRect(x,y,r-x,b-y)
}
function card(side,f){
 const real=f.truth.length,row=f[side];
 let stat='检测到 '+real+' 个实拍车框',detail='仅供评分与查看，不输入生成模型';
 if(side!=='truth'){
  stat='匹配 '+row.pairs.length+' / '+real+'　未匹配实拍 '+(real-row.pairs.length)+'　额外预测 '+(row.boxes.length-row.pairs.length);
  detail='新露出色差 '+n(row.mae)+'　无来源色差 '+n(row.voidMae)+(row.iou!=null?'　银车目视框 IoU '+n(row.iou,3):'')
 }
 return '<article><div class="bar"><b>'+names[side]+'</b><small>'+(side==='truth'?'原帧 '+f.target:'LPIPS '+n(row.lpips,4))+'</small></div>'+
  '<canvas width="448" height="256" id="full-'+side+'" class="full" aria-label="'+names[side]+'整图"></canvas>'+
  '<canvas width="448" height="144" id="zoom-'+side+'" class="detail" aria-label="'+names[side]+'放大图"></canvas>'+
  '<div class="stats"><b>'+stat+'</b><small>'+detail+'</small></div></article>'
}
function draw(){
 if(!current)return;
 const f=active().frames[t],s=segment(),idx=s?.real[t-s.start+1],ref=f.truth[idx];
 const focus=pin||(ref?[(ref[0]+ref[2])/2,(ref[1]+ref[3])/2]:[f.request>0?336:112,128]);
 const x=Math.round(Math.max(0,Math.min(224,focus[0]-112))),y=Math.round(Math.max(0,Math.min(184,focus[1]-36)));
 for(const a of sides){
  const full=$('full-'+a).getContext('2d'),detail=$('zoom-'+a),layer=$('layer').value;
  full.drawImage(current[a],0,0);
  for(const l of ['outside','void'])if(layer===l||layer==='both')full.drawImage(current[l],0,0);
  if($('boxes').checked){
   if(a==='truth')f.truth.forEach(rect=>box(full,rect,'#65e8ff'));
   else f[a].boxes.forEach((rect,i)=>box(full,rect,f[a].pairs.some(p=>p[1]===i)?'#63ffac':'#ffa956'));
   if(ref)box(full,ref,'#f0adff',true)
  }
  detail.hidden=!$('zoom').checked;
  if(!detail.hidden){
   const ctx=detail.getContext('2d');ctx.imageSmoothingEnabled=false;
   ctx.drawImage(current[a],x,y,224,72,0,0,448,144);box(full,[x+1,y+1,x+223,y+71],'#ffffff',true)
  }
 }
 const change=i=>f[i].pairs.map(p=>p[0]),a=change('baseline'),b=change('trial');
 $('summary').textContent='本帧相对上轮新增匹配 '+b.filter(j=>!a.includes(j)).length+' 框，失去匹配 '+a.filter(j=>!b.includes(j)).length+
  ' 框。新露出 '+f.outside.toLocaleString('zh-CN')+' 像素，其中无来源 '+f.void.toLocaleString('zh-CN')+' 像素。'+
  (f.trial.iou!=null?'右侧银车单独按既有实拍目视框核对。':'')+($('zoom').checked?'白虚线内为放大区域，下方始终显示原图。':'')
}
function tracks(){
 const s=segment(),frames=active().frames;
 $('trackNote').textContent=s?'片段持续 '+s.real.length+' 帧。上轮匹配 '+s.baseline.filter(x=>x!=null).length+' 帧，本轮匹配 '+s.trial.filter(x=>x!=null).length+' 帧。':'本窗没有持续至少三帧的实拍关联片段。';
 const cell=(i,label,c='')=>'<td class="'+(i>=4?'late ':'')+(i===t?'selected':'')+'"><button data-t="'+i+'" class="'+c+'">'+label+'</button></td>';
 let table='<thead><tr><th>预测时长</th>'+frames.map((_,i)=>'<th class="'+(i>=4?'late ':'')+(i===t?'selected':'')+'">'+sec(i)+' 秒</th>').join('')+'</tr></thead><tbody>';
 for(const a of arms)table+='<tr><td>'+names[a]+' · 整帧</td>'+frames.map((f,i)=>cell(i,f[a].pairs.length+' / '+f.truth.length)).join('')+'</tr>';
 if(s)for(const [j,a] of arms.entries())table+='<tr><td>'+names[a]+' · 片段</td>'+frames.map((f,i)=>{
  const k=i-s.start+1,e=s.edges[j][k-1];
  if(k<0||k>=s.real.length)return cell(i,'段外');
  if(s[a][k]==null)return cell(i,'未匹配','bad');
  if(e==='switch_risk'||e==='unlinked')return cell(i,e==='unlinked'?'断链':'疑似换车','bad');
  return cell(i,e==='continuous'?'连续':'匹配','ok')
 }).join('')+'</tr>';
 $('trackGrid').innerHTML=table+'</tbody>'
}
async function show(){
 const token=++seq,start=performance.now(),w=active(),f=w.frames[t];
 clearTimeout(timer);current=null;$('status').dataset.state='busy';$('status').textContent='正在同步';
 try{
  const images=await Promise.all([...sides,'outside','void'].map(async a=>{
   const im=new Image();im.src='frames/'+key+'/'+a+'-'+(t+1)+'.png';await im.decode();return [a,im]
  }));
  if(token!==seq)return;
  current=Object.fromEntries(images);
  $('tiles').innerHTML=sides.map(a=>card(a,f)).join('');
  $('clock').textContent=sec(t)+' 秒';
  $('place').textContent=key+'　·　截止原帧 '+w.cutoff+' → '+f.target+'　·　请求 '+deg(f.request)+'　·　记录 '+deg(f.recorded);
  [...$('timeline').children].forEach((b,i)=>{b.classList.toggle('active',i===t);b.setAttribute('aria-current',String(i===t))});
  draw();tracks();
  $('status').textContent=(t>=4?'后四帧':'前四帧')+'　·　已同步 '+(t+1)+' / 8';$('status').dataset.state='ready';
  if(playing)timer=setTimeout(step,Math.max(0,1000/+$('speed').value-performance.now()+start));
 }catch(err){
  if(token!==seq)return;
  pause();$('tiles').replaceChildren();$('trackGrid').replaceChildren();$('place').textContent=$('clock').textContent=$('summary').textContent='';
  $('status').textContent='无法加载，请检查 frames/'+key+' 中第 '+(t+1)+' 帧。';$('status').dataset.state='error';console.error(err)
 }
}
function step(){t=(t+1)%8;show()}
function seek(i){pause();t=Math.max(0,Math.min(7,i));show()}
function select(k,focus=null){
 pause();pin=focus;
 const keys=d.groups[$('group').value].keys;
 key=keys.includes(k)?k:keys[0];
 menu('case',keys.map(k=>[k,k+' · '+deg(d.cases[k].frames[7].request)]));$('case').value=key;
 const seg=active().segments;
 menu('segment',seg.length?seg.map((s,i)=>[i,'实拍片段 '+(i+1)+'　'+sec(s.start-1)+' 至 '+sec(s.start+s.real.length-2)+' 秒']):[['','无连续片段']]);
 $('segment').disabled=!seg.length;show()
}
function move(q){
 const keys=d.groups[$('group').value].keys;select(keys[(keys.indexOf(key)+keys.length+q)%keys.length])
}
function highlights(){
 const late=[];
 for(const id of d.groups.large_right.keys)d.cases[id].frames.forEach((f,i)=>{
  if(i<4)return;
  const before=f.baseline.pairs.map(p=>p[0]),after=f.trial.pairs.map(p=>p[0]);
  late.push({id,i,f,extra:f.trial.boxes.length-after.length,miss:f.truth.length-after.length,
    gained:after.filter(v=>!before.includes(v)),lost:before.filter(v=>!after.includes(v))})
 });
 function add(title,r,which,sub){
  const b=document.createElement('button');
  b.innerHTML='<b>'+title+'</b><small>'+r.id+'　'+sec(r.i)+' 秒　·　'+sub+'</small>';
  b.onclick=()=>{
   $('group').value='large_right';$('boxes').checked=true;
   const box=r.f.truth[which],point=box?[(box[0]+box[2])/2,(box[1]+box[3])/2]:null;
   $('zoom').checked=!!point;t=r.i;select(r.id,point);
   const idx=active().segments.findIndex(s=>s.real[t-s.start+1]===which);
   if(idx>=0)$('segment').value=idx;
   $('stage').scrollIntoView()
  };
  $('events').append(b)
 }
 for(const [k,label] of [['gained','新找回的匹配'],['lost','相对上轮丢失的匹配']]){
  const r=late.filter(v=>v[k].length).sort((a,b)=>b.i-a.i||b[k].length-a[k].length)[0];
  if(r)add(label,r,r[k][0],r[k].length+' 框')
 }
 for(const [k,label] of [['miss','未匹配实拍框最多'],['extra','额外预测框最多']]){
  const r=late.slice().sort((a,b)=>b[k]-a[k]||b.i-a.i)[0];
  add('大右转后四帧 · '+label,r,null,r[k]+' 框')
 }
 const r=late.find(r=>r.id==='curve-01'&&r.i===7);add('银车末帧目视框',r,null,'IoU '+n(r.f.trial.iou,3))
}
function plot(g,field,label){
 const values=arms.map(a=>g[a].time.map(v=>v[field])), isRate=field==='recall';
 const max=isRate?1:Math.max(4,4*Math.ceil(Math.max(...values.flat())/4));
 const x=i=>74+i*78, y=v=>189-155*v/max, marks=v=>isRate?pct(v).replace('.00%','%'):n(v,0);
 let svg='<svg viewBox="0 0 660 255" role="img" aria-label="'+label+'"><rect x="347" y="25" width="308" height="205" fill="#e8f7f2"/>';
 for(let k=0;k<=4;k++){
  const v=k*max/4;
  svg+='<path d="M60 '+y(v)+'H645" stroke="#d6e2e8"/><text x="50" y="'+(y(v)+5)+'" fill="#536a7b" font-size="14" text-anchor="end">'+marks(v)+'</text>'
 }
 for(let i=0;i<8;i++){
  svg+='<text x="'+x(i)+'" y="216" text-anchor="middle" fill="#375467" font-size="14">'+sec(i)+'</text>';
  svg+='<text x="'+x(i)+'" y="243" text-anchor="middle" fill="#597182" font-size="13">'+g.trial.time[i][field+'Trips']+'</text>'
 }
 svg+='<text x="50" y="216" text-anchor="end" font-size="13">秒</text><text x="50" y="243" text-anchor="end" font-size="13">行程</text>';
 values.forEach((vals,j)=>{
  const color=j?'#007568':'#405d9e';
  vals.forEach((v,i)=>{
   if(v==null)return;
   if(i&&vals[i-1]!=null)svg+='<path d="M'+x(i-1)+' '+y(vals[i-1])+'L'+x(i)+' '+y(v)+'" stroke="'+color+'" stroke-width="3" stroke-dasharray="'+(j?'none':'6 4')+'"/>';
   const title=names[arms[j]]+' '+sec(i)+' 秒 '+(isRate?pct(v):n(v));
   svg+='<g fill="'+color+'"><title>'+title+'</title>'+(j?'<circle cx="'+x(i)+'" cy="'+y(v)+'" r="4.1"/>':'<rect x="'+(x(i)-5)+'" y="'+(y(v)-5)+'" width="10" height="10" fill="white" stroke="'+color+'" stroke-width="2"/>')+'</g>'
  })
 });
 return '<figure><figcaption>'+label+'</figcaption>'+svg+'</svg></figure>'
}
function stats(){
 const g=d.groups[$('scope').value];
 $('plots').innerHTML=plot(g,'recall','车辆召回率 ↑')+plot(g,'mae','新露出区域色差 ↓');
 $('denom').textContent=g.label+'，共 '+g.keys.length+' 窗、'+g.routes+' 个行程。横轴下方列出各时刻参与统计的行程数。';
 const cols=['版本','时段','召回 ↑','匹配 / 实拍框','额外预测','查准率 ↑','新露出色差 ↓','无来源色差 ↓','LPIPS ↓'];
 let out='<thead><tr>'+cols.map(c=>'<th>'+c+'</th>').join('')+'</tr></thead><tbody>';
 for(const [k,name] of [['last','末帧'],['late','后四帧'],['all','全八帧']])for(const a of arms){
  const r=k==='last'?g[a].time[7]:g[a][k];
  const cells=[names[a],name,pct(r.recall),r.hits+' / '+r.total,r.extra,pct(r.precision),n(r.mae),n(r.voidMae),n(r.lpips,5)];
  out+='<tr class="'+a+'">'+cells.map(x=>'<td>'+x+'</td>').join('')+'</tr>'
 }
 $('metrics').innerHTML=out+'</tbody>'
}
function setup(){
 const right=d.groups.large_right,c=d.groups.curves;
 function tile(label,format,extra){
  return '<div><small>'+label+'</small><b>'+format('baseline')+' → <span class="metric">'+format('trial')+'</span></b>'+extra+'</div>'
 }
 const hits=r=>'本轮 '+r.hits+' / '+r.total+' 框';
 $('kpi').innerHTML=tile('5 个大右转　·　末帧召回率 ↑',a=>pct(right[a].time[7].recall),hits(right.trial.time[7]))+
  tile('5 个大右转　·　后四帧召回率 ↑',a=>pct(right[a].late.recall),hits(right.trial.late))+
  tile('24 个弯道窗　·　后四帧新露出色差 ↓',a=>n(c[a].late.mae),c.trial.late.maeTrips+' 个有效行程');
 $('trialName').textContent='● 本轮 '+d.arm;
 $('timing').textContent='GB10 单窗全流程耗时含实际调用的主机预处理。'+arms.map(a=>{
  const v=d.times[a];return names[a]+' 中位 '+n(v.median,3)+' 秒，P95 '+n(v.p95,3)+' 秒，0.8 秒内完成 '+v.within_horizon+' / 47 窗。'
 }).join(' ');
 for(const a of arms)d.links[a].forEach((path,i)=>{
  const link=document.createElement('a');link.href=path;link.textContent=names[a]+(i?' 车辆评分':' 画面评分');$('links').append(link)
 });
 for(let i=0;i<8;i++){
  const b=document.createElement('button');b.className=i>=4?'late':'';b.textContent=sec(i);b.onclick=()=>seek(i);$('timeline').append(b)
 }
 menu('group',ranges);$('group').value='all';menu('scope',ranges);$('scope').onchange=stats;
 $('group').onchange=()=>select(key);$('case').onchange=e=>select(e.target.value);
 $('prev').onclick=()=>move(-1);$('next').onclick=()=>move(1);
 $('play').onclick=()=>{if(playing)pause();else{playing=true;$('play').textContent='Ⅱ 暂停';step()}};
 $('boxes').onchange=draw;$('layer').onchange=draw;$('zoom').onchange=()=>{pin=null;draw()};
 $('segment').onchange=()=>{if(current){pin=null;$('boxes').checked=true;tracks();draw()}};
 $('trackGrid').onclick=e=>{if(e.target.dataset.t!=null){$('boxes').checked=true;pin=null;seek(+e.target.dataset.t);$('stage').scrollIntoView()}};
 $('tiles').onclick=e=>{
  if(!current||!e.target.classList.contains('full'))return;
  const r=e.target.getBoundingClientRect();
  pin=[448*(e.clientX-r.left)/r.width,256*(e.clientY-r.top)/r.height];$('zoom').checked=true;draw()
 };
 document.addEventListener('keydown',e=>{
  if(e.ctrlKey||e.altKey||e.metaKey||['INPUT','SELECT','A'].includes(e.target.tagName))return;
  if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();seek(t+(e.key==='ArrowRight'?1:-1))}
  if(e.code==='Space'&&e.target.tagName!=='BUTTON'){e.preventDefault();$('play').click()}
 });
 document.addEventListener('visibilitychange',()=>{if(document.hidden)pause()});
 highlights();stats();select(key)
}
setup();
</script></body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    build(args.arm, args.check)
