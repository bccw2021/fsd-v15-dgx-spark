"""Export a synchronized four-way replay and its observed history, local files only.

python3 -B -m V3.continuity.viewer ARM [--check]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os

import numpy as np

from V3.evaluate import ROOT, read, require, sha
from V3.viewer import digest, png
from V3.visibility.viewer import ARCHIVE, OLD, SENSOR, export, index, summaries
from . import associate, identity_eval
from .visual import media

RUN = ROOT / "runs/v3-continuity-20261214"
PREV = ROOT / "runs/v3-visibility-20261214"
LABEL = {"rotate": "加速对照", "exact": "四步跟踪", "sprint": "两步跟踪", "balance": "分档跟踪", "blend": "四步混合", "drift": "受限视差", "stable": "可见性约束"}


def history(folder, check, key, row, manifest):
    path = associate.path_for(key)
    source = associate.WIDE / (key + ".npz")
    record = read(path)
    track = row["tracking_input"]
    identity = track.get("identity")
    require(manifest["sha256"][key] == sha(path) and sha(source) == record["packet_sha256"]
            and record["key"] == key and row["route"] == record["route"]
            and row["cutoff"] == record["frame_ids"][-1], f"{key} unpaired history")
    if identity:
        require(identity["sha256"] == manifest["sha256"][key] and track["seconds"] == record["seconds"],
                f"{key} changed prediction history")
    with np.load(source, allow_pickle=False) as packet:
        wide = packet["rgb"]
        require(np.array_equal(packet["ids"], record["frame_ids"])
                and np.array_equal(packet["times"], record["times"])
                and digest(wide[-1, :, 192:-192]) == row["input_sha256"]
                and [digest(x) for x in wide] == record["images_sha256"], f"{key} history drift")
        for i, image in enumerate(wide):
            png(folder / "frames" / key / f"past-{i}.png", image, check)
    proposals = {p["id"]: p for p in track["proposals"]} if identity else {}
    require(proposals.keys() <= {t["id"] for t in record["tracks"] if t["trusted"]},
            f"{key} unexpected identity")
    tracks = []
    for tr in record["tracks"]:
        used = proposals.get(tr["id"])
        obs = {h["lag"]: h for h in tr["history"]}
        obs[0] = dict(box=tr["box"], source="cutoff")
        entries = [dict(box=obs[i]["box"][:4], source=obs[i]["source"]) if i in obs else None
                   for i in (3, 2, 1, 0)]
        tracks.append(dict(id=tr["id"], trusted=tr["trusted"], confidence=tr["confidence"], entries=entries,
                           angular=used["deg_s"] if used else None, support=used["memory"]["supported"] if used else 0,
                           pixels=used["pixels"] if used else [], centre=used["centre_x"] if used else []))
    return dict(frames=record["frame_ids"], tracks=tracks, active=bool(identity), seconds=track["seconds"],
                steps=row["method"]["steps"])


def continuity(key, item, side):
    frames = item["frames"]
    boxes = lambda a: [f["views"][a]["boxes"] for f in frames]
    return identity_eval.window(key, item["route"], boxes("truth"), boxes(side), [f["request"] for f in frames])


def build(arm, check=False, folder=None):
    require(arm.isidentifier() and arm not in ("sensor", "guard", "object", "truth", "past"), "invalid arm")
    paths = {"sensor": SENSOR, "guard": OLD/"guard", "object": PREV/"object", arm: RUN/arm}
    folder = folder or RUN / arm / "viewer"
    require(not any(p.is_symlink() for p in (RUN, RUN/arm, folder, folder/"frames", folder/"index.html")),
            "linked viewer folder")
    archive = index(read(ARCHIVE))
    reference = OLD / "vehicles/truth-boxes.json"
    boxes = {"truth": read(reference)}
    metrics, cases, cars, vehicles, links = {}, {}, {}, {}, {}
    for a, path in paths.items():
        dest = (OLD if a in ("sensor", "guard") else path.parent) / "vehicles"
        bp, vp = dest/f"{a}-boxes.json", dest/f"{a}-scores.json"
        s = metrics[a] = read(path/"metrics.json")
        c = cars[a] = read(vp)
        b = read(bp)
        cases[a], vehicles[a] = index(s), index(c)
        require(s["arm"] == b["side"] == c["arm"] == a and s["driver_matches_V3"] == 47 and
                cases[a].keys() == vehicles[a].keys() == archive.keys() == b["windows"].keys() and
                b["model"] == c["model"] == dict(boxes["truth"]["model"], threads=b["model"]["threads"])
                and not c.get("partial") and not s.get("partial") and c["pred_boxes_sha"] == sha(bp)
                and c["reference_boxes_sha"] == sha(reference), f"{a} mismatched evidence")
        if a != "sensor":
            boxes[a] = b
        links[a] = [os.path.relpath(p, folder) for p in (path/"metrics.json", vp)]
    master = metrics[arm]
    groups = summaries(master, cars, paths)
    verdict = {}
    for ref, check_row in master["acceptance"].items():
        pair = master["groups"]["curves"]["comparisons"][ref]
        tests = dict(check_row["gates"], color=check_row["right_color"],
                     recall=check_row["right_match"] and check_row["valid_matches"], example=check_row["example"])
        tests.pop("passed")
        require(all(tests.values()) == check_row["passed"], f"invalid acceptance {ref}")
        verdict[ref] = dict(checks=tests, ref=ref, trial=arm, passed=check_row["passed"],
                            count=pair["valid_windows"],
                            angles=[pair["route_mean"][a]["tracking_mae_deg"] for a in (ref, arm)])
    manifest = read(associate.OUT/"manifest.json")
    require(manifest["code_sha256"] == sha(associate.ROOT / "V3/continuity/associate.py"), "history code drift")
    if not check:
        (folder/"frames").mkdir(parents=True, exist_ok=True)

    def job(key):
        w = export(folder, check, archive[key], paths, metrics, cases, boxes, vehicles)
        w["history"] = history(folder, check, key, cases[arm][key], manifest)
        return key, w

    with ThreadPoolExecutor(max_workers=2) as pool:
        windows = dict(pool.map(job, sorted(archive)))
    for side in ("object", arm):
        rows = {key: continuity(key, w, side) for key, w in windows.items()}
        for g in groups.values():
            g.setdefault("continuity", {})[side] = identity_eval.group([rows[k] for k in g["keys"]])["pooled"]
        if side == arm:
            for key, w in windows.items():
                w["segments"] = [tr for tr in rows[key]["tracks"] if "segment" in tr]
    example = windows["curve-01"]["frames"][-1]
    require(example["manual"] == [369, 108, 416, 142] and
            all((example["views"][a]["iou"] >= .5) == cars[a]["example_success"] for a in boxes if a!="truth"),
            "changed curve-01 check")
    names = {"truth": "未来实拍", "guard": "特征保留", "object": "车辆记忆", arm: LABEL.get(arm, arm)}
    times = {a: dict(master["latency_s"][a], flash=master["stages_s"][a]["flashrender"]) for a in paths}
    data = dict(arm=arm, names=names, cases=windows, groups=groups, verdict=verdict, links=links, times=times,
                strict=master["strict_vs_object"], speed=master["speed_vs_object"])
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
    print(page, "47 windows, 8 frames × 4 views, 4 past observations, 5 turns in video", sha(page))


HTML = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>转弯车辆连续性与推理耗时 · V3</title>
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
#past{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin-top:10px}
#past figure{margin:0;min-width:0;overflow:hidden;border-radius:6px;background:#142939;color:#fff}
figcaption{font-size:13px;padding:5px 10px;overflow-wrap:anywhere}
#chain{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:6px;margin-top:8px}
#chain button{font-size:13px;padding:6px 0;line-height:1.65;min-width:0}
#chain button[aria-current=true]{outline:2px solid #12685e;outline-offset:1px}
#chain button.ok{background:#dcf3ed;border-color:#bcdfd8}
#chain button.bad{background:#fff0e2;border-color:#f6d9bb}
#chain button:disabled{opacity:.6}
#idNote,#chainNote{overflow-wrap:anywhere}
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
#past{grid-template-columns:1fr}#chain{grid-template-columns:repeat(4,minmax(0,1fr))}
main,.wrap{width:94%}h1{font-size:20px}h2{font-size:16px}
section{padding:13px}#message{font-size:13px}.row,.bar{gap:6px}
article .bar,.stats{padding:6px 7px;font-size:12px}.stats b{font-size:12px}
#tiles{gap:6px}article small{display:none}#slider{order:10;flex-basis:100%}
#case{width:200px}button,select{padding:4px 8px}#caption,.note{font-size:12px}}
@media(max-width:350px){#tiles{grid-template-columns:1fr}}
</style></head>
<body><header><div class="bar wrap">
<div><h1>转弯车辆连续性与推理耗时</h1>
<p>V3　/　comma2k19 单前视　·　47 窗离线回放　·　未来 0.8 秒　·　重复开发样本，无独立测试</p></div>
<nav class="row"><a href="#history">历史 ID</a><a href="curve-01.png">末帧对照图</a><a href="comparison.mp4">五倍慢放</a><a href="#results">验收与指标 ↓</a></nav>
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
<section>
<div class="bar"><h2>实拍片段里，车辆在哪一帧丢失？</h2><select id="segment" aria-label="实拍车辆片段"></select></div>
<p id="chainNote" class="note"></p>
<div id="chain"></div>
<p class="note">选中时间可跳到对应画面。紫色虚线标示实拍车框在四列中的同一位置。连续要求相邻两帧均有匹配，且右列两框也能独立关联。错位、遮挡和漏检都会断开关联。片段只用于评分，不能直接对应历史 ID。</p>
</section>
<section id="history">
<div class="bar"><h2>输入证据　·　截止前四帧</h2><select id="track" aria-label="历史车辆编号"></select></div>
<p id="idNote"></p>
<div id="past"></div>
<p class="note">单前视宽图为 832 × 256。白色竖线内为中央 448 列。青框为当前编号的检测框，橙虚线为局部纹理互检补齐的位置。未确认关联的时刻留空。跟踪置信度为启发式分数。编号只在本窗口内有效，没有车辆身份真值。</p>
<p class="note">从截止框向过去回查，可信记录至少有一帧历史检测支持。只有实际参与生成条件的编号才显示相对角速度与当前帧覆盖像素。外推运动可能来自视差。它不能证明最终画面保留了车辆。</p>
</section>
<section><h2>定位失配与误差较大的画面</h2>
<p class="note">按本次预测的逐帧结果定位。按下按钮可跳至相应画面并显示车框。单帧只供排查，验收使用完整分组。</p>
<div id="examples"></div></section>
<section id="results">
<div class="bar"><h2>固定验收条件</h2><a href="../../../../V3/continuity/PLAN.md">实验计划 ↗</a></div>
<p class="note">保留扩幅基线、特征保留和车辆记忆三组对照。弯道 24 窗要求 LPIPS 和越界色差下降，SSIM 不降，共同可测的转角跟随误差不升，原有可测窗全部保留。</p>
<p class="note">5 个大右转还须实拍车框色差下降、召回不降且有实际匹配。另核查 curve-01 末帧右侧车，按固定目视框计算交并比（IoU），达到 0.50 才算通过。</p>
<div class="scroll"><table id="checks"></table></div><p id="strict"></p>
<p class="note">验收表按每对版本与实拍共同可跟踪的弯道比较。下表的跟随误差只统计四版与实拍都能跟踪的窗口。跟踪缺测时，画质仍计分。</p>
</section>
<section><div class="bar"><h2>同窗得分</h2><select id="scope" aria-label="统计范围"></select></div>
<p class="note" id="sample"></p>
<div class="scroll"><table id="scores"></table></div>
<div class="scroll"><table id="pairs"></table></div>
<p class="note">连续对以实拍端相邻关联对为分母，逐帧合计。片段统计只看至少三帧的实拍关联。末帧丢失只计持续到 +0.8 秒且此前至少有一次匹配的片段。疑似换车表示生成框跨帧连到了另一辆已匹配车，可能由检测偏移引起。</p>
<p class="note" id="counts"></p>
<details><summary>展开跟踪失败的窗口与按像素汇总的越界色差</summary><div class="scroll"><table id="missing"></table></div></details>
<p class="note">按有效帧、窗口、完整行程逐级等权。LPIPS 衡量感知差异，SSIM 衡量结构相似度。色差均为 RGB 平均绝对误差（0～255）。越界指采样位置落在截止宽图外（含上下边界）。车框色差取实拍检测框并集。空区域不计分。跟随误差比较光流估算的背景转角与驾驶请求。</p>
<p class="note">YOLOv5s 将小汽车、公交车和卡车合并，置信分至少 0.35，按 IoU 从高到低一对一匹配，门槛 0.50。召回只计有实拍框的帧。匹配框和额外预测框按帧合计，同一辆车可反复出现。检测框是弱标签，匹配不能确认车辆身份。</p>
</section>
<section><h2>每窗生成八帧的耗时</h2>
<div class="scroll"><table id="timing"></table></div>
<p class="note">DGX Spark · NVIDIA GB10。以 47 窗的单次总耗时计，包含推理链。实际调用历史身份时，另计入截止检测、历史检测和关联耗时。未调用的离线诊断不计时，未计原片预抽帧、初始化、写盘、评分与网页展示。慢放速度与推理速度无关。</p>
</section>
<section><h2>来源与限制</h2>
<p class="note">原片每秒 20 帧，每隔两帧取样，实拍与预测均为 448 × 256 像素。各版共用冻结驾驶请求和种子 17，右列采样步数逐窗标明。Wan 解码输出直接评分。记录机位与请求机位存在差异。没有按角度移动参考车框。画面用于离线研究，不能据此判断新行程表现。</p>
<div id="links" class="links"></div></section>
<footer>V3　/　FlashRender　·　单前视研究原型　·　仅供离线回放</footer></main>
<script id="payload" type="application/json">@@DATA@@</script>
<script>
'use strict';
const $=id=>document.getElementById(id), d=JSON.parse($('payload').textContent);
const sides=Object.keys(d.names), models=sides.slice(1), arm=d.arm, name=k=>k==="sensor"?"扩幅基线":d.names[k];
const n=(x,p=2)=>x==null?'缺测':Number(x).toFixed(p), deg=x=>x==null?'缺测':(x<0?'左 ':'右 ')+n(Math.abs(x))+'°';
const value=(x,unit,p=2)=>x==null?'缺测':n(x,p)+unit;
const menu=(id,rows)=>$(id).replaceChildren(...rows.map(([k,label])=>new Option(label,k)));
let key='curve-01', t=8, pin=null, rev=0, current=null, playing=false, timer, chosen=null;
const photo=async file=>{const img=new Image();img.src=file;await img.decode();return img};
function pause(){clearTimeout(timer);playing=false;$('play').textContent='▶ 慢放'}
function box(ctx,rect,color,dashed=false){
 const [l,t,r,b]=rect;ctx.setLineDash(dashed?[6,4]:[]);
 ctx.lineWidth=3;ctx.strokeStyle='#00162699';ctx.strokeRect(l,t,r-l,b-t);
 ctx.lineWidth=1.8;ctx.strokeStyle=color;ctx.strokeRect(l,t,r-l,b-t)
}
function historyView(){
 const h=d.cases[key].history, tr=h.tracks.find(o=>o.id===$('track').value);
 const trusted=h.tracks.filter(o=>o.trusted).length;
 let note=h.active?'本窗调用历史跟踪，含截止检测共 '+n(h.seconds,3)+' 秒。':
     (arm==='rotate'?'加速对照沿用车辆记忆，本页新增编号只供复核。':'本窗未调用新增跟踪，编号只供复核。');
 note+='截止 '+h.tracks.length+' 框，可信 '+trusted+' 条。';
 if(tr){
  note+=' '+tr.id+'　'+(tr.trusted?'可信':'待确认')+'，分数 '+n(tr.confidence)+'。';
  if(tr.centre.length){
   note+='已参与生成条件，相对角速度 '+n(tr.angular)+'°/秒，历史纹理支持 '+tr.support+' 像素。当前帧条件覆盖 '+tr.pixels[t-1]+' 像素。'
  }else note+='未按该编号构造生成条件。';
 }
 $('idNote').textContent=note;
 for(let i=0;i<4;i++){
  const figure=$('past').children[i], c=figure.querySelector('canvas').getContext('2d');
  c.drawImage(current.past[i],0,0);c.setLineDash([7,6]);c.lineWidth=1.5;c.strokeStyle='#fffc';
  c.beginPath();for(const x of [192,640]){c.moveTo(x,0);c.lineTo(x,256)}c.stroke();
  const o=tr?.entries[i];
  if(o){
   const [x,y]=o.box, color=o.source==='patch'?'#ffb95d':'#63ffdd';
   box(c,o.box,color,o.source==='patch');
   c.setLineDash([]);c.font='bold 21px sans-serif';c.fillStyle='#102333';
   const u=Math.min(x,774),v=y>32?y-30:y+3;c.fillRect(u,v,58,29);
   c.fillStyle=color;c.fillText('#'+tr.id.split('/')[1],u+5,v+22)
  }
  const title=i===3?'截止帧':'−0.'+(3-i)+' 秒';
  figure.querySelector('figcaption').textContent=title+'　·　原帧 '+h.frames[i]+'　·　'+
   (o?tr.id+'　'+(o.source==='patch'?'纹理补检':'检测框'):(tr?'无关联':'无截止车框'))
 }
}
function timeline(){
 const w=d.cases[key], seg=w.segments[+$('segment').value];
 $('chain').replaceChildren();
 $('chainNote').textContent=!seg?'本窗未找到持续至少三帧的实拍片段。':
  '实拍连续 '+seg.real.length+' 帧，右列匹配 '+seg.pred.filter(x=>x!==null).length+' 帧，连续 '+seg.edges.filter(x=>x==='continuous').length+' / '+seg.edges.length+' 对。'+
  (seg.segment.end_loss?'末帧已失去匹配。':seg.segment.internal_gap?'有中途漏帧。':seg.segment.never?'全段未匹配。':'');
 if(!seg)return;
 for(let i=1;i<=8;i++){
  const j=i-seg.start, b=document.createElement('button'), valid=j>=0&&j<seg.pred.length;
  const linked=seg.pred[j]!=null, edge=seg.edges[j-1];
  const text=!valid?'段外':!linked?'未匹配':edge==='continuous'?'连续':edge==='switch_risk'?'疑似换车':edge==='unlinked'?'断链':'匹配';
  b.disabled=!valid;b.className=valid?(text==='匹配'||text==='连续'?'ok':'bad'):'';
  b.innerHTML='+0.'+i+' 秒<br>'+text;b.setAttribute('aria-current',String(i===t));
  b.onclick=()=>{pin=null;$('boxes').checked=true;seek(i);$('view').scrollIntoView()};
  $('chain').append(b)
 }
}
function setupEvidence(w){
 const segments=w.segments.map((s,i)=>[i,'片段 '+(i+1)+' · +0.'+s.start+' 至 +0.'+(s.start+s.real.length-1)+' 秒']);
 menu('segment',segments.length?segments:[['','无连续片段']]);$('segment').disabled=!segments.length;
 if(chosen!=null)$('segment').value=chosen;
 chosen=null;
 const list=w.history.tracks.map(tr=>[tr.id,tr.id+(tr.centre.length?' · 参与条件':tr.trusted?' · 可信':' · 待确认')]);
 menu('track',list.length?list:[['','无截止车框']]);$('track').disabled=!list.length;
 const focus=w.history.tracks.find(o=>o.trusted&&o.entries[3].box[2]===832)||w.history.tracks.find(o=>o.centre.length)||w.history.tracks.find(o=>o.trusted);
 if(focus)$('track').value=focus.id;
 $('past').innerHTML='<figure><figcaption></figcaption><canvas width="832" height="256"></canvas></figure>'.repeat(4)
}
function draw(){
 if(!current)return;
 const {frame,images}=current, [x,y]=pin||frame.roi, show=$('boxes').checked;
 const seg=d.cases[key].segments[+$('segment').value], idx=seg?.real[t-seg.start];
 for(const [j,a] of sides.entries()){
  const item=frame.views[a], full=$('full-'+a).getContext('2d'), detail=$('detail-'+a).getContext('2d');
  full.drawImage(images[j],0,0);
  detail.imageSmoothingEnabled=false;detail.drawImage(images[j],x,y,112,64,0,0,448,256);
  if(show){
   item.boxes.forEach((rect,i)=>box(full,rect,!j?'#66e2ff':item.matched.includes(i)?'#69ffae':'#ffa860'));
   if(frame.manual)box(full,frame.manual,'#ffdb6a',true)
   if(idx!=null)box(full,frame.views.truth.boxes[idx],'#f0a5ff',true)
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
  const src='frames/'+key+'/';
  const all=await Promise.all([...sides.map(a=>photo(src+a+'-'+t+'.png')),
                              ...[0,1,2,3].map(i=>photo(src+'past-'+i+'.png'))]);
  if(sequence!==rev)return;
  if($('past').dataset.key!==key){setupEvidence(w);$('past').dataset.key=key}
  else if(chosen!=null){$('segment').value=chosen;chosen=null}
  $('clock').textContent='+0.'+t+' 秒';
  $('tiles').innerHTML=sides.map(a=>card(a,frame)).join('');
  current={frame,images:all.slice(0,4),past:all.slice(4)};draw();timeline();historyView();
  $('place').textContent=key+'　·　截止原帧 '+w.cutoff+' → '+frame.target+'　·　请求 '+deg(frame.request)+'　·　记录 '+deg(frame.recorded)+'　·　右列 '+w.history.steps+' 步';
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
  return {id,i,missed:real-v.matched.length,real,lpips:v.lpips,delta:v.lpips-f.views.object.lpips,color:v.color}
 }));
 const worst=metric=>rows.filter(r=>r[metric]!=null).sort((a,b)=>b[metric]-a[metric])[0];
 function add(title,row,describe){
  if(!row)return;
  const b=document.createElement('button');b.innerHTML='<b>'+title+'</b><span>'+row.id+'　+0.'+(row.i+1)+' 秒　·　'+describe(row)+'</span>';
  b.onclick=()=>{$('group').value='all';$('boxes').checked=true;t=row.i+1;chosen=row.seg??null;select(row.id);$('view').scrollIntoView()};
  $('examples').append(b)
 }
 add('整帧未匹配实拍框最多',worst('missed'),r=>r.missed+' / '+r.real+' 框');
 const segments=Object.entries(d.cases).flatMap(([id,w])=>w.segments.map((item,seg)=>({id,seg,item})));
 const loss=segments.find(r=>r.item.segment.end_loss);
 if(loss)add('曾匹配，末帧丢失',{...loss,i:7},r=>'实拍片段 '+(r.seg+1));
 const gap=segments.find(r=>r.item.segment.internal_gap);
 if(gap)add('中途断开，之后恢复',{...gap,i:gap.item.start-1+gap.item.pred.indexOf(null,gap.item.pred.findIndex(x=>x!=null))},r=>'实拍片段 '+(r.seg+1));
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
 table('pairs',['版本','连续 / 实拍相邻对','疑似换车对','完整 / 实拍片段','中途漏帧','末帧丢失 / 可查片段'],
  Object.entries(g.continuity).map(([a,m])=>[a,name(a),m.continuous_pairs+' / '+m.real_pairs,m.switch_risk_pairs,
   m.full+' / '+m.segments,m.internal_gap,m.end_loss+' / '+m.end_eligible]));
 table('missing',['版本','越界色差（像素等权）','跟踪失败（含实拍）'],
  rows.map(([a,m])=>[a,name(a),n(m.pooled),m.lost.join('、')||'无']))
}
function results(){
 const labels={lpips:'LPIPS',ssim:'SSIM',outside:'越界色差',yaw:'跟随误差',coverage:'跟踪覆盖',color:'车框色差',recall:'车辆召回',example:'右侧车匹配'};
 const main=d.strict;
 const verdict=g=>g.passed?'通过':'未通过';
 $('message').className=main.passed?'ok':'bad';
 const m=d.times[arm], old=d.times.object, right=d.groups.large_right.results;
 $('message').textContent=name(arm)+'相对车辆记忆，'+verdict(main)+'严格验收。大右转召回 '+n(right.object.recall*100)+'% → '+n(right[arm].recall*100)+'%。全流程中位 '+n(old.median,3)+' → '+n(m.median,3)+' 秒。'+(m.within_horizon?'0.8 秒内完成 '+m.within_horizon+' 窗。':'没有一窗在 0.8 秒内完成。');
 $('strict').textContent='严格验收还要求相对车辆记忆，大右转召回严格提高（'+(main.recall_improved?'通过':'未通过')+'），FlashRender 和全流程中位耗时下降且全流程 P95 不增（'+(main.speed?'通过':'未通过')+'）。';
 table('checks',['版本 / 对照','共同弯道','跟随误差（对照 → 该版）','未通过或缺测','结论'],
  Object.values(d.verdict).map(g=>[g.trial,name(g.trial)+' / '+name(g.ref),g.count+' 窗',g.angles.map(x=>value(x,'°',5)).join(' → '),
   Object.keys(labels).filter(k=>!g.checks[k]).map(k=>labels[k]).join('、')||'无',
   '<b class="'+(g.passed?'ok':'bad')+'">'+verdict(g)+'</b>']));
 table('timing',['版本','FlashRender 中位','FlashRender P95','全流程中位','全流程 P95','0.8 秒内完成'],
  Object.entries(d.times).map(([a,m])=>[a,name(a),value(m.flash.median,' 秒',3),value(m.flash.p95,' 秒',3),value(m.median,' 秒',3),value(m.p95,' 秒',3),m.within_horizon+' / 47']));
 for(const a of Object.keys(d.links)){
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
$('track').onchange=()=>{if(current)historyView()};
$('segment').onchange=()=>{if(current){$('boxes').checked=true;timeline();draw()}};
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
