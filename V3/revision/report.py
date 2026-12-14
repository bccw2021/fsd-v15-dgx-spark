"""Export a portable offline dashboard from completed, independently scored forecasts."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np

from V3.evaluate import I, JOINT, ROOT, pixels, read, require, sha
from V3.viewer import digest, png

RUN = ROOT / "runs/v3-control-20261213"
OLD = ROOT / "runs/v3-flashrender-20261213/replay"
REFS = ("V3", "I", "repeat")
NAMES = {"V3": "首版 V3", "I": "V2 I", "repeat": "重复截止帧", "aligned": "单帧对齐",
         "memory": "四帧记忆", "fast": "记忆加速", "basefast": "首版减步",
         "meanflow": "第二阶段", "stage2": "第二阶段"}
DESCRIPTIONS = {
    "aligned": "使用截止帧视觉特征和深度，源与目标机位均采用完整驾驶请求。",
    "memory": "在单帧对齐上加入之前三帧的视觉特征和深度，采样 4 步。",
    "fast": "沿用四帧记忆的源条件，采样减至 2 步。",
    "basefast": "沿用首版 V3 的源条件，采样减至 2 步。",
    "meanflow": "使用第二阶段 meanflow_epoch_20.safetensors 和首版 V3 的源条件，采样 4 步。",
    "V3": "第三阶段 onpolicy_epoch_5.safetensors。首版 FlashRender 的源相机沿预测位置移动并保持朝向不变，采样 4 步。",
    "I": "V2 封存的 MiniWorld 画面，使用同窗实拍作为参考。",
    "repeat": "将截止实拍原样重复至全部 8 个未来时刻，不运行生成模型。",
}


def load_scores(root, arms):
    require(arms and len(arms) == len(set(arms)), "supply distinct forecast arms")
    scores = {}
    for arm in arms:
        require(re.fullmatch(r"[a-z][a-z0-9_-]*", arm) and arm not in (*REFS, "real"),
                f"invalid arm {arm}")
        s = read(root / arm / "metrics.json")
        keys = [w["key"] for w in s["windows"]]
        require(s["arm"] == arm and 0 < len(keys) == len(set(keys)) == s["n_windows"]
                and set(s["keys"]) == set(keys), f"{arm} inconsistent windows")
        scores[arm] = s
    return scores


def extract(w, arm):
    frames = w["images"][arm]["frames"]
    angles = w["flow"][arm]["angles_deg"]
    edges = w["edge_proxy"]["frames"]
    require(len(frames) == len(edges) == 8 and (angles is None or len(angles) == 8),
            f'{w["key"]} {arm} incomplete series')
    return dict(frames=frames, angles=angles, seconds=w["seconds"].get(arm), stages=w["stages_s"].get(arm, {}),
                edge=[None if f["mae"] is None else f["mae"][arm] for f in edges],
                track=w["stats"][arm]["tracking_mae_deg"] if w["stats"][arm] is not None else None)


def export_key(root, key, rows, prior, job, scores, check):
    """Verify the observed frame, request and exported RGB before displaying a score."""
    truth = pixels(JOINT / "truth" / f"{key}.npy")
    require(digest(truth) == prior["truth_sha256"] and digest(truth[0]) == prior["input_sha256"],
            f"{key} reference differs")
    original = pixels(OLD / key / "rgb.npy")
    old_i = pixels(I / "cases" / key / "rgb.npy")
    require(digest(original) == prior["rgb_sha256"] and digest(old_i) == job["rgb_sha"],
            f"{key} archive differs")
    clips = {"real": truth, "V3": original, "I": old_i, "repeat": np.broadcast_to(truth[0], truth.shape)}
    first = next(iter(rows.values()))
    request = prior["driving"]["V3"]["request_deg"]
    columns = [f["columns"] for f in first["edge_proxy"]["frames"]]
    info = {a: extract(first, a) for a in REFS}
    for a, w in rows.items():
        path = root / a / key / "rgb.npy"
        require(sha(path) == scores[a]["files_sha256"][key]["rgb.npy"], f"{a} {key} file drift")
        clips[a] = pixels(path)
        require(digest(clips[a]) == w["rgb_sha256"] and w["route"] == prior["route"]
                and w["truth_sha256"] == prior["truth_sha256"] and w["input_sha256"] == prior["input_sha256"]
                and np.allclose(request, w["request_deg"], atol=1e-6, rtol=0)
                and columns == [f["columns"] for f in w["edge_proxy"]["frames"]], f"{a} {key} alignment")
        require(all(extract(w, ref) == info[ref] for ref in REFS), f"{key} inconsistent controls")
        info[a] = extract(w, a)
    out = root / "report-images" / key
    require(not out.is_symlink(), "linked output")
    if not check:
        out.mkdir(exist_ok=True)
    for name, rgb in clips.items():
        for i in range(1, 9):
            if name != "real":
                err = np.abs(rgb[i].astype(np.int16) - truth[i]).mean()
                require(abs(err - info[name]["frames"][i-1]["mae"]) < 1e-6, f"{key} {name} frame {i}")
            png(out / f"{name}-{i}.png", rgb[i], check)
    return dict(route=prior["route"], cutoff=prior["cutoff"], ids=prior["raw_frame_indices"][1:],
                speed=prior["speed_mps"], request=request, recorded=prior["recorded"]["yaw_right_deg"],
                real=first["flow"]["real"]["angles_deg"], columns=columns, info=info)


def route_mean(windows, field):
    """Each trip has one vote, regardless of how many windows it contributes."""
    groups = {}
    for w in windows:
        groups.setdefault(w["route"], []).append(field(w))
    return mean(mean(v) for v in groups.values()) if groups else None


def aggregate(cases, keys, arms):
    windows = [cases[k] for k in keys]
    valid = [w for w in windows if w["real"] is not None and all(w["info"][a]["track"] is not None for a in arms)]
    edge = [w for w in windows if any(w["columns"])]
    def counts(items):
        return [len(items), len({w["route"] for w in items})]

    metrics = {}
    for a in arms:
        def metric(name):
            return route_mean(windows, lambda w: mean(f[name] for f in w["info"][a]["frames"]))

        times = [w["info"][a]["seconds"] for w in windows] if a != "repeat" else []
        stages = {stage: float(np.median([w["info"][a]["stages"][stage] for w in windows]))
                  for stage in windows[0]["info"][a]["stages"]}
        metrics[a] = dict(
            lp=metric("lpips"), ss=metric("ssim"), psnr=metric("psnr_db"), mae=metric("mae"),
            series=[route_mean(windows, lambda w: w["info"][a]["frames"][j]["lpips"]) for j in range(8)],
            edge=route_mean(edge, lambda w: mean(x for x in w["info"][a]["edge"] if x is not None)),
            track=route_mean(valid, lambda w: w["info"][a]["track"]),
            failures=[k for k in keys if cases[k]["info"][a]["angles"] is None],
            median=float(np.median(times)) if times else None, p95=float(np.percentile(times, 95)) if times else None,
            under=sum(t < .8 for t in times) if times else None, stages=stages)
    return dict(keys=keys, total=counts(windows), track=counts(valid), edge=counts(edge),
                edgeFrames=sum(n > 0 for w in windows for n in w["columns"]),
                missing=[k for k in keys if cases[k]["real"] is None], metrics=metrics)


def build(arms, *, root=RUN, check=False):
    scores = load_scores(root, arms)
    prior = {w["key"]: w for w in read(OLD / "scores.json")["windows"]}
    jobs = {w["key"]: w for w in read(I / "gpu.json")}
    index = {}
    for name, score in scores.items():
        for w in score["windows"]:
            require(w["key"] in prior and w["key"] in jobs, "unexpected replay key")
            index.setdefault(w["key"], {})[name] = w
    folder, path = root / "report-images", root / "report.html"
    require(not folder.is_symlink() and not path.is_symlink(), "linked report destination")
    if not check:
        folder.mkdir(exist_ok=True)

    def process(key):
        return key, export_key(root, key, index[key], prior[key], jobs[key], scores, check)

    with ThreadPoolExecutor(max_workers=2) as pool:
        cases = dict(pool.map(process, sorted(index)))
    pairs = {}
    for n, a in enumerate(arms):
        for b in [*arms[n+1:], "V3"]:
            displayed = list(dict.fromkeys([a, b, *REFS]))
            overlap = [k for k, w in cases.items() if all(x in w["info"] for x in displayed)]
            if not overlap:
                continue
            pair = {}
            for group in ("all", "curves", "original"):
                keys = [k for k in overlap if group == "all" or k.startswith("curve-") == (group == "curves")]
                if keys:
                    pair[group] = aggregate(cases, keys, displayed)
            if b == "V3":
                for ref in REFS:
                    pairs[a + "/" + ref] = pair
                m = pair["all"]["metrics"][a]
                src = scores[a]["route_mean"]["images"][a]
                require(abs(m["lp"] - src["lpips"]) < 1e-7 and abs(m["ss"] - src["ssim"]) < 1e-7,
                        f"{a} route means differ from metrics.json")
            else:
                pairs[a + "/" + b] = pair
                pairs[b + "/" + a] = pair
    require(scores == load_scores(root, arms), "metrics changed during export")
    names = {a: NAMES.get(a, a) for a in (*arms, *REFS)}
    test = any(s.get("report_test_copy") for s in scores.values())
    data = dict(arms=arms, cases=cases, pairs=pairs, names=names, descriptions=DESCRIPTIONS, test=test,
                gates={a: s["gates"] for a, s in scores.items()},
                coverage={a: [s["n_windows"], s["n_routes"]] for a, s in scores.items()})
    data["border"] = {}
    if "memory" in arms and (root/"border.json").exists():
        data["border"] = {r["key"]: r["frames"][-1] for r in read(root/"border.json")["rows"]}
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    html = TEMPLATE.replace("@@DATA", encoded)
    if check:
        require(path.read_text(encoding="utf-8") == html, "stale report")
    else:
        with TemporaryDirectory(dir=root) as tmp:
            result = Path(tmp) / "report.html"
            result.write_text(html, encoding="utf-8")
            result.replace(path)
    images = sum((4 + len(r)) * 8 for r in index.values())
    print(path, len(cases), "windows,", images, "lossless images,", len(pairs), "selectable comparisons")
    return path


TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>V3 前视回放 · 同窗对照</title>
<style>
:root{color-scheme:dark;--bg:#0e141b;--fg:#f0f5f8;--hint:#a8b8ca;--line:#303b49;--panel:#18212b;
 --a:#68e1c9;--b:#b1bbff;--sun:#ffd384;--red:#ff9d86;font:14px/1.55 system-ui,"Noto Sans CJK SC","Microsoft Yahei",sans-serif;
 font-variant-numeric:tabular-nums}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg)}
main{width:min(95%,1560px);margin:20px auto 42px}h1,h2,h3,p,figure{margin:0}h1{font-size:clamp(21px,2.1vw,30px);letter-spacing:-.025em}
h2{font-size:20px}h3{font-size:16px}a{color:var(--a);text-underline-offset:4px}
[hidden]{display:none!important}.row,.set,header,nav{display:flex;align-items:center;flex-wrap:wrap;gap:9px;min-width:0}
.row,header{justify-content:space-between}.sub,p,summary{color:var(--hint)}p{margin:6px 0 11px}
nav{gap:16px}#badge{height:34px;width:34px;color:var(--a)}#test{color:var(--sun);font-weight:700}
button,select{font:inherit;line-height:1.2;background:#202b38;border:1px solid #435064;color:inherit;cursor:pointer;border-radius:6px;
 padding:8px 11px;min-height:35px;max-width:100%}button:active{transform:translateY(1px)}button:hover,select:hover{border-color:var(--a)}
button:disabled{opacity:.4;cursor:default}button:focus-visible,select:focus-visible,a:focus-visible{outline:2px solid var(--sun);outline-offset:2px}
#forms{border-top:1px solid var(--line);border-bottom:1px solid var(--line);padding:14px 0;margin:14px 0}
#forms select{font-weight:600}label{display:flex;align-items:center;gap:7px}.a,#arm{color:var(--a)}.b,#ref{color:var(--b)}
#compare{color:var(--hint)}#shortcuts{display:flex;gap:5px;flex-wrap:wrap}
#shortcuts button{min-height:30px;font-size:13px;background:transparent;padding:6px 10px}
#shortcuts button[aria-pressed=true]{color:var(--a);background:#183530;border-color:#397e74}
#selection{display:flex;gap:5px;min-width:0;align-items:center}#clip{width:278px;min-width:0}
#status{color:var(--hint);overflow-wrap:anywhere}#status[data-state=error]{color:var(--red)}
#stamp{font-size:18px;font-weight:700}#cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin:12px 0}
article{--accent:var(--fg);background:var(--panel);border:1px solid var(--line);border-top:2px solid var(--accent);border-radius:7px;
 padding:0 9px;min-width:0}article#primary{--accent:var(--a)}article#reference{--accent:var(--b)}
article h3{color:var(--accent)}article .row{padding:8px 1px;font-size:13px}
.picture{width:100%;height:auto;display:block;border:none;min-height:0;position:relative;overflow:hidden;cursor:crosshair;
 border-radius:2px;padding:0;background:#131a24}.picture img{display:block;width:100%;aspect-ratio:7/4}
.picture i{position:absolute;top:0;bottom:0;pointer-events:none;background:#ffcd7733;outline:1px solid var(--sun)}
.metrics{display:flex;gap:7px;justify-content:space-between;flex-wrap:wrap;font-size:13px;color:var(--hint);padding:9px 0}
.metrics b{font-weight:600;color:var(--fg);margin-left:5px}
#transport{display:grid;grid-template-columns:auto 1fr;gap:16px;align-items:center}
#playback{display:grid;gap:6px}#playback .set{gap:5px}#play{width:68px;background:var(--a);border-color:transparent;color:#102822;font-weight:700}
#rate{font-size:13px;text-align:center;min-height:31px;padding:5px}
#strip{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:7px}
#strip button{min-width:0;padding:0;overflow:hidden;font-size:13px;color:var(--hint);background:var(--panel);border-color:var(--line)}
#strip img{display:block;width:100%;height:clamp(42px,3.75vw,64px);object-fit:cover;opacity:.7}
#strip span{display:block;padding:4px}#strip button[aria-pressed=true]{font-weight:700;color:var(--a);border-color:var(--a);background:#173632}
#strip button[aria-pressed=true] img,#strip button:hover img{opacity:1}
#footprint{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(255px,100%),1fr));gap:10px}
#footprint img{display:block;width:100%;aspect-ratio:7/4;border-radius:5px;margin:6px auto}
#borderNumbers{color:var(--sun)}
#guide{margin-top:10px;font-size:13px}#guide button,#guide select{padding:4px 9px;min-height:28px}input{accent-color:var(--sun)}
section,footer{margin-top:18px;padding-top:16px;border-top:1px solid var(--line)}
#kpis{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px;margin-top:12px}
#kpis div{padding:10px 14px;background:var(--panel);border-radius:6px;color:var(--hint)}
#kpis b{display:block;font-size:22px;font-weight:650;color:var(--fg)}
#kpis .better{color:var(--a)}#kpis .worse{color:var(--red)}.fine{font-size:13px;color:var(--hint)}
#chartGrid{display:grid;grid-template-columns:minmax(0,1.45fr) minmax(320px,1fr);gap:22px;margin:18px 0}
#chart{width:100%;display:block}svg text{fill:var(--hint);font-size:14px}
#chart g{cursor:pointer}#chart rect{fill:transparent}#chart g:hover rect,#chart g.on rect{fill:#43506455}
#chartHead{margin-bottom:6px}#samples{display:flex;flex-direction:column;gap:6px}
#samples button{display:flex;gap:8px;justify-content:space-between;align-items:center;text-align:left;overflow-wrap:anywhere}
#samples span{color:var(--hint)}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap}
th,td{text-align:right;font-weight:450;padding:9px 12px;border-bottom:1px solid var(--line)}
th:first-child{text-align:left}thead{background:#202b38;color:#d2dbe5}tbody tr:hover{background:#1a252f}
tbody th{font-weight:650}summary{cursor:pointer}details{margin-top:8px}#readout{margin-top:13px}
footer{display:grid;grid-template-columns:1fr 1fr;gap:22px;font-size:13px}footer div{min-width:0}
footer p{overflow-wrap:anywhere}#files a{margin-right:10px}#errors{overflow-wrap:anywhere}
@media(max-width:1080px){
 #cards{gap:8px}article{padding:0 6px}.metrics{font-size:12px;gap:4px}.metrics b{margin-left:3px}
 #kpis div{padding:10px;font-size:13px}#kpis b{font-size:19px}#chartGrid{grid-template-columns:minmax(0,1.25fr) minmax(290px,1fr)}
}
@media(max-width:820px){
 #chartGrid,footer{grid-template-columns:1fr;gap:12px}#cards{grid-template-columns:repeat(2,minmax(0,1fr))}
 #observed{grid-column:1/-1}#observed .picture{width:min(100%,448px);margin:auto}
 #kpis{grid-template-columns:repeat(3,minmax(0,1fr))}#strip{gap:4px}#status{font-size:12px}
}
@media(max-width:640px){
 main{margin-top:12px}#badge{width:26px;height:26px}#selection{width:100%}#clip{flex:1}
 #transport{display:flex;flex-direction:column-reverse;align-items:stretch;gap:8px}
 #playback{display:flex;justify-content:space-between;flex-wrap:wrap}
 #strip{grid-template-columns:repeat(4,minmax(0,1fr))}#strip img{height:32px}
 #forms{margin:9px 0;padding:9px 0}#forms label{flex:1;min-width:0}#forms select{min-width:0;flex:1}
 #forms .set{width:100%}#forms label:last-child{flex-basis:100%}select,button{padding:6px;font-size:13px}h3{font-size:14px}
 #shortcuts button{font-size:12px;padding:5px 7px}#kpis{grid-template-columns:repeat(2,minmax(0,1fr));gap:6px}
 article .row{gap:1px;font-size:12px}.metrics{font-size:11px;justify-content:start;gap:1px 10px}
 #samples button{font-size:12px}#chartGrid{gap:10px}.row,.set{gap:6px}th,td{padding:7px}
}
</style>
</head>
<body><main>
<noscript>请启用 JavaScript 读取本地回放。</noscript>
<p id="test" hidden>仅检查页面交互，使用旧回放副本，未测新方案。</p>
<header>
 <div class="set"><svg id="badge" viewBox="0 0 38 38" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linejoin="round" aria-hidden="true">
 <path d="m3 12 16-9 16 9-16 9zM3 19l16 9 16-9M3 26l16 9 16-9"/></svg>
 <h1>V3 前视回放</h1><span class="sub">FlashRender · 单相机</span></div>
 <nav><a id="borderLink" href="#padding">看越界样例 ↓</a><a href="comparison.mp4">四栏慢放 ↗</a><a href="#metrics">行程指标 ↓</a><a href="diagnostics.html">给定实拍的转角诊断 ↗</a></nav>
</header>
<div id="forms" class="row">
 <div class="set">
  <label class="a">方案<select id="arm"></select></label><label class="b">对照<select id="ref"></select></label>
  <label class="sub">范围<select id="group"></select></label>
 </div>
 <div id="shortcuts"></div>
</div>
<div class="row">
 <div id="selection"><button id="before" aria-label="上一窗">‹</button><select id="clip" aria-label="选择回放窗口"></select><button id="after" aria-label="下一窗">›</button></div>
 <div class="set"><span id="stamp"></span><span id="status" role="status"></span></div>
</div>
<div id="cards" aria-label="同步画面"></div>
<div id="transport">
 <div id="playback"><div class="set"><button id="prev" aria-label="上一帧">←</button>
 <button id="play">播放</button><button id="next" aria-label="下一帧">→</button></div>
 <select id="rate" aria-label="播放速度"><option value="500">每秒 2 帧</option><option value="200">每秒 5 帧</option><option value="100">每秒 10 帧</option></select></div>
 <div id="strip" role="group" aria-label="按实拍缩略图选择时刻"></div>
</div>
<div class="row sub" id="guide">
 <div class="set"><select id="zoom" aria-label="联动放大"><option value="1">原画面</option><option value="2">放大 2 倍</option><option value="4">放大 4 倍</option></select>
 <button id="reset">复位</button><label><input id="edge" type="checkbox">标记转出区域</label><span>点击图像联动放大。方向键逐帧，空格播放。</span></div>
 <span id="camera"></span>
</div>
<section id="metrics">
 <div class="row"><h2>同窗比较</h2><strong id="scope"></strong></div>
 <div id="compare"></div><div id="kpis"></div>
 <div id="chartGrid">
  <div>
   <div id="chartHead" class="row"><h3>感知距离 LPIPS ↓</h3><div id="legend" class="set"></div></div>
   <svg id="chart" viewBox="0 0 650 188" role="img" aria-label="按行程等权的未来八帧 LPIPS"></svg>
   <div class="fine">横轴为截止后的秒数。选择曲线上的时刻可切换上方画面。LPIPS 无量纲，越低越好。</div>
  </div>
  <div><h3>回看差值两端的窗口</h3><p class="fine">列出八帧平均 LPIPS 差值最低和最高的窗口，点击查看差异突出的一帧。</p><div id="samples"></div></div>
 </div>
 <div class="row"><h3>共同窗口的行程均值</h3><span class="fine">箭头表示更好的方向。耗时按窗口统计。</span></div>
 <div class="scroll" id="readout"><table><thead><tr><th>方案</th><th>LPIPS ↓</th><th>SSIM ↑</th><th>PSNR（dB）↑</th><th>全图色差 ↓</th><th>边缘色差 ↓</th><th>跟随误差（°）↓</th><th>中位数（秒）↓</th><th>P95（秒）↓</th><th>少于 0.8 秒</th></tr></thead><tbody id="summary"></tbody></table></div>
 <p class="fine" id="counts"></p><details><summary>未能完整跟踪的窗口</summary><div id="errors"></div></details>
 <details><summary>分阶段耗时中位数（秒）</summary><div class="scroll"><table>
 <thead><tr><th>方案</th><th>观测与驾驶</th><th>源条件</th><th>相机、CLIP 与噪声</th><th>去噪</th><th>解码</th><th>总耗时</th></tr></thead>
 <tbody id="stages"></tbody></table></div><p class="fine">各阶段分别取中位数，相加不一定等于总耗时中位数。</p></details>
</section>
<section>
 <h2>弯道验收</h2>
 <p>此表固定使用各方案独立评分时的弯道组，不随上方筛选改变。必须齐备 24 窗，LPIPS 降低、SSIM 不降、跟随误差不升，且首版 V3 可测窗口全部保留。耗时另列。</p>
 <div class="scroll"><table><thead><tr><th>方案</th><th>弯道窗</th><th>本方案可测</th><th>首版可测</th><th>丢失 / 恢复</th><th>相对首版 V3</th><th>相对 V2 I</th></tr></thead>
 <tbody id="criteria"></tbody></table></div>
 <p class="fine">可测数按各方案与实拍分别计算。每项验收的跟随误差使用该方案、首版 V3、V2 I、重复帧与实拍共同有效的窗口。未通过时列出相应条件。</p>
</section>
<section id="padding" hidden>
 <div class="row"><h2>为什么会有横向拉丝</h2><label>单独查看弯道<select id="borderKey"></select></label></div>
 <p>固定显示四帧记忆版的 +0.8 秒。此处单独选窗。先找源画面中被拖长的车身，再看白色范围与最终输出。</p>
 <div id="footprint"></div>
 <p id="borderNumbers"></p>
 <p>白色表示采样点超出 832 × 256 的前视宽图。输入在这些位置沿用边界颜色，网络仍直接生成整张画面。这里的白色范围和上方按转角估算的黄色区域含义不同。</p>
 <p class="fine">来源为 <a href="padding.json">源画面采样坐标统计</a> 和 <a href="border.json">单窗分区误差</a>。分区误差对照实拍，按区域内 RGB 通道取平均绝对差，范围 0 到 255。实车机位可能偏离驾驶请求。越界比例无法直接说明哪些物体可见。</p>
</section>
<footer>
 <div><h3>如何理解对照</h3><p id="explain"></p>
 <p>只比较两个方案都有结果的窗口。每窗计 +0.1 至 +0.8 秒的 8 帧，跳过当前重建。先在窗内平均，再在行程内平均，最后对行程等权。子集不代表完整样本。</p>
 <p>全图色差为 RGB 通道绝对差的均值，范围 0 至 255。标黄列按请求转角估算超出截止裁剪的方向，边缘色差只统计这些列。该近似忽略平移、深度、遮挡和原片宽视野，不能证明物体首次可见。</p>
 <p>跟随误差为背景光流累计转角与驾驶请求之差的绝对值，右转为正。只统计实拍及表中所有方案连续跟踪成功的窗口，画质保留失败窗。实车转角来自融合定位。</p></div>
 <div><h3>样本与证据</h3>
 <p>本机 comma2k19 单前视历史回放，448 × 256 像素，种子 17。预定 47 窗、24 条行程。23 个常规窗与旧驾驶训练截止帧重合，24 个弯道窗与旧驾驶验证截止帧重合。结果无法代表新行程、线上服务或量产 FSD。</p>
 <p>单窗耗时取本机离线记录。各版本计时边界可能不同，不含浏览器发布延迟。播放速度由查看器控制。给定实拍源的转角诊断不参与本页预测比较。</p>
 <p>默认用第三阶段 onpolicy_epoch_5.safetensors。点“阶段权重”可在相同源条件下对照第二阶段 meanflow_epoch_20.safetensors。单帧对齐指仅用截止帧构造源画面。驾驶仍看全部历史。</p>
 <p id="files"></p><a href="../v3-flashrender-20261213/replay/report.html">首版 V3 报告 ↗</a>
 </div>
</footer>
</main>
<script>
"use strict";
const {arms,cases,pairs,names,descriptions,coverage,gates,test,border} = @@DATA;
const $ = id => document.getElementById(id);
const arm = $("arm"), ref = $("ref"), group = $("group"), clip = $("clip");
const tiers = {all:"全部", curves:"弯道", original:"常规"};
const refs = ["V3","I","repeat"], panels = [], ticks = [];
let scope, t = 8, pin = [.5,.5], ticket = 0, playing = false, timer;
const fmt = (v,d=3) => v == null ? "未测" : v.toFixed(d);
const diff = (a,b) => a==null || b==null ? null : a-b;
const signed = (v,d=4) => v==null ? "未测" : (v>0?"+":"")+fmt(v,d);
const angle = a => a==null ? "未测" : (Math.abs(a)<.005?"":a<0?"左 ":"右 ")+fmt(Math.abs(a),2)+"°";
const stamp = i => "+"+(i/10).toFixed(1)+" 秒";
const path = (key,name,i) => "report-images/"+key+"/"+name+"-"+i+".png";
const count = a => a[0]+" 窗 · "+a[1]+" 条行程";
const pair = (a,b) => pairs[a+"/"+b];
function choices(select, values, chosen, label) {
  select.replaceChildren(...values.map(v=>new Option(label(v),v)));
  select.value = values.includes(chosen) ? chosen : values[0];
}
$("test").hidden = !test;
if (test) document.title = "测试副本 · "+document.title;
function verdict(v) {
  if (v.passed==null) return "子集，暂不判定";
  if (v.passed) return "通过";
  return "未通过 · "+[["lpips","LPIPS"],["ssim","SSIM"],["yaw","跟随"],["coverage","覆盖"]]
    .filter(([k])=>!v[k]).map(([,label])=>label).join("、");
}
$("criteria").innerHTML=arms.map(a=>{
  const g=gates[a],v=g.coverage;
  const n=pair(a,"V3").curves?.total[0]||0;
  return '<tr><th scope="row">'+names[a]+'</th>'+[n,v.arm_valid,v.v3_valid,v.lost_keys.length+" / "+v.recovered_keys.length,
    verdict(g.vs_V3),verdict(g.vs_I)].map(x=>"<td>"+x+"</td>").join("")+"</tr>";
}).join("");
choices(arm, arms, arms[0], v=>names[v]);
$("files").innerHTML = arms.map(a=>'<a href="'+a+'/metrics.json">'+names[a]+' · '+count(coverage[a])+' ↗</a>').join(" ");
for (const [name,a,b] of [["朝向对齐","aligned","V3"],["阶段权重","meanflow","V3"],["历史贡献","memory","aligned"],["采样加速","fast","memory"],["首版减步","basefast","V3"]]) {
  if (!pair(a,b)) continue;
  const button = document.createElement("button");
  button.textContent = name;
  button.dataset.pair = a+"/"+b;
  button.onclick = () => select(a,b,group.value,clip.value,t);
  $("shortcuts").append(button);
}
for (const id of ["observed","primary","reference"]) {
  const el=document.createElement("article");
  el.id=id;
  el.innerHTML='<div class="row"><h3></h3><span class="sub"></span></div><button class="picture"><img alt=""><i hidden></i></button><div class="metrics"></div>';
  $("cards").append(el);
  const find = selector => el.querySelector(selector);
  panels.push({title:find("h3"), caption:find("span"), picture:find("button"), metrics:find(".metrics"), edge:find("i")});
  find("button").onclick = event => {
    const rect = event.currentTarget.querySelector("img").getBoundingClientRect();
    pin = event.detail ? [(event.clientX-rect.left)/rect.width,(event.clientY-rect.top)/rect.height] : [.5,.5];
    if ($("zoom").value==="1") $("zoom").value="2";
    zoom();
  };
}
for (let i=1; i<=8; i++) {
  const button=document.createElement("button");
  button.innerHTML='<img alt=""><span>'+stamp(i)+'</span>';
  button.onclick=()=>seek(i);
  $("strip").append(button);
  ticks.push(button);
}
function zoom() {
  const z=+$("zoom").value, c=cases[clip.value], n=c.columns[t-1]/448, right=c.request[t-1]>0;
  const [x,y]=pin.map(v=>Math.max(0,Math.min(1-1/z,v-.5/z)));
  for (const p of panels) {
    const img=p.picture.querySelector("img");
    img.style.transformOrigin="0 0";
    img.style.transform="scale("+z+") translate("+(-100*x)+"%,"+(-100*y)+"%)";
    p.edge.hidden=!$("edge").checked || !n;
    p.edge.style.left=100*z*((right?1-n:0)-x)+"%";
    p.edge.style.width=100*z*n+"%";
  }
}
function showChart() {
  const a=arm.value,b=ref.value,m=scope.metrics;
  $("legend").innerHTML='<b class="a">━━ '+names[a]+'</b><b class="b">━ ━ '+names[b]+'</b>';
  const max=Math.max(.1,Math.ceil(Math.max(...m[a].series,...m[b].series)*10)/10);
  const x=i=>70+78*i, y=v=>158-144*v/max;
  let svg="";
  for (let j=0;j<=4;j++) {
    const v=max*j/4;
    svg+='<path stroke="#354454" d="M50 '+y(v)+' H635"/><text text-anchor="end" x="43" y="'+(y(v)+4)+'">'+fmt(v,2)+'</text>';
  }
  for (const k of [a,b]) {
    const color=k===a?"#68e1c9":"#b1bbff";
    svg+='<polyline fill="none" stroke="'+color+'" stroke-dasharray="'+(k===a?'none':'7 4')+
      '" stroke-width="2.8" points="'+m[k].series.map((v,i)=>x(i)+','+y(v)).join(' ')+'"/>';
    svg+=m[k].series.map((v,i)=>'<circle r="4" fill="'+color+'" cx="'+x(i)+'" cy="'+y(v)+'"/>').join("");
  }
  for (let i=0;i<8;i++) {
    const label=stamp(i+1)+" · "+names[a]+" "+fmt(m[a].series[i],4)+" · "+names[b]+" "+fmt(m[b].series[i],4);
    svg+='<g><title>'+label+'</title><rect x="'+(x(i)-34)+'" y="4" width="68" height="180"/><text text-anchor="middle" x="'+x(i)+'" y="180">+'+fmt((i+1)/10,1)+'</text></g>';
  }
  $("chart").innerHTML=svg;
  $("chart").querySelectorAll("g").forEach((g,i)=>g.onclick=()=>seek(i+1));
}
function examples(a,b) {
  const delta=scope.keys.map(key=>{
    const info=cases[key].info;
    const d=info[a].frames.map((v,i)=>v.lpips-info[b].frames[i].lpips);
    return {key,d,avg:d.reduce((s,x)=>s+x,0)/8};
  }).sort((u,v)=>u.avg-v.avg);
  $("samples").replaceChildren();
  for(const row of new Set([delta[0],delta.at(-1)])){
    const i=row.d.indexOf(row.avg<0?Math.min(...row.d):Math.max(...row.d))+1;
    const button=document.createElement("button");
    button.innerHTML='<span>'+row.key+'　'+stamp(i)+'</span> <b>'+signed(row.avg)+' ↗</b>';
    button.onclick=()=>{stop();load(row.key,i);$("forms").scrollIntoView()};
    $("samples").append(button);
  }
  const n=delta.filter(v=>v.avg<0).length;
  const detail=document.createElement("p");
  detail.className="fine";
  detail.textContent=names[a]+" 在 "+n+" / "+delta.length+" 窗的 LPIPS 更低。此处按窗口计数。";
  $("samples").append(detail);
}
function renderSummary() {
  const a=arm.value,b=ref.value,m=scope.metrics, order=[...new Set([a,b,...refs])];
  $("scope").textContent=tiers[group.value]+" · "+count(scope.total)+" · "+scope.keys.length*8+" 个时刻";
  $("compare").innerHTML='<b class="a">'+names[a]+'</b> 减 <b class="b">'+names[b]+'</b>，绿色表示改善，橙色表示退化。';
  $("kpis").innerHTML=[["lp","LPIPS ↓","",4],["ss","SSIM ↑","",4],["edge","边缘色差 ↓","",2],
                       ["track","跟随误差 ↓","°",3],["median","单窗中位数 ↓"," 秒",3]].map(([k,title,u,d])=>{
    const v=diff(m[a][k],m[b][k]);
    const better=k==="ss"?v>0:v<0;
    return '<div>'+title+'<b class="'+(v==null || v===0?'':better?'better':'worse')+'">'+
      (v==null&&k==="median"?"不适用":signed(v,d)+(v==null?"":u))+'</b></div>';
  }).join("");
  $("summary").innerHTML=order.map(id=>{
    const v=m[id];
    const cols=[fmt(v.lp,4),fmt(v.ss,4),fmt(v.psnr,2),fmt(v.mae,2),fmt(v.edge,2),fmt(v.track),
      ...(!v.median?["—","—","—"]:[fmt(v.median),fmt(v.p95),v.under+" / "+scope.keys.length])];
    return '<tr><th scope="row" class="'+(id===a?'a':id===b?'b':'')+'">'+names[id]+'</th>'+
      cols.map(x=>'<td>'+x+'</td>').join("")+'</tr>';
  }).join("");
  $("counts").textContent="共同跟踪有效 "+count(scope.track)+"。边缘有效 "+count(scope.edge)+" · "+scope.edgeFrames+" 帧。";
  $("stages").innerHTML=order.filter(id=>m[id].stages.total!=null).map(id=>{
    return '<tr><th scope="row">'+names[id]+'</th>'+["observation_uve_drive","source","camera_clip_noise","flashrender","wan_decode","total"]
      .map(k=>"<td>"+fmt(m[id].stages[k])+"</td>").join("")+"</tr>";
  }).join("");
  $("errors").replaceChildren();
  for(const id of [...order,"real"]) {
    const keys=id==="real"?scope.missing:m[id].failures;
    const line=document.createElement("p");
    line.textContent=(names[id]||"实拍")+"　"+keys.length+" 窗　";
    for(const key of keys){
      const link=document.createElement("a");
      link.href=hash(key,8);link.textContent=key;line.append(link,"　");
    }
    $("errors").append(line);
  }
  $("explain").textContent=[a,b].map(k=>names[k]+" · "+(descriptions[k]||"见评分文件。")).join("　");
  showChart();examples(a,b);
}
function select(a,b,g,key,i){
  stop();
  arm.value=arms.includes(a)?a:arms[0];
  a=arm.value;
  const choicesB=[...refs,...arms].filter(x=>pair(a,x));
  choices(ref,choicesB,b,k=>names[k]);
  const groups=pair(a,ref.value);
  choices(group,Object.keys(groups),g,k=>tiers[k]+" · "+groups[k].keys.length+" 窗");
  scope=groups[group.value];
  choices(clip,scope.keys,key,k=>(k.startsWith("curve-")?"弯道":"常规")+"　"+k);
  for(const button of $("shortcuts").children)button.setAttribute("aria-pressed",button.dataset.pair===a+"/"+ref.value);
  $("before").disabled=$("after").disabled=scope.keys.length===1;
  renderSummary();load(clip.value,i);
}
function hash(key,i){
  return "#case="+key+"&t="+i+"&arm="+arm.value+"&ref="+ref.value+"&group="+group.value;
}
async function decode(key,id,i){
  const img=new Image();
  img.src=path(key,id,i);
  try{await img.decode()}catch{throw Error("无法加载 "+path(key,id,i))}
  if(img.naturalWidth!==448||img.naturalHeight!==256)throw Error("图片尺寸不符");
  return img;
}
function stat(label,value){return '<span>'+label+'<b>'+value+'</b></span>'}
async function load(key,i){
  const n=++ticket, c=cases[key], ids=["real",arm.value,ref.value];
  if ($("strip").dataset.key!==key) {
    ticks.forEach((b,j)=>b.firstChild.src=path(key,"real",j+1));
    $("strip").dataset.key=key;
    pin=[.5,.5];
  }
  clip.value=key;t=i;
  $("next").disabled=t===8;$("prev").disabled=t===1;
  $("stamp").textContent=stamp(i);
  ticks.forEach((b,j)=>b.setAttribute("aria-pressed",j+1===t));
  $("chart").querySelectorAll("g").forEach((g,j)=>g.classList.toggle("on",j+1===t));
  $("status").dataset.state="pending";
  $("status").textContent="同步读取三幅画面…";
  $("camera").textContent="";
  $("cards").style.visibility="hidden";
  try {
    const images=await Promise.all(ids.map(a=>decode(key,a,i)));
    if (ticket!==n)return;
    const j=i-1;
    panels.forEach((p,k)=>{
      const id=ids[k],info=c.info[id],img=images[k],label=names[id]||"实拍参考";
      img.alt=key+" "+stamp(i)+" "+label;
      img.dataset.frame=key+"-"+i;
      p.picture.querySelector("img").replaceWith(img);
      p.picture.setAttribute("aria-label",label+"联动放大");
      p.title.textContent=label;
      if(id==="real"){
        p.caption.textContent="实车 "+angle(c.recorded[j]);
        p.metrics.innerHTML=stat("实拍原帧",c.ids[j])+stat("截止速度",fmt(c.speed,1)+" m/s")+stat("跟踪",angle(c.real?.[j]));
      }else{
        const f=info.frames[j];
        p.caption.textContent="跟踪 "+angle(info.angles?.[j]);
        p.metrics.innerHTML=stat("LPIPS",fmt(f.lpips,4))+stat("SSIM",fmt(f.ssim,4))+stat("边缘色差",fmt(info.edge[j],2));
      }
    });
    zoom();
    $("camera").textContent=c.route+"　·　转出 "+c.columns[j]+" 列";
    $("cards").style.visibility="visible";
    $("status").dataset.state="ready";
    $("status").textContent="原帧 "+c.cutoff+" → "+c.ids[j]+"　·　请求 "+angle(c.request[j]);
    try{history.replaceState(null,"",hash(key,i))}catch{}
    if(playing)timer=setTimeout(advance,+$("rate").value);
  } catch(err) {
    if(ticket!==n)return;
    stop();$("status").dataset.state="error";$("status").textContent=err.message;
  }
}
function stop(){playing=false;clearTimeout(timer);$("play").textContent="播放"}
function advance(){load(clip.value,t%8+1)}
function toggle(){if(playing)return stop();playing=true;$("play").textContent="暂停";advance()}
function seek(i){stop();load(clip.value,Math.min(8,Math.max(1,i)))}
function step(delta){stop();load(scope.keys[(clip.selectedIndex+delta+scope.keys.length)%scope.keys.length],t)}
function restore(){
  const q=new URLSearchParams(location.hash.slice(1)),i=+q.get("t");
  const a=q.get("arm")||arms[0], b=q.get("ref")||(a==="memory"&&pair(a,"aligned")?"aligned":"V3");
  select(a,b,q.get("group")||"curves",q.get("case")||"curve-04",Number.isInteger(i)&&i>=1&&i<=8?i:8);
}
$("play").onclick=toggle;
$("prev").onclick=()=>seek(t-1);$("next").onclick=()=>seek(t+1);
$("before").onclick=()=>step(-1);$("after").onclick=()=>step(1);
clip.onchange=()=>seek(t);
arm.onchange=ref.onchange=group.onchange=()=>select(arm.value,ref.value,group.value,clip.value,t);
$("zoom").onchange=$("edge").onchange=zoom;
$("reset").onclick=()=>{pin=[.5,.5];$("zoom").value="1";zoom()};
document.addEventListener("keydown",e=>{
  if(e.metaKey||e.ctrlKey||e.altKey||e.target.matches("input,select"))return;
  if(e.key==="ArrowLeft"||e.key==="ArrowRight"){e.preventDefault();seek(t+(e.key==="ArrowRight"?1:-1))}
  if(e.code==="Space"&&!e.target.matches("button")){e.preventDefault();toggle()}
});
document.addEventListener("visibilitychange",()=>{if(document.hidden)stop()});
window.addEventListener("hashchange",()=>{if(location.hash.startsWith("#case="))restore()});
restore();
const borderMenu=$("borderKey");
$("borderLink").hidden=!Object.keys(border).length;
if(Object.keys(border).length) {
  $("padding").hidden=false;
  choices(borderMenu,Object.keys(border),"curve-01",k=>k+" · "+angle(cases[k].request[7]));
  function showBorder(){
    const k=borderMenu.value, m=border[k];
    const tiles=[["源画面","padding/"+k+"/condition.png"],["超出宽图的位置","padding/"+k+"/outside.png"],
                 ["四帧记忆 · 解码输出",path(k,"memory",8)],["同一时刻实拍",path(k,"real",8)]];
    $("footprint").replaceChildren(...tiles.map(([label,src])=>{
      const f=document.createElement("figure"),caption=document.createElement("figcaption"), img=new Image();
      caption.textContent=label; img.alt=k+" "+label;img.src=src;
      f.append(caption,img);return f;
    }));
    $("borderNumbers").textContent="越界 "+fmt(m.outside_fraction*100,2)+"%　·　越界区色差 "+fmt(m.outside_mae,2)
        +"　·　范围内色差 "+fmt(m.within_mae,2)+"　·　截止原帧 "+cases[k].cutoff+" → "+cases[k].ids[7];
  }
  borderMenu.onchange=showBorder;showBorder();
}
</script></body></html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", nargs="+", help="completed forecast directories, in display order")
    parser.add_argument("--check", action="store_true", help="verify the HTML and all PNGs read-only")
    args = parser.parse_args()
    build(args.arms, check=args.check)
