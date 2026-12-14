"""Export a standalone, scored, single-camera turn viewer. No access to online inference."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from statistics import mean
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from V3.evaluate import I, JOINT, ROOT, pixels, read, require, sha
from V3.revision.report import route_mean
from V3.viewer import digest, png

RUN = ROOT / "runs/v3-turn-20261213"
PREV = ROOT / "runs/v3-control-20261213"
OLD = ROOT / "runs/v3-flashrender-20261213/replay"
PRIMARY = ("mask", "search", "tuned")


def completed_arms(root):
    # The supplementary run is optional and must never replace the primary comparison.
    return (*PRIMARY, "sensor") if (root / "sensor/metrics.json").is_file() else PRIMARY



REFS = ("aligned", "memory", "V3", "I", "repeat")
NAMES = {"V3": "首版 V3", "I": "V2 I", "repeat": "重复截止帧", "aligned": "上轮对齐",
         "memory": "上轮记忆", "mask": "越界处理", "search": "历史检索", "tuned": "相机微调",
         "sensor": "竖向扩幅"}
DESCRIPTIONS = {
    "aligned": "上轮按完整驾驶请求投影截止画面。超出宽图时重复使用边界颜色。",
    "memory": "在上轮对齐版中融合截止帧和前三帧的特征与深度。",
    "mask": "超出截止宽图的采样点使用平滑颜色，停用边界复制。",
    "search": "在越界处理基础上，从截止时刻以前的宽画面中检索特征。",
    "tuned": "保留历史检索，微调 FlashRender 的相机条件适配器。",
    "sensor": "补充诊断。沿用相机微调权重，从截止原片上下两侧补回实拍信息。剩余缺口用周围颜色分级平滑。横向视野不变。",
    "V3": "首版 FlashRender 的源相机沿预测位置移动，朝向不变。",
    "I": "V2 封存的 MiniWorld 画面，使用同窗实拍作为参考。",
    "repeat": "将截止实拍原样重复至全部 8 个未来时刻。",
}


def extract(w, arm, footprint):
    frames = w["images"][arm]["frames"]
    angles = w["flow"][arm]["angles_deg"]
    out = [f["metrics"][arm] if f["pixels"] else None for f in footprint]
    require(len(frames) == len(out) == 8 and (angles is None or len(angles) == 8), "incomplete output")
    return dict(frames=frames, angles=angles, seconds=w["seconds"].get(arm),
                stages=w["stages_s"].get(arm, {}),
                edge=[x["mae"] if x else None for x in out],
                grad=[x["grad_mae"] if x else None for x in out],
                track=w["stats"][arm]["tracking_mae_deg"] if w["stats"][arm] is not None else None)


def export_key(root, key, rows, prior, job, scores, check, arms):
    truth = pixels(JOINT / "truth" / f"{key}.npy")
    require(digest(truth)==prior["truth_sha256"] and digest(truth[0])==prior["input_sha256"],
            f"{key} wrong truth")
    clips = {"real":truth, "V3":pixels(OLD/key/"rgb.npy"), "I":pixels(I/"cases"/key/"rgb.npy"),
             "repeat":np.broadcast_to(truth[0],truth.shape)}
    require(digest(clips["V3"])==prior["rgb_sha256"] and digest(clips["I"])==job["rgb_sha"],
            f"{key} archive drift")
    request = prior["driving"]["V3"]["request_deg"]
    master = rows[arms[-1]]
    outside = master["outside"]["frames"]
    info = {a:extract(master, a, outside) for a in (*arms,*REFS)}
    shared = None
    masks, current = {}, {}
    drafts = {}
    for a,w in rows.items():
        folder = (root if a in arms else PREV)/a/key
        names = ["rgb.npy"]
        if a in arms:
            names.extend(["masks.npz","draft.npy"])
        for name in names:
            require(sha(folder/name)==scores[a]["files_sha256"][key][name], f"{key} {a} {name} drift")
        clips[a] = pixels(folder/"rgb.npy")
        require(digest(clips[a])==w["rgb_sha256"] and w["route"]==prior["route"]
                and w["truth_sha256"]==prior["truth_sha256"] and w["input_sha256"]==prior["input_sha256"]
                and w["cutoff"]==prior["cutoff"] and np.allclose(request,w["request_deg"],atol=1e-6,rtol=0)
                and w["images"][a]==master["images"][a]
                and w["flow"][a]["angles_deg"]==master["flow"][a]["angles_deg"],
                f"{key} {a} unpaired output")
        if a not in arms:
            continue
        drafts[a] = pixels(folder/"draft.npy")
        with np.load(folder/"masks.npz",allow_pickle=False) as m:
            b,h = m["outside"],m["retrieved"]
            c,v = m["current"],m["void"]
            require(c.shape==v.shape==b.shape and c.dtype==v.dtype==bool and
                    np.array_equal(b.astype(int),h.astype(int)+c+v),f"{key} {a} invalid partition")
            current[a] = c
        require(b.dtype==h.dtype==bool and b.shape==h.shape==(8,256,448)
                and not np.any(h & ~b) and (shared is None or np.array_equal(shared,b)), f"{key} {a} masks")
        shared = b
        masks[a] = h
        for i,f in enumerate(w["outside"]["frames"]):
            require(int(b[i].sum())==f["pixels"] and int(h[i].sum())==f["retrieved_pixels"]
                    and int(c[i].sum())==f["current_pixels"] and int(v[i].sum())==f["void_pixels"],
                    f"{key} {a} {i} footprint")
    require(np.array_equal(drafts["search"],drafts["tuned"]) and
            np.array_equal(current["search"],current["tuned"]) and
            np.array_equal(masks["search"],masks["tuned"]), f"{key} retrieval changed")
    # The supplementary sensor arm may only add support in tuned's remaining holes.
    vertical = None
    if "sensor" in arms:
        require(np.array_equal(masks["sensor"],masks["tuned"]) and
                not np.any(current["tuned"] & ~current["sensor"]),f"{key} sensor removed existing support")
        vertical = current["sensor"] & ~current["tuned"]
    out = root/"report-images"/key
    require(not out.is_symlink(), f"linked output {out}")
    if not check:
        out.mkdir(exist_ok=True)
    for i,b in enumerate(shared):
        j = i+1
        for name,rgb in clips.items():
            if name!="real":
                err = np.abs(rgb[j].astype(np.int16)-truth[j])
                require(abs(err.mean()-info[name]["frames"][i]["mae"])<1e-6,f"{key} {name} frame {j}")
                if b.any():
                    require(abs(err[b].mean()-info[name]["edge"][i])<1e-4,f"{key} {name} border {j}")
            png(out/f"{name}-{j}.png",rgb[j],check)
        for name,draft in drafts.items():
            png(out/f"draft-{name}-{j}.png",draft[j],check)
            # Black leaves the base image unchanged under the viewer's screen blend.
            overlay = np.zeros((256,448,3),np.uint8)
            overlay[b] = (255,161,46)
            overlay[masks[name][i]] = (0,236,221)
            overlay[current[name][i]] = (167,135,255)
            if name=="sensor":
                overlay[vertical[i]] = (143,243,66)
            png(out/f"zone-{name}-{j}.png",overlay,check)
    return dict(route=prior["route"], cutoff=prior["cutoff"], ids=prior["raw_frame_indices"][1:],
                speed=prior["speed_mps"], request=request, recorded=prior["recorded"]["yaw_right_deg"],
                real=master["flow"]["real"]["angles_deg"], outside=shared.sum((1,2)).tolist(),
                retrieved={a:m.sum((1,2)).tolist() for a,m in masks.items()},
                current={a:m.sum((1,2)).tolist() for a,m in current.items()},
                vertical=vertical.sum((1,2)).tolist() if vertical is not None else None,info=info)


def aggregate(cases, keys, arm, ref):
    rows = [cases[k] for k in keys]
    valid = [w for w in rows if w["real"] is not None and
             all(w["info"][a]["track"] is not None for a in (arm,ref))]
    edge = [w for w in rows if any(w["outside"])]
    def counts(items):
        return [len(items),len({w["route"] for w in items})]
    metrics = {}
    for a in rows[0]["info"]:
        def metric(name):
            return route_mean(rows,lambda w:mean(f[name] for f in w["info"][a]["frames"]))
        def masked(name):
            return route_mean(edge,lambda w:mean(v for v in w["info"][a][name] if v is not None))
        times = [w["info"][a]["seconds"] for w in rows] if a!="repeat" else []
        stages = {stage:float(np.median([w["info"][a]["stages"][stage] for w in rows]))
                  for stage in rows[0]["info"][a]["stages"]}
        p95_stages = {stage:float(np.percentile([w["info"][a]["stages"][stage] for w in rows],95))
                      for stage in stages}
        metrics[a] = dict(lp=metric("lpips"),ss=metric("ssim"),psnr=metric("psnr_db"),mae=metric("mae"),
            series=[route_mean(rows,lambda w:w["info"][a]["frames"][j]["lpips"]) for j in range(8)],
            edge=masked("edge"),grad=masked("grad"),
            track=route_mean(valid,lambda w:w["info"][a]["track"]) if a in (arm,ref) else None,
            failures=[k for k in keys if cases[k]["info"][a]["angles"] is None or cases[k]["real"] is None],
            median=float(np.median(times)) if times else None,p95=float(np.percentile(times,95)) if times else None,
            under=sum(t<.8 for t in times) if times else None,stages=stages,p95_stages=p95_stages)
    return dict(keys=keys,total=counts(rows),track=counts(valid),edge=counts(edge),
                edgeFrames=sum(n>0 for w in rows for n in w["outside"]),
                px=sum(sum(w["outside"]) for w in rows),found=sum(sum(w["retrieved"][arm]) for w in rows),
                vertical=sum(sum(w["vertical"]) for w in rows) if arm=="sensor" else 0,
                missing=[k for k in keys if cases[k]["real"] is None],metrics=metrics)


def build(*,root=RUN,check=False):
    arms = completed_arms(root)
    prior = {w["key"]:w for w in read(OLD/"scores.json")["windows"]}
    jobs = {w["key"]:w for w in read(I/"gpu.json")}
    scores,rows = {},{}
    for a in (*arms,"aligned","memory"):
        s = read((root if a in arms else PREV)/a/"metrics.json")
        index = {w["key"]:w for w in s["windows"]}
        require(s["arm"]==a and len(index)==len(s["windows"])==47 and set(index)==set(prior),f"{a} missing windows")
        scores[a],rows[a] = s,index
    folder,path = root/"report-images",root/"report.html"
    require(not folder.is_symlink() and not path.is_symlink(),"linked report destination")
    if not check:
        folder.mkdir(exist_ok=True)
    def process(key):
        return key,export_key(root,key,{a:d[key] for a,d in rows.items()},prior[key],jobs[key],scores,check,arms)
    with ThreadPoolExecutor(max_workers=3) as pool:
        cases = dict(pool.map(process,sorted(prior)))
    pairs,gates = {},{}
    for a in arms:
        gates[a] = {}
        for b in (*REFS,*arms[:arms.index(a)]):
            pair = {}
            for group,g in (("all",scores[a]),*scores[a]["groups"].items()):
                agg = aggregate(cases,sorted(g["keys"]),a,b)
                for name in (a,b):
                    m = agg["metrics"][name]
                    require(abs(m["lp"]-g["route_mean"]["images"][name]["lpips"])<1e-7,
                            f"{a} {b} LPIPS mismatch")
                    if agg["edge"][0]:
                        require(abs(m["edge"]-g["outside"]["route_mean"][name]["mae"])<1e-5,
                                f"{a} {b} outside mismatch")
                cmp = g["comparisons"][b]
                require(agg["track"]==[cmp["valid_windows"],cmp["valid_routes"]],f"{a} {b} shared track count")
                if agg["track"][0]:
                    for name in (a,b):
                        require(abs(agg["metrics"][name]["track"]-cmp["route_mean"][name]["tracking_mae_deg"])<1e-6,
                                f"{a} {b} tracking error mismatch")
                regions = {}
                for part in ("current","retrieved","void"):
                    stats = g["outside"][part]
                    ref = stats["route_mean"]
                    regions[part] = dict(px=g["outside"][part+"_pixels"],
                                         frames=sum(1 for k in g["keys"] for f in rows[a][k]["outside"]["frames"]
                                                    if f[part+"_pixels"]>0),
                                         n=[stats["valid_windows"], stats["valid_routes"]],
                                         scores={name:ref[name] if ref else None for name in (a,b)})
                require(sum(part["px"] for part in regions.values())==agg["px"],f"{a} {b} partition totals")
                agg["regions"] = regions
                pair[group] = agg
            pairs[a+"/"+b] = pair
            comparison = scores[a]["groups"]["curves"]["comparisons"].get(b)
            if comparison:
                gates[a][b] = {k:comparison[k] for k in ("checks","lost_keys","recovered_keys","valid_windows")}
    test = any(s.get("report_test_copy") for s in scores.values())
    data = dict(arms=list(reversed(arms)),cases=cases,pairs=pairs,names=NAMES,descriptions=DESCRIPTIONS,
                gates=gates,test=test)
    require(completed_arms(root) == arms, "available experiments changed during export")
    encoded = json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<",r"\u003c")
    notice, table = "", ""
    if "sensor" in arms and (root/"summary.json").is_file():
        diag=read(root/"summary.json")
        group=diag["groups"]["curves"]
        large=diag["groups"]["beyond_horizontal_limit"]
        require(len(group["keys"])==24 and group["pixels"]==scores["sensor"]["groups"]["curves"]["outside"]["pixels"],"stale groups")
        for key in arms:
            require(abs(group["route_mean"]["outside"][key]-scores[key]["groups"]["curves"]["outside"]["route_mean"][key]["mae"])<1e-6, "stale summary")
        zone=group["route_mean"]["outside"]
        area=group["pooled_rgb_mae"]
        notice=(f'<p style="color:var(--sun)">扩幅与上轮对齐相比，弯道越界色差按行程等权从 {zone["aligned"]:.2f} 降至 {zone["sensor"]:.2f}。'
                f'按像素等权却从 {area["aligned"]:.2f} 升至 {area["sensor"]:.2f}。'
                f'<a href="#large">查看大转角失败原因 ↓</a></p>')
        table=(f'<section id="large"><h2>为什么平均数会给出不同方向</h2>'
               f'<p>行程等权时，每条行程的影响一样。像素等权时，缺口越大的画面影响越大。'
               f'按焦距和图幅估算，纯转动超过 {diag["large_threshold_deg"]:.2f}° 时，新方向会超出原片横向视野。'
               f'有 {large["n"]} 个弯道窗口超过这个角度。它们占全部越界像素的 {large["pixels"]/group["pixels"]*100:.1f}%。</p>'
               '<div class="scroll"><table><thead><tr><th>补充分析</th><th>窗口 / 行程</th><th>越界像素数</th>'
               '<th>上轮色差</th><th>扩幅色差</th><th>共同跟踪窗</th><th>上轮跟随误差</th><th>扩幅跟随误差</th></tr></thead><tbody>')
        for name,tag in [("全部弯道","curves"),("大转角","beyond_horizontal_limit"),("大角度左转","left_large"),("大角度右转","right_large")]:
            q=diag["groups"][tag]
            v=q["pooled_rgb_mae"]
            t=q["route_mean"]["tracking"]
            table+=(f'<tr><th>{name}</th><td>{q["n"]} / {q["n_routes"]}</td><td>{q["pixels"]:,}</td>'
                    f'<td>{v["aligned"]:.2f}</td><td>{v["sensor"]:.2f}</td><td>{q["matched"]}</td>'
                    f'<td>{t["aligned"]:.3f}°</td><td>{t["sensor"]:.3f}°</td></tr>')
        table+=('</tbody></table></div><p class="fine">来源为 <a href="summary.json">本轮同窗记录</a>。本表的色差按越界像素等权，范围 0 到 255。'
                '角度只取所有方案共同可测的窗口，按行程等权。原验收仍按上表的行程口径。右转 curve-01 末帧有车辆消失，无法连续跟踪。'
                '本表用于解释失败，不能代替独立测试。</p></section>')
    html = TEMPLATE.replace("@@NOTICE",notice).replace("@@LARGE",table).replace("@@DATA",encoded)
    if check:
        require(path.read_text(encoding="utf-8")==html,"stale report")
    else:
        with TemporaryDirectory(dir=root) as tmp:
            result = Path(tmp)/"report.html"
            result.write_text(html,encoding="utf-8")
            result.replace(path)
    print(path,len(cases),"windows,",len(pairs),"comparisons,",len(cases)*8*(len(REFS)+1+3*len(arms)),"PNG files")
    return path


TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>V3 · 弯道新视野</title>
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

#lead{margin-top:14px;padding:10px 14px;border:1px solid #305955;background:#132724;color:#e2f8f2;border-radius:7px}
#lead span{min-width:min(265px,100%);flex:1}#lead a{font-weight:bold}
#drafts{padding:12px 0 3px}#drafts>summary{color:var(--fg);font-size:17px;font-weight:650}
#footprint{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-top:10px}
#footprint.supplement{grid-template-columns:repeat(4,minmax(0,1fr))}
@media(max-width:1160px){#footprint.supplement{grid-template-columns:repeat(2,minmax(0,1fr))}}
#footprint figure{min-width:0}#footprint figcaption{display:flex;gap:8px;justify-content:space-between;flex-wrap:wrap}
#footprint figcaption span{color:var(--hint);font-size:13px}
#footprint>figure>div{overflow:hidden;position:relative;isolation:isolate;margin-top:6px}
#footprint img{display:block;width:100%;aspect-ratio:7/4}
#legendZone{display:flex;flex-wrap:wrap;gap:8px 16px;color:var(--hint);align-items:center;margin-top:10px}
#legendZone b:before{display:inline-block;content:"";vertical-align:middle;background:currentColor;border-radius:3px;width:11px;height:11px;margin:0 6px 2px 0}
#legendZone b{font-weight:500}#legendZone span{color:var(--fg)}
#cards .overlay,#footprint .overlay{position:absolute;inset:0;mix-blend-mode:screen;opacity:.66;pointer-events:none}
.picture{isolation:isolate}
#supplement{color:var(--sun);background:#271f16;padding:7px 12px;margin:6px 0;border-left:3px solid var(--sun);overflow-wrap:anywhere}
#criteria tr.extra th{color:var(--sun)}#criteria .fail{color:var(--red)}#criteria .ok{color:var(--a)}
th:first-child{position:sticky;left:0;background:var(--bg);z-index:1}
@media(max-width:680px){#footprint,#footprint.supplement{grid-template-columns:1fr}#lead{font-size:13px}}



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
 <h1>V3 弯道新视野</h1><span class="sub">FlashRender · 单前视</span></div>
 <nav><a href="fit/learning.svg">看微调曲线 ↗</a><a href="#drafts">看输入来源 ↓</a><a href="#metrics">看同窗统计 ↓</a><a href="#gates">看验收 ↓</a><a href="comparison.mp4">四栏慢放 ↗</a></nav>
</header>
<div id="lead" class="row">
  <span id="headline"></span><a href="#gates" id="verdict"></a>
</div>
<p id="supplement" hidden>补充诊断　竖向扩幅在原定三组实验后增加，沿用微调权重。竖向扩幅同时改变了上下方的输入范围和剩余缺口的平滑方式。两项作用尚未分开测量。</p>
@@NOTICE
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
 <button id="reset">复位</button><label><input id="edge" type="checkbox">标出采样来源</label><span>点击画面联动放大。方向键逐帧，空格播放。</span></div>
 <span id="camera"></span>
</div>
<div id="legendZone">
 <b style="color:#ffad45">仍缺失</b><b style="color:#bdadff">截止图补回</b><b style="color:#38e6d8">取自历史</b>
 <b id="verticalLegend" style="color:#a9e572" hidden>截止图新增上下区域</b>
 <span id="borderNumbers"></span>
</div>
<details id="drafts" open>
 <summary>查看这一帧送入 FlashRender 的源画面</summary>
 <p>源画面是模型生成前的场景草稿。比较第一和第二栏，检查历史检索改变了哪里。第二和第三栏应相同，微调发生在网络内部。</p>
 <p id="extraDraft" hidden>第四栏为补充实验。截止原片上下各多读 176 行，源图从 832 × 256 扩展到 832 × 608。绿色来自新增上下区域，紫色来自原有截止图。两者合计为截止图补回量。橙色仍无可靠观察，只能按周围颜色推断。计时包含读取扩幅缓存，未计原片预抽帧。</p>
 <div id="footprint"></div>
 <p class="fine">上方三幅结果图使用所选方案的同一张区域图。每份草稿按各自的采样来源标记。色块只用于定位，关闭后可看原图。</p>
</details>
<section id="metrics">
 <div class="row"><h2>同窗比较</h2><strong id="scope"></strong></div>
 <div id="compare"></div><div id="kpis"></div>
 <div id="chartGrid">
  <div>
   <div id="chartHead" class="row"><h3>感知距离 LPIPS ↓</h3><div id="legend" class="set"></div></div>
   <svg id="chart" viewBox="0 0 650 188" role="img" aria-label="按行程等权的未来八帧 LPIPS"></svg>
   <div class="fine">横轴为截止后的秒数。曲线越低，图像看起来越接近实拍。选择时刻可切换同步画面。LPIPS 无单位。</div>
  </div>
  <div><h3>越界色差变化最大的窗口</h3><p class="fine">按每窗有效帧的平均色差变化排序。点击查看低端和高端案例。</p><div id="samples"></div></div>
 </div>
 <div class="row"><h3>画质与转角</h3><span class="fine">箭头表示更好的方向。切换对照后会重新选取能共同跟踪的窗口。</span></div>
 <div class="scroll" id="readout"><table><thead><tr><th>方案</th><th>LPIPS ↓</th><th>SSIM ↑</th><th>PSNR（dB）↑</th><th>全图色差 ↓</th><th>越界色差 ↓</th><th>越界梯度误差 ↓</th><th>可跟踪 ↑</th><th>共同跟随误差（°）↓</th></tr></thead><tbody id="summary"></tbody></table></div>
 <p class="fine" id="counts"></p><details><summary>未能完整跟踪的窗口</summary><div id="errors"></div></details>
 <h3 style="margin-top:22px">越界区域中，哪里的画质发生了变化</h3>
 <p class="fine">按照左上方选中的方案，给两个版本划分相同区域。只统计该区有像素的帧。非常小的区域也计入，解读时请看像素数和行程数。</p>
 <div class="scroll"><table><thead><tr><th>像素来源</th><th>像素数</th><th>占越界区</th><th>有效帧</th><th>样本范围</th>
 <th class="a">方案色差 ↓</th><th class="b">对照色差 ↓</th><th>差值 ↓</th><th class="a">方案梯度误差 ↓</th><th class="b">对照梯度误差 ↓</th></tr></thead>
 <tbody id="regions"></tbody></table></div>
 <h3 style="margin-top:22px">离线推理耗时</h3>
 <div class="scroll"><table><thead><tr><th>方案</th><th>中位数（秒）↓</th><th>P95（秒）↓</th><th>少于 0.8 秒</th><th>观测与驾驶</th><th>源条件</th><th>其中检索</th><th>相机、图像与噪声</th><th>去噪</th><th>解码</th></tr></thead>
 <tbody id="stages"></tbody></table></div>
 <p class="fine">均按窗口统计。P95 表示 95% 的耗时不超过该值。阶段栏依次显示中位数和 P95，单位为秒。源条件已含检索耗时。旧记录计时边界可能不同。未测浏览器发布时间。</p>
</section>
<section id="gates">
 <h2>弯道验收</h2>
 <p>固定使用 24 个弯道窗，不随上方筛选改变。各步骤都与上轮对齐版比较，另与前一步比较。耗时单列。</p>
 <div class="scroll"><table><thead><tr><th>方案</th><th>对照</th><th>LPIPS 下降</th><th>SSIM 不降</th><th>越界色差下降</th><th>转角误差不升</th><th>保留可测窗</th><th>丢失 / 恢复</th><th>结论</th></tr></thead>
 <tbody id="criteria"></tbody></table></div>
 <p id="extraGate" class="fine" hidden>表中标黄的是新增诊断，仅用预定门槛复查。原定三组的结论仍单独保留。所有分区都沿用最初的 832 × 256 越界范围。</p>
 <p class="fine">每对方案只在双方及实拍均能连续跟踪的窗口上比较角度。若对照能跟踪的窗口有任何丢失，则该项未通过。画质统计仍计入这些窗口。</p>
</section>
@@LARGE
<footer>
 <div><h3>如何理解对照</h3><p id="explain"></p>
 <p>每窗只计 +0.1 至 +0.8 秒，跳过当前重建。先平均一窗内的帧，再平均同一行程的窗口，最后对行程等权。SSIM 衡量图像结构相似度，无单位。PSNR 用分贝表示像素还原程度。</p>
 <p>色差是 RGB 三个通道的平均绝对差，量程为 0 到 255。梯度误差衡量相邻像素 RGB 变化的绝对偏差，单位为码值每像素，量程为 0 到 510。越界区固定取原采样点超出 832 × 256 截止宽图的像素。无越界的帧不计分区误差。取自历史的像素仍计入越界区。覆盖率不能证明这些像素对应真实可见的物体。</p>
 <p>跟随误差是由画面背景移动估计的转角与驾驶请求之差的绝对值。实车转角来自融合定位。实际行驶路径可能不同于请求路径。跟踪也会受模糊、遮挡和错误纹理影响。</p></div>
 <div><h3>样本与证据</h3>
 <p>本机 comma2k19 单前视历史回放，448 × 256 像素，种子 17，共 47 窗、24 条行程。23 个常规窗与旧驾驶训练截止帧重合，24 个弯道窗与旧驾驶验证截止帧重合。结果无法代表新行程、线上服务或量产 FSD。</p>
 <p>本轮固定驾驶分支，使用第三阶段 onpolicy_epoch_5.safetensors 和 4 步采样。最终画面由 Wan 直接解码。页面只读本地无损图片。播放帧率由查看器控制。</p>
 <p id="files"></p><a href="../v3-control-20261213/report.html">上轮 V3 对照 ↗</a>
 </div>
</footer>
</main>
<script>
"use strict";
const {arms,cases,pairs,names,descriptions,gates,test} = @@DATA;
const $ = id => document.getElementById(id);
const arm = $("arm"), ref = $("ref"), group = $("group"), clip = $("clip");
const tiers = {all:"全部", curves:"弯道", original:"常规"};
const refs = ["aligned","memory","V3","I","repeat"], panels = [], ticks = [], sources=[];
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
if (test) {
  document.title = "测试副本 · "+document.title;
  $("lead").hidden=true;
}

const digits = n=>n.toLocaleString("zh-CN");
const frac = (n,d)=>d?fmt(n/d*100,2)+"%":"无越界";
const ordered = [...arms].reverse();
const extra=arms.includes("sensor");
for(const id of ["supplement","extraGate","extraDraft","verticalLegend"]) $(id).hidden=!extra;
$("footprint").classList.toggle("supplement",extra);
const cell = x=>'<td class="'+(x===true?'ok':x===false?'fail':'')+'">'+
  (x===true?'通过':x===false?'未通过':x==null?'未测':x)+'</td>';
const acceptancePairs=[["mask","aligned"],["search","aligned"],["search","mask"],["tuned","aligned"],["tuned","search"]];
if(extra) acceptancePairs.push(["sensor","tuned"],["sensor","aligned"]);
for (const [a,b] of acceptancePairs){
  const v=gates[a][b],g=v.checks;
  const fields=[names[b],g.lpips,g.ssim,g.outside,g.yaw,g.coverage,v.lost_keys.length+" / "+v.recovered_keys.length,g.passed];
  $("criteria").insertAdjacentHTML("beforeend",'<tr class="'+(a==="sensor"?"extra":"")+'"><th scope="row">'+names[a]+'</th>'+fields.map(cell).join("")+"</tr>");
}
const primaryGroup=pair("tuned","aligned").curves, main=primaryGroup.metrics, nCurves=primaryGroup.keys.length;
$("headline").textContent="原定实验 · "+nCurves+" 个弯道窗口 · 相机微调与上轮对齐相比，越界色差从 "+fmt(main.aligned.edge,2)+" 变为 "
 +fmt(main.tuned.edge,2)+"。可跟踪窗口从 "+(nCurves-main.aligned.failures.length)+" 个变为 "+(nCurves-main.tuned.failures.length)+" 个。";
$("verdict").textContent=(gates.tuned.aligned.checks.passed?"通过":"未通过")+"弯道验收 ↓";
choices(arm,arms,arms[0],v=>names[v]);
$("files").innerHTML=ordered.map(a=>'<a href="'+a+'/metrics.json">'+names[a]+' · 逐窗记录 ↗</a>').join(" ");
const shortcuts=[["① 取消边界复制","mask","aligned"],["② 引入检索","search","mask"],
                 ["③ 单看微调","tuned","search"],["原定总变化","tuned","aligned"]];
if(extra)shortcuts.push(["补充 · 扩幅前后","sensor","tuned"],["扩幅与上轮","sensor","aligned"]);
for (const [name,a,b] of shortcuts) {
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
  el.innerHTML='<div class="row"><h3></h3><span class="sub"></span></div><button class="picture"><img alt=""><img alt="" class="overlay" hidden></button><div class="metrics"></div>';
  $("cards").append(el);
  const find = selector => el.querySelector(selector);
  panels.push({title:find("h3"), caption:find("span"), picture:find("button"), metrics:find(".metrics"), edge:find(".overlay")});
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

for (const id of ordered) {
  const f=document.createElement("figure");
  f.innerHTML='<figcaption>'+names[id]+'<span></span></figcaption><div><img alt=""><img class="overlay" alt="" hidden></div>';
  $("footprint").append(f);
  sources.push({id,picture:f.querySelector("div"),caption:f.querySelector("span")});
}
function zoom() {
  const z=+$("zoom").value;
  const [x,y]=pin.map(v=>Math.max(0,Math.min(1-1/z,v-.5/z)));
  for (const p of [...panels,...sources]) {
    for (const img of p.picture.querySelectorAll("img")){
      img.style.transformOrigin="0 0";
      img.style.transform="scale("+z+") translate("+(-100*x)+"%,"+(-100*y)+"%)";
      if(img.classList.contains("overlay"))img.hidden=!$("edge").checked;
    }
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

function examples(a,b){
  const delta=scope.keys.map(key=>{
    const info=cases[key].info;
    const d=info[a].edge.map((v,i)=>({t:i+1,v:diff(v,info[b].edge[i])})).filter(x=>x.v!=null);
    return d.length ? {key,d,avg:d.reduce((s,x)=>s+x.v,0)/d.length}:null;
  }).filter(x=>x).sort((u,v)=>u.avg-v.avg);
  $("samples").replaceChildren();
  if (!delta.length){$("samples").textContent="所选范围没有越界点。";return}
  for (const row of new Set([delta[0],delta.at(-1)])){
    const frame=row.d.sort((u,v)=>row.avg<0?u.v-v.v:v.v-u.v)[0];
    const button=document.createElement("button");
    button.innerHTML='<span>'+row.key+'　'+stamp(frame.t)+'</span><b>'+signed(row.avg,2)+' ↗</b>';
    button.onclick=()=>{stop();load(row.key,frame.t);$("forms").scrollIntoView()};
    $("samples").append(button);
  }
  const n=delta.filter(x=>x.avg<0).length;
  const tip=document.createElement("p");
  tip.className="fine";
  tip.textContent=names[a]+" 在 "+n+" / "+delta.length+" 个有越界的窗口中，平均越界色差更低。";
  $("samples").append(tip);
}
function renderSummary() {
  const a=arm.value,b=ref.value,m=scope.metrics, order=[...new Set([a,b,...ordered,...refs])];
  $("scope").textContent=tiers[group.value]+" · "+count(scope.total)+" · "+scope.keys.length*8+" 个时刻";
  $("compare").innerHTML='<b class="a">'+names[a]+'</b> 减 <b class="b">'+names[b]+'</b>，绿色表示改善，橙色表示退化。';
  $("kpis").innerHTML=[["lp","LPIPS ↓","",4],["ss","SSIM ↑","",4],["edge","越界色差 ↓","",2],
                       ["track","跟随误差 ↓","°",3],["median","单窗中位数 ↓"," 秒",3]].map(([k,title,u,d])=>{
    const v=diff(m[a][k],m[b][k]);
    const better=k==="ss"?v>0:v<0;
    return '<div>'+title+'<b class="'+(v==null || v===0?'':better?'better':'worse')+'">'+
      (v==null&&k==="median"?"不适用":signed(v,d)+(v==null?"":u))+'</b></div>';
  }).join("");

  $("summary").innerHTML=order.map(id=>{
    const v=m[id], tracked=(scope.keys.length-v.failures.length)+" / "+scope.keys.length;
    const cols=[fmt(v.lp,4),fmt(v.ss,4),fmt(v.psnr,2),fmt(v.mae,2),fmt(v.edge,2),fmt(v.grad,2),
                tracked,id===a||id===b?fmt(v.track):"—"];
    return '<tr><th scope="row" class="'+(id===a?'a':id===b?'b':'')+'">'+names[id]+'</th>'+cols.map(cell).join("")+"</tr>";
  }).join("");
  $("counts").textContent="所选两项共同跟踪有效 "+count(scope.track)+"。越界统计覆盖 "+count(scope.edge)
      +" · "+scope.edgeFrames+" 帧。"+names[a]+" 从历史取回 "+digits(scope.found)+" / "+digits(scope.px)+" 个越界像素（"+frac(scope.found,scope.px)+"）。";
  if(a==="sensor"){
    $("counts").textContent+=" 截止图补回 "+digits(scope.regions.current.px)+" 个像素，其中上下新增 "+digits(scope.vertical)+" 个。";
  }
  $("regions").innerHTML=[["current",a==="sensor"?"截止图含上下扩幅":"截止宽图"],["retrieved","前三帧历史"],["void","仍缺失"]].map(([k,label])=>{
    const q=scope.regions[k],m1=q.scores[a],m2=q.scores[b];
    const fields=[digits(q.px),frac(q.px,scope.px),q.frames,count(q.n),fmt(m1?.mae,2),fmt(m2?.mae,2),
                  signed(diff(m1?.mae,m2?.mae),2),fmt(m1?.grad_mae,2),fmt(m2?.grad_mae,2)];
    return '<tr><th scope="row">'+label+'</th>'+fields.map(cell).join("")+"</tr>";
  }).join("");
  $("stages").innerHTML=order.filter(id=>id!=="repeat").map(id=>{
    const v=m[id];
    const fields=[fmt(v.median),fmt(v.p95),v.under+" / "+scope.keys.length,
        ...["observation_uve_drive","source","lookup","camera_clip_noise","flashrender","wan_decode"]
         .map(k=>k==="lookup"&&!["search","tuned","sensor"].includes(id)?"—":v.stages[k]==null?"未测":fmt(v.stages[k])+" / "+fmt(v.p95_stages[k]))];
    return '<tr><th scope="row">'+names[id]+'</th>'+fields.map(cell).join("")+"</tr>";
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

  $("status").textContent="同步读取画面…";
  $("borderNumbers").textContent="";$("camera").textContent="";
  $("cards").style.visibility=$("footprint").style.visibility="hidden";
  try{
    const namesToLoad=[...ids,...ordered.map(a=>"draft-"+a),...ordered.map(a=>"zone-"+a)];
    const images=await Promise.all(namesToLoad.map(a=>decode(key,a,i)));
    if(ticket!==n)return;
    const j=i-1, outside=c.outside[j];
    function show(p,img,scheme,label) {
      const overlay=images[ids.length+ordered.length+ordered.indexOf(scheme)].cloneNode();
      overlay.className="overlay";overlay.alt="";overlay.hidden=true;
      img.alt=key+" "+stamp(i)+" "+label;
      img.dataset.frame=overlay.dataset.frame=key+"-"+i;
      p.picture.replaceChildren(img,overlay);
    }
    panels.forEach((p,k)=>{
      const id=ids[k],info=c.info[id],label=names[id]||"实拍参考";
      show(p,images[k],arm.value,label);
      p.picture.setAttribute("aria-label",label+"联动放大");
      p.title.textContent=label;
      if(id==="real"){
        p.caption.textContent="实车 "+angle(c.recorded[j]);
        p.metrics.innerHTML=stat("实拍原帧",c.ids[j])+stat("截止速度",fmt(c.speed,1)+" m/s")+stat("跟踪",angle(c.real?.[j]));
      }else{
        const f=info.frames[j];
        p.caption.textContent="跟踪 "+angle(info.angles?.[j]);
        p.metrics.innerHTML=stat("LPIPS",fmt(f.lpips,4))+stat("SSIM",fmt(f.ssim,4))+stat("越界色差",fmt(info.edge[j],2));
      }
    });

    sources.forEach((p,k)=>{
      show(p,images[ids.length+k],p.id,names[p.id]+"源画面");
      const h=c.retrieved[p.id][j],d=c.current[p.id][j];
      p.caption.textContent=outside?"历史 "+digits(h)+" · 截止 "+digits(d)+" · 仍缺 "+digits(outside-h-d)+" 像素":"无越界";
    });
    zoom();
    $("camera").textContent=c.route;
    $("borderNumbers").textContent="越界 "+digits(outside)+" 像素，占全图 "+frac(outside,448*256)
      +"。"+(outside?names[arm.value]+" · 历史补回 "+frac(c.retrieved[arm.value][j],outside)
      +" · 截止图补回 "+frac(c.current[arm.value][j],outside)
      +(arm.value==="sensor"?"（含上下新增 "+digits(c.vertical[j])+" 像素）":"")
      +" · 仍缺 "+frac(outside-c.retrieved[arm.value][j]-c.current[arm.value][j],outside)+"。":"");
    $("cards").style.visibility=$("footprint").style.visibility="visible";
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
  const a=q.get("arm")||arms[0], b=q.get("ref")||"aligned";
  select(a,b,q.get("group")||"curves",q.get("case")||"curve-01",Number.isInteger(i)&&i>=1&&i<=8?i:8);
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

</script></body></html>
"""


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    build(check=parser.parse_args().check)
