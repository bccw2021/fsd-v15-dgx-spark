"""Build a portable file:// report backed by exact sampled RGB and measured traces."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from statistics import median
import numpy as np

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
from quality import cv2, sha, VARIANTS
from make_video import LABELS

CASES = {"day-pan_left": "白天 · 左摇", "night-pan_right": "夜间 · 右摇",
         "day-orbit_left": "白天 · 左环绕", "night-orbit_right": "夜间 · 右环绕"}
AXES = {"warp": "对齐误差", "motion": "运动幅度", "coverage": "有效覆盖",
        "geometry": "跟踪形变", "new": "新区域误差"}
SEP = (",", ":")
FEATURES = ["common_warp_mae", "baseline_common_warp_mae", "motion_px", "coverage",
            "common_new_warp_mae", "baseline_common_new_warp_mae", "lk_nonrigid_px",
            "grid", "gradient", "lk_yaw_deg", "requested_yaw_deg", "new_fraction",
            "edge_warp_mae", "new_grid", "new_gradient"]


def read(p):
    return json.loads(p.read_text())


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def require(cond, text):
    if not cond:
        raise ValueError(text)


def gate(v, ref):
    """Every prerequisite needs 60 valid pairs, including the reference."""
    def check(x, k, y, other, func):
        if min(x["valid"][k], y["valid"][other]) != 60:
            return None
        a, b = x["summary"][k], y["summary"][other]
        return bool(func(a, b)) if a is not None and b is not None else None
    le = lambda a,b: a <= b
    tests = {
        "warp": check(v,"common_warp_mae",v,"baseline_common_warp_mae",le),
        "motion": check(v,"motion_px",ref,"motion_px",lambda a,b: b>0 and a>=.9*b),
        "coverage": check(v,"coverage",ref,"coverage",lambda a,b: a>=b-.02),
        "geometry": check(v,"lk_nonrigid_px",ref,"lk_nonrigid_px",le),
        "new": check(v,"common_new_warp_mae",v,"baseline_common_new_warp_mae",le),
    }
    return {"tests":tests,"pass":all(x is True for x in tests.values())}


def sprite(args):
    root, key, name, q, is_check = args
    folder = root/key/name
    rel = Path("report-assets")/(key+"-"+name+".png")
    target = root/rel
    value = read(folder/"result.json")
    files = q["sha256"]
    for f, checksum in files.items():
        require(sha(folder/f)==checksum, f"Stale score for {folder/f}")
    rgb = np.load(folder/"rgb.npy", mmap_mode="r", allow_pickle=False)
    require(rgb.shape==(61,256,448,3) and rgb.dtype==np.uint8 and digest(rgb)==value["rgb_sha"], folder)
    poses = np.load(folder/"poses.npy", allow_pickle=False)
    require(digest(poses)==value["pose_sha"], folder)
    dense = name in ("dense","all")
    n = 121 if dense else 61
    idx = np.arange(0,n,2 if dense else 1)
    require(np.array_equal(idx,value["indices"]) and value["frames"]==61 and value["fps"]==10
            and value["internal"]==n and value["first_last_s"]==6 and value["history"]==16, folder)
    require(np.array_equal(np.load(folder/"internal_poses.npy")[idx],poses), folder)
    if dense:
        internal = np.load(folder/"internal.npy",mmap_mode="r",allow_pickle=False)
        require(len(internal)==121 and digest(internal)==value["internal_sha"] and
                np.array_equal(internal[::2],rgb), "Not a global 121 to 61 selection")
    if not is_check:
        tiles = np.zeros((8,256,8,448,3),np.uint8)
        for j, im in enumerate(rgb):
            tiles[j//8,:,j%8,:,:] = im[...,::-1]
        tmp = target.with_suffix(".tmp.png")
        require(cv2.imwrite(str(tmp),tiles.reshape(2048,3584,3),[cv2.IMWRITE_PNG_COMPRESSION,2]),target)
        tmp.replace(target)
    raster = cv2.imread(str(target),cv2.IMREAD_COLOR)
    require(raster is not None and raster.shape==(2048,3584,3),target)
    tiles = raster.reshape(8,256,8,448,3)
    for j, im in enumerate(rgb):
        require(np.array_equal(tiles[j//8,:,j%8,:,::-1],im),f"Wrong pixels in {target} at {j}")
    return str(rel),sha(target)


def snapshot_online(root):
    out = []
    for p in sorted((root/"jobs").glob("*/request.json")):
        req = read(p)
        for i, item in enumerate(req["items"]):
            # Only include the three public samples; never include uploaded file names or paths.
            if item["source"] not in ("day","night","nusc","nuscenes"):
                continue
            d = p.parent/str(i)
            if not (d/"published.json").is_file() or not (d/"generated.json").is_file():
                continue
            gen, pub = read(d/"generated.json"), read(d/"published.json")
            if gen["info"].get("synthetic") or pub["frames"]!=61:
                continue
            out.append(dict(source=item["source"], trajectory=req["trajectory"], mode=req["mode"],
                            queue=gen["start"]-req["created"], inference=gen["inference_s"],
                            encode=pub["encode_s"], total=pub["at"]-req["created"],
                            request=sha(p),generated=sha(d/"generated.json"),published=sha(d/"published.json")))
    return out


def load_experiment(root, partial, check, online):
    q = read(root/"quality.json")
    videos = read(root/"videos.json")
    env = read(root/"environment.json")
    warm = read(root/"warmup/result.json")
    complete = read(root/"complete.json") if not partial else {}
    require(q["source"]==sha(CODE/"quality.py") and videos["source"]==sha(CODE/"make_video.py"),"Evaluation scripts changed")
    require(warm["reference"]["equal"],"Upstream sampler did not match")
    for line in (root/"PLAN.sha256").read_text().splitlines():
        sig, rel = line.split(maxsplit=1)
        require(sha(root/rel)==sig, f"Changed plan or input {rel}")
    cases = {k:v for k,v in CASES.items() if k in q["cases"] and set(q["cases"][k])==set(VARIANTS)}
    require(cases and (partial or cases==CASES), "Missing complete sample. Use --partial for a labeled draft.")
    sources = {f:sha(root/f) for f in ("PLAN.md","PLAN.sha256","quality.json","videos.json","environment.json","warmup/result.json")}
    if not partial:
        sources["complete.json"] = sha(root/"complete.json")
    inputs = {k:read(root/f"inputs/{k}.json") for k in ("day","night")}
    results, tasks = {}, []
    for key in cases:
        src, path = key.split("-")
        case = q["cases"][key]
        ref = read(root/key/"original"/"result.json")
        K = np.load(root/key/"original/K.npy")
        require(ref["input_sha"]==inputs[src]["history_sha256"], "Incorrect historical images")
        records = {}
        for name in VARIANTS:
            folder = root/key/name
            file = folder/"result.json"
            sig = sha(file)
            if not partial:
                require(sig==complete[key][name], f"Broken run identity {file}")
            sources[str(file.relative_to(root))] = sig
            r = read(file)
            t, details = r["trace"], r["detail"]
            require((r["mode"],r["source"],r["trajectory"],r["seed"])==(name,src,path,17),file)
            require((t["chunk"],t["steps"],t["delay"],t["cfg"])==(2,2,1,1.),file)
            require(all(r[k]==ref[k] for k in ("input_sha","feature_sha","start_sha","pose_sha","shared_noise_sha")),file)
            require(np.array_equal(K,np.load(folder/"K.npy")),file)
            require(details["internal_frames"]==r["internal"] and details["target_frames"]==r["internal"]-1,file)
            require(t["clean"]==(name in ("cache","all")) and t["correction"]==(name in ("velocity","all")),file)
            require(all(c["t"]==0 for c in t["commits"]),file)
            if t["clean"]:
                require(t["inactive_nonzero_t"]==0 and len(t["commits"])==(8 if r["internal"]==61 else 16),file)
            entry = case[name]
            require([a["i"] for a in entry["rows"]]==list(range(1,61)),file)
            rec = {k:entry[k] for k in ("summary","valid")}
            rec["rows"] = [{k:r0[k] for k in FEATURES} for r0 in entry["rows"]]
            rec.update(times=r["seconds"], peak=r["peak_GiB"], internal=r["internal"],
                       stale=t["inactive_nonzero_t"], commits=len(t["commits"]), calls=t["forwards"],
                       corrected=sum(len(m["corrected"]) for m in t["rounds"]),
                       gate=gate(entry,case["original"]) if name!="original" else None)
            records[name] = rec
            tasks.append((root,key,name,entry,check))
        for video in [key+"/compare.mp4",*[key+"/"+a+"/video.mp4" for a in VARIANTS]]:
            rec = videos["videos"][video]
            require(rec["sha256"]==sha(root/video) and rec["probe"]["nb_read_frames"]=="61"
                    and rec["probe"]["r_frame_rate"]=="10/1",video)
            require(all(sig==case[a]["sha256"]["rgb.npy"] for a,sig in rec["inputs"].items()),video)
        results[key] = dict(label=cases[key], source=src, trajectory=path,
                            fx=float(K[0,0]), methods=records)
    if not check:
        (root/"report-assets").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        sprites = dict(pool.map(sprite,tasks))
    agg = {}
    for arm in VARIANTS:
        rows = [a["methods"][arm] for a in results.values()]
        rates = ["input_depth_start","conditioning","sampler","wan","select_and_save","compute","total"]
        agg[arm] = dict(times={k:median(r["times"][k] for r in rows) for k in rates},
                        peak=max(r["peak"] for r in rows),
                        passed=sum(r["gate"]["pass"] for r in rows if r["gate"]) if arm!="original" else None)
    return dict(cases=results, labels=LABELS, axes=AXES, aggregate=agg, assets=sprites, sources=sources,
                sample={k:{z:x[z] for z in ("key","anchor","day","route","dataset")} for k,x in inputs.items()},
                method=q["method"], environment=env["environment"], load=env["load_s"], warm=warm["seconds"]["total"],
                verified=warm["reference"], partial=partial, online=online,
                gate_passed=not partial and agg["all"]["passed"]==len(CASES))


def supplement(root):
    """Keep diagnostics out of the five pre-registered experiment arms."""
    path = root / "scope" / "scores.json"
    if not path.exists():
        return ""
    results = read(path)
    rows = []
    for key, title in CASES.items():
        pair = results[key]
        folder = path.parent / key
        require(pair["video_sha"] == sha(folder / "pair.mp4"), key)
        require(pair["sources"] == [sha(root/key/"cache/result.json"),
                                    sha(folder/"scope"/"result.json")], key)
        before, after = pair["cache"], pair["scope"]
        state = gate(after, before)
        require(state == pair["acceptance"], key)
        values = after["summary"]
        def delta(k):
            return f'{before["summary"][k]:.2f} → {values[k]:.2f}'
        def matched(k):
            n = after["valid"][k]
            if not n:
                return "未测"
            return f'{values["baseline_"+k]:.2f} → {values[k]:.2f}（{n} 对）'
        verdict = "通过" if state["pass"] else ("缺测" if None in state["tests"].values() else "未通过")
        rows.append(f'<tr><td><a href="scope/{key}/pair.mp4">{title} ↗</a></td>'
                    f'<td>{matched("common_warp_mae")}</td><td>{matched("common_new_warp_mae")}</td>'
                    f'<td>{delta("motion_px")}</td><td>{delta("lk_nonrigid_px")}</td>'
                    f'<td>{delta("grid")}</td><td>{verdict}</td></tr>')
    return """<section id="diagnosis"><div class="section-no">07　事后诊断 · 不计入五组验收</div>
    <h2>旧的八帧转头修正能否适应长镜头</h2>
    <p>左侧为干净缓存。右侧停用旧转头分支的额外修正，同时只在原画幅外的方向读入历史细节。两边保留原相机射线、跨帧细节网络和相同噪声。点击场景名可播放左右对比视频。</p>
    <div class="scroll"><table><thead><tr><th>案例和视频</th><th>对齐误差 · 色阶</th><th>新区域误差 · 色阶</th>
    <th>位移 · 像素/帧</th><th>形变 · 像素</th><th>周期纹理 · 色阶</th><th>对照结果</th></tr></thead>
    <tbody>""" + "".join(rows) + """</tbody></table></div>
    <p class="caption">表 6　使用双方共同有效区域。每案 60 对相邻帧，统计方法与表 2 一致。白天左摇第一对的新区域无共同有效像素。夜间右环绕的形变增大。两项改动一起生效，不能单独归因。</p>
    <a href="scope/contact.png"><img style="width:100%;display:block" loading="lazy" src="scope/contact.png" alt="四个补充实验的第 4、20、40 和 60 帧"></a>
    <p class="caption">图　从上到下与表 6 同序。从左到右为第 4、20、40 和 60 帧。注意车灯和道路轮廓在后半段逐渐消失。画面变平滑也能降低对齐误差。</p>
    <div class="tags"><a href="SCOPE.md">诊断约定</a><a href="scope/scores.json">逐帧记录</a><a href="probe/review.png">前八帧排查图</a></div></section>"""


def browser(root):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        page = b.new_page(viewport={"width":1440,"height":980})
        errors = []
        page.on("pageerror",lambda e: errors.append(str(e)))
        page.on("requestfailed",lambda req: errors.append(req.url))
        page.goto((root/"report.html").resolve().as_uri())
        page.wait_for_function("window.shotReady === true",polling=100)
        for button in page.locator("#cases button").all():
            button.click()
            for name in VARIANTS[1:]:
                page.select_option("#arm",name)
                page.wait_for_function("window.shotReady === true",polling=100)
                page.locator("#time").press("End")
                require(page.locator("#time").input_value()=="60","Incorrect last frame")
                page.click("#prev")
                require(page.locator("#time").input_value()=="59","Incorrect previous frame")
                page.locator("#time").press("Home")
                require(page.locator("#time").input_value()=="0","Incorrect first frame")
                page.click("#next")
                require(page.locator("#time").input_value()=="1","Incorrect next frame")
                require(page.locator("#quality tr").count()==5,"Incorrect number of rows")
        page.click("#play"); page.wait_for_function("Number(document.querySelector('#time').value)>1",polling=100); page.click("#play")
        page.click("#zoom");page.click("#zoom")
        if (root/"scope"/"scores.json").exists():
            require(page.locator("#diagnosis tbody a").count()==4, "Diagnostic clips missing")
            page.locator("#diagnosis img").scroll_into_view_if_needed()
            page.wait_for_function("document.querySelector('#diagnosis img').naturalWidth===1792")
        for w in (1440,390):
            page.set_viewport_size(dict(width=w,height=900))
            require(page.evaluate("document.documentElement.scrollWidth<=innerWidth"),"Horizontal page overflow")
            require(page.locator("#plots path.line").count()>=4, "Missing curve")
        require(not errors,errors)
        print("Chromium",b.version,"desktop and phone, all case and method switches, frame 0/1/59/60, playback and zoom passed")
        b.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("--partial",action="store_true",help="show only fully completed cases with a draft warning")
    ap.add_argument("--check",action="store_true")
    ap.add_argument("--browser",action="store_true")
    ap.add_argument("--online-root",type=Path)
    args = ap.parse_args()
    data_path = args.root/"report-data.json"
    online = snapshot_online(args.online_root) if args.online_root else (read(data_path)["online"] if args.check else [])
    data = load_experiment(args.root,args.partial,args.check,online)
    payload = json.dumps(data,ensure_ascii=False,allow_nan=False,separators=SEP)
    embedded = {k:v for k,v in data.items() if k not in ("assets","sources","method")}
    html = (CODE/"report-template.html").read_text().replace("__DATA__",json.dumps(embedded,ensure_ascii=False,allow_nan=False,separators=SEP).replace("<","\\u003c"))
    html = html.replace("<footer>", supplement(args.root) + "<footer>", 1)
    for f,buffer in ((data_path,payload+"\n"),(args.root/"report.html",html)):
        if args.check:
            require(f.read_text()==buffer,f)
        else:
            tmp = f.with_suffix(f.suffix+".tmp")
            tmp.write_text(buffer)
            tmp.replace(f)
    print(len(data["cases"]), "cases,", len(data["assets"])*61, "lossless images, all gates passed:",data["gate_passed"],flush=True)
    if args.browser:
        browser(args.root)


if __name__=="__main__":
    main()
