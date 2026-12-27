"""Export the common seven-window FlashRender study, without a server or model.
python3 -B -m V3.official.viewer CANDIDATE [--check]
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw
from V3.evaluate import FROZEN, JOINT, ROOT, pixels, read, require, sha
from V3.viewer import digest, png
from V3.occlusion.media import AMBER, DIM, MINT, WHITE, write

RUN = ROOT/"runs/v3-official-20261214"
V3 = ROOT/"runs/v3-reentry-20261214/anchor"
TARGET = RUN/"viewer"
TEMPLATE = Path(__file__).with_suffix(".tpl")
BASE = "#0a161d"
BLUE = "#9ec8ff"
COLORS = dict(reference=WHITE, observed=AMBER, causal=MINT, source=BLUE)
ARMS = {
    # Type, compact label, description.
    "truth": ("reference", "未来实拍", "原录像中央视角，用于核对结果。"),
    "source": ("observed", "偏转源视频", "用同一段未来实拍，反向偏转 0° 至 8°。它和中央视角的坐标不同。"),
    "real": ("observed", "官方同视角", "模型看到每个目标时刻的实拍。检查重建损失。"),
    "retake": ("observed", "官方换视角", "模型看到偏转源视频。任务是转回中央视角。"),
    "high": ("observed", "官方高清换视角", "在 832 × 480 生成，再缩至 448 × 256 评分。源帧取自同一时刻的原录像。"),
    "adapted": ("observed", "换视角加适配器", "沿用偏转实拍。把官方相机模块换成 V3 微调的模块。"),
    "proposal": ("source", "V3 预测草稿", "只用已观察的信息，按预测轨迹准备目标画面的初稿。"),
    "still": ("causal", "官方读静帧", "重复截止帧作为源视频，用来检查缺少运动线索的影响。"),
    "draft": ("causal", "官方读草稿", "官方模型直接读 V3 保存的 448 × 256 原始草稿。"),
    "native": ("causal", "官方高清读草稿", "把同一份原始草稿放大到 832 × 480 再处理。按 448 × 256 比较。"),
    "camera": ("causal", "读草稿加适配器", "官方模型读取草稿，接入 V3 的相机模块。"),
    "anchor": ("causal", "V3 原版", "使用车辆轨迹和背景特征。生成和解码前的融合都使用 UVE 修正后的草稿特征。"),
}
ORDER = ('curve-05','curve-07','curve-01','curve-03','curve-09','curve-04','curve-06')
# Horizontal centres for each 224-pixel inset. Use the identical rectangle for all outputs.
CENTER = {"curve-05":235, "curve-07":336, "curve-01":336, "curve-03":150,
          "curve-04":112, "curve-06":112, "curve-09":336}
VARIANTS={
    "bypass": ("仅撤去噪前修正", "诊断组。保留 V3 的深度、驾驶、相机适配与解码前融合。让去噪器直接读未经视觉修正的草稿编码。"),
    "clean": ("原始草稿特征", "保留生成分支。解码前用原始草稿的特征提供外观参照。"),
    "fidelity": ("草稿特征加权", "在有画面来源、车辆覆盖小的位置，加大原始草稿特征的作用。"),
    "detail": ("局部细节", "在原始与 UVE 修正后草稿的局部细节一致处，用原始草稿补充细节。"),
    "prior": ("背景加权", "对有来源且少受车辆影响的区域，增加 UVE 修正后草稿的作用。"),
    "rim": ("边缘细节", "在宽画面或历史检索有来源的区域，混合原始与 UVE 修正后的草稿特征。"),
    "early": ("前四帧加权", "在对应前四帧的特征里增加 UVE 修正后草稿对背景的作用。"),
    "late": ("后四帧加权", "在对应后四帧的特征里增加 UVE 修正后草稿对背景的作用。"),
    "steady": ("按一致性加权", "根据 UVE 修正后草稿与生成结果的局部一致性，调整后四帧的背景。"),
    "support": ("按深度加权", "根据深度置信度，限制 UVE 修正后草稿对后四帧背景的影响。"),
    "consensus": ("按融合比例加权", "在后四帧中，优先调整原融合比例接近一半的区域。适当增加 UVE 修正后草稿的作用。"),
    "returning": ("后四帧补外观", "在后四帧有宽画面或历史检索支持的位置，用原始草稿补充 UVE 修正后草稿的外观。"),
}


def info(candidate, names):
    rows = dict(ARMS)
    for code,(label,description) in VARIANTS.items():
        rows[code]=("causal",label,description)
    note=VARIANTS.get(candidate,("", "使用与原版相同的驾驶请求。仅提供截至预测时刻的信息。"))[1]
    rows[candidate] = ("causal", "V3 候选", note)
    require(set(names) <= rows.keys(), "unlabelled mode")
    return {name:dict(kind=k, label=l, note=n) for name, (k,l,n) in rows.items() if name in names}


def scores(root, arms):
    result = {}
    for arm in arms:
        p = root/arm/"score7.json"
        report = read(p)
        require(report["arm"]==arm and report["noncausal"]==(arm in ("real","retake","high","adapted")),
                f"mislabelled source {p}")
        windows = {w["key"]: w for w in report["windows"]}
        require(len(report["windows"]) == 7 and windows.keys() == set(ORDER), f"wrong cohort {p}")
        result[arm] = dict(sha=sha(p), windows=windows, groups=report['groups'])
    return result


def panel(record, truth, clip):
    frames = []
    require(len(record["vehicle"]) == len(record["images"]["frames"]) == 8, "frame count")
    for t in range(8):
        im = record["images"]["frames"][t]
        car = record["vehicle"][t]
        mae = float(np.abs(clip[t+1].astype(np.float64)-truth[t+1]).mean())
        require(abs(im["mae"]-mae)<1e-5 and 0<=car["matched"]<=min(car["real"],car["predicted"]),
                "per-frame RGB or vehicle mismatch")
        frames.append(dict(mae=mae, ssim=im["ssim"], lpips=im["lpips"], psnr=im["psnr_db"],
                           matched=car["matched"], real=car["real"], predicted=car["predicted"]))
    return frames


def export(folder, root, anchor, ref, case, options, check):
    key = case["key"]
    obs = root/"observed"/key
    meta = read(obs/"record.json")
    old = read(anchor/key/"result.json")
    target = pixels(JOINT/"truth"/(key+".npy"))
    expect = digest(target)
    require(expect == ref["truth_sha256"] == case["truth_sha256"] == meta["rgb_sha256"]["real"]
            and meta["target_pixels"] == 448*256 and meta["noncausal"] is True, "misaligned reference")
    schedule = meta["frames"]
    dt = (np.array(meta["times_s"]) - meta["times_s"][0])*1000.
    require(schedule==ref["raw_frame_indices"]==[case["cutoff"]+2*i for i in range(9)] and
            ref['route']==meta['route']==case['route'] and case["request_deg"]==meta["request_yaw_deg"]
            and np.max(np.abs(dt-np.arange(9)*100))<25 and np.allclose(
                meta["source_yaw_right_deg"], -np.sign(case["request_deg"][-1])*np.arange(9)),
            "changed timestamps, reference or camera")
    out = folder/"frames"/key
    require(not out.is_symlink(), "linked frame folder")
    if not check:
        out.mkdir(exist_ok=True)
    fields = {}
    clips = dict(truth=target, source=pixels(obs/"retake.npy"), proposal=pixels(anchor/key/"draft.npy"))
    require(digest(clips["source"]) == meta["rgb_sha256"]["retake"]
            and digest(clips["proposal"]) == old["draft_sha256"]
            and np.array_equal(target[0], clips['proposal'][0])
            and np.array_equal(target[0], clips['source'][0]), f"changed source frame {key}")
    for arm, packet in options.items():
        source=(anchor if arm=="anchor" else root/arm)/key
        clip = pixels(source/"rgb.npy")
        row = packet["windows"][key]
        require(row['request_deg']==case['request_deg'] and row['result_sha256']==sha(source/'result.json'),
                f"changed requests {arm}/{key}")
        require((row["route"],row["cutoff"],row["truth_sha256"],row["rgb_sha256"]) ==
                (case["route"],case["cutoff"],expect,digest(clip)), f"unpaired {arm}/{key}")
        if arm in ("draft", "native"):
            require(read(source/"result.json")["source_rgb_sha256"]==old["draft_sha256"],
                    f"wrong RGB draft {arm}/{key}")
        if arm=="bypass":
            metadata=root/"diagnostics"/arm/key/"result.json"
            item=read(source/"result.json")
            require(item["diagnostic_sha"]==sha(metadata) and read(metadata)["draft_sha256"]==old["draft_sha256"]
                    and item["denoiser_source"]==old["trace"]["shared"]["source_initial_sha"]
                    and item["readout_source"]==old["trace"]["source_sha256"],"unmatched ablation")
        elif arm in VARIANTS:
            metadata = root/"frozen"/arm/key/"result.json"
            require(read(source/"result.json")["frozen_sha"]==sha(metadata)
                    and read(metadata)["draft_sha256"]==old["draft_sha256"],
                    f"wrong V3 draft {arm}/{key}")
        clips[arm]=clip
        fields[arm]=panel(row, target, clip)
    for i in range(8):
        require(len({arm[i]["real"] for arm in fields.values()}) == 1, "changed truth detection count")
    for name,clip in clips.items():
        for i in range(1,9):
            png(out/f"{name}-{i}.png", clip[i], check)
    return dict(cutoff=case["cutoff"], route=case["route"], target=schedule[1:], dt=dt[1:].round(3).tolist(),
                recorded=ref['recorded']['yaw_right_deg'], request=case["request_deg"],
                source=meta["source_yaw_right_deg"][1:], overlap=[v/(448*256) for v in meta["overlap_pixels"][1:]],
                centers=[CENTER[key],130], metrics=fields, hashes={k:digest(v) for k,v in clips.items()})


def register(root, data):
    """Attach independent, single-instant measurements for the real-source rig only."""
    receipts={}
    for arm in ('control','retake','high'):
        file=root/'texture'/(arm+'.json')
        report=read(file)
        require(report['arm']==arm and report['clips'].keys()==set(ORDER), "retake cohort changed")
        receipts[arm]=sha(file)
        for key,clip in report['clips'].items():
            case=data['cases'][key]
            require(clip['record_sha256']==sha(root/'observed'/key/'record.json'), "retake source changed")
            if arm!='control':
                require(clip['rgb_sha256']==case['hashes'][arm], "retake output changed")
            fit=[r for r in clip['alignment'] if r['from_image']=='source']
            require([r['frame'] for r in fit]==case['target'] and
                    all(v==-m['expected_deg'] for v,m in zip(case['source'],fit,strict=True)),
                    "wrong same-instant angle")
            case.setdefault('alignment',{})['truth' if arm=='control' else arm]=[
                dict(angle=x['yaw_deg'],points=x['inliers']) for x in fit]
    data['angle_sha']=receipts


def retake_sheet(folder,data,root):
    """Mark only reproducible coordinates, outside the image. No generated landmarks."""
    canvas=Image.new('RGB',(1440,1250), BASE)
    key='curve-05'
    case=data['cases'][key]
    write(canvas,30,40,"看起来清楚，镜头就转对了吗？",32,WHITE,bold=True)
    write(canvas,1410,40,f"{key}    /    原帧 {case['target'][-1]}    /    +0.8 秒",22,right=True)
    write(canvas,30,90,"同一时刻，源画面相对中央视角向左偏了 8°。要回到中央，镜头需向右转 8°。看白车更靠近哪个三角。",21)
    # Use the prior manual estimate for C. The source marker follows the exact rotation.
    old=read(ROOT/'runs/v3-occlusion-20261214/evidence/daylight.json')['cases'][key]['late'][-1]
    require(old['t_ds']==8,'reference outline changed')
    l,t,r,b=next(v['box'] for v in old['boxes'] if v['track']=='C')
    target=(l+r)*.5
    k=read(root/'observed'/key/'record.json')['real_K']
    fx,cx=k[0][0],k[0][2]
    shifted=cx+fx*np.tan(np.arctan((target-cx)/fx)-np.deg2rad(case['source'][-1]))
    require(0<=target<shifted<447,'incorrect marker projection')
    draw=ImageDraw.Draw(canvas)
    labels=['偏转源视频','目标中央实拍','官方换视角  ·  448 × 256','官方换视角  ·  832 × 480']
    for j,arm in enumerate(('source','truth','retake','high')):
        x,y=30+702*(j%2),147+472*(j//2)
        write(canvas,x,y,labels[j],22,WHITE,bold=True)
        if arm=='source':
            note='源画面作为测角起点'
        else:
            row=case['alignment'][arm][-1]
            v=row['angle']
            note=('未测' if v is None else f"{'右' if v>=0 else '左'}转 {abs(v):.3f}°")+f"   ·   {row['points']} 点"
        write(canvas,x+672,y,note,19,DIM,right=True)
        view=cropped(folder,key,arm,8,(0,0,448,256)).resize((672,384),Image.Resampling.NEAREST)
        canvas.paste(view,(x,y+32))
        for centre,color in ((target,MINT),(shifted,AMBER)):
            m=x+round((centre+.5)*1.5-.5)
            draw.polygon([(m-7,y+17),(m+7,y+17),(m,y+29)],fill=color)
            draw.polygon([(m-7,y+431),(m+7,y+431),(m,y+419)],fill=color)
    write(canvas,30,1083,f"▼ 中央实拍白车中心  x ≈ {target:.1f} 像素",21,MINT,bold=True)
    write(canvas,455,1083,f"▼ 同一点投到源画面  x ≈ {shifted:.1f} 像素",21,AMBER,bold=True)
    write(canvas,30,1126,"三角位置按 448 像素宽度标注。青色取自实拍目视框，橙色按相机旋转计算。未在生成图上手动选点。",20)
    write(canvas,30,1166,"角度从源画面与各图的匹配点估计，测量整幅图的转动。可靠点不足或分布过窄时记为未测。",20)
    write(canvas,30,1208,"来源    comma2k19 单前视开发录像   ·   1 窗 1 帧   ·   统一按 448 × 256 核对，展示放大 1.5 倍   ·   使用未来实拍，仅诊断换视角。",19)
    return canvas


def cropped(folder, key, arm, t, rect, scale=1):
    with Image.open(folder/"frames"/key/f"{arm}-{t}.png") as im:
        tile = im.crop(rect)
        return tile.resize((tile.width*scale,tile.height*scale), Image.Resampling.NEAREST)


def caption(data, arm, key, i):
    m = data['cases'][key]['metrics']
    if arm == 'truth':
        return f"实拍检测 {m['anchor'][i]['real']} 框"
    if arm == 'source':
        return f"源视频偏转 {abs(data['cases'][key]['source'][i]):.0f}°"
    r = m[arm][i]
    n = r['real']
    return f"匹配 {r['matched']} / {n} 框" if n else f"检出 {r['predicted']} 框"


def sheet(folder, data):
    """Inspect a crowded junction, a failure at the crop edge and a night case."""
    canvas = Image.new("RGB",(1840,994), BASE)
    write(canvas,30,43,"看 +0.8 秒时，车的位置对吗？",32,WHITE,bold=True)
    write(canvas,1806,43,"同一行对应同一目标帧    /    黄色列使用未来源视频",23,AMBER,right=True)
    labels = ("中央视角","已看到同一时刻","只读历史生成的草稿","只读历史","只读历史")
    for j,arm in enumerate(data["default"]):
        side=data['info'][arm]
        x=30+358*j
        write(canvas,x,109,side['label'],26,COLORS[side['kind']],bold=True)
        write(canvas,x,149,labels[j],20)
    for i,(key,x0,msg) in enumerate([("curve-05",140,"看桥下蓝灰车和白车的相对位置"),
                ("curve-07",276,"看右侧白车与画面边缘"),("curve-03",64,"看夜间白车与背景的边界")]):
        y=203+231*i
        write(canvas,30,y,f"{key}    ·    原帧 {data['cases'][key]['target'][7]}    ·    {msg}",22,WHITE,bold=True)
        for j,arm in enumerate(data['default']):
            x=30+358*j
            canvas.paste(cropped(folder,key,arm,8,(x0,84,x0+172,164),2),(x,y+27))
    write(canvas,30,899,"读图    画面横向错位和车身模糊要分开看。官方换视角已获得未来的动态信息，不能按未来预测解读。",23,WHITE)
    write(canvas,30,951,f"来源    comma2k19 单前视开发录像   ·   3 窗   ·   同行取相同的 172 × 80 像素局部，放大 2 倍   ·   V3 原版 anchor   /   候选 {data['candidate']}",20)
    return canvas


def movie(folder, data, key, t):
    case = data['cases'][key]
    canvas=Image.new("RGB",(1440,1080),BASE)
    write(canvas,30,38,"同帧对照",31,WHITE,bold=True)
    write(canvas,212,40,f"{key}    /    截止原帧 {case['cutoff']}    →    目标原帧 {case['target'][t-1]}",22)
    write(canvas,1410,38,f"五倍慢放      +0.{t} 秒",27,MINT,right=True,bold=True)
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle((30,70,1410,77),radius=3,fill='#253946')
    draw.rounded_rectangle((30,70,30+int(1380*t/8),77),radius=3,fill=MINT)
    modes = ('truth','source','retake','draft','anchor',data['candidate'])
    for index, arm in enumerate(modes):
        x=30+(index%3)*466
        y=110+(index//3)*454
        col=COLORS[data['info'][arm]['kind']]
        label=data['info'][arm]['label']
        write(canvas,x,y,label,22,col,bold=True)
        write(canvas,x+448,y,caption(data,arm,key,t-1),18,right=True)
        canvas.paste(cropped(folder,key,arm,t,(0,0,448,256)),(x,y+22))
        if arm=='source':
            write(canvas,x+224-140,y+326,"这是同一时刻的偏转实拍。",20,AMBER)
            write(canvas,x+224-140,y+362,"它与中央视角的坐标不同。",19)
            write(canvas,x+224-140,y+398,"右侧用它渲染中央视角。",19)
        else:
            cx=CENTER[key]
            canvas.paste(cropped(folder,key,arm,t,(cx-112,91,cx+112,163),2),(x,y+285))
    write(canvas,30,1023, f"上排使用未来实拍。下排只读历史。  ·  每张中央视角下方放大同一区域 2 倍。  ·  V3 原版 anchor   /   候选 {data['candidate']}",19,WHITE)
    write(canvas,30,1055,"来源    comma2k19 前视开发录像 7 窗   ·   448 × 256 像素   ·   YOLOv5s 分数 ≥ 0.35，整帧交并比 ≥ 0.50 一对一配对",18)
    return canvas


def media(folder, data, check):
    png(folder/'comparison.png',np.asarray(sheet(folder,data)),check)
    path=folder/'comparison.mp4'
    require(not path.is_symlink(),"linked video")
    if not check and not path.exists():
        with tempfile.NamedTemporaryFile(dir=folder,suffix='.mp4',delete=False) as stream:
            temp=Path(stream.name)
        try:
            command=['ffmpeg','-v','error','-y','-filter_threads','1','-f','rawvideo','-pix_fmt','rgb24',
                     '-s','1440x1080','-framerate','2','-i','-','-vf','fps=24','-pix_fmt','yuv420p',
                     '-c:v','libx264','-threads','2','-preset','veryfast','-crf','15','-movflags','+faststart',str(temp)]
            with subprocess.Popen(command,stdin=subprocess.PIPE) as proc:
                for key in ORDER:
                    for t in range(1,9):
                        proc.stdin.write(movie(folder,data,key,t).tobytes())
            require(proc.returncode==0,"ffmpeg failed")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    report = json.loads(subprocess.check_output(['ffprobe','-v','quiet','-show_entries',
                        'stream=duration,nb_frames,width,height','-of','json',str(path)]))['streams'][0]
    require((report['width'],report['height'],int(report['nb_frames']),float(report['duration']))==
            (1440,1080,672,28.),'movie length mismatch')
    subprocess.run(['ffmpeg','-v','error','-xerror','-threads','2','-i',str(path),'-f','null','-'],check=True)
    return sha(path)


def build(candidate, check=False, *, folder=TARGET, root=RUN, anchor=V3, preview=False):
    require(re.fullmatch('[a-zA-Z][a-zA-Z0-9_]*',candidate) and candidate not in ARMS,
            "candidate must denote a distinct V3 forecast")
    require(root==RUN or RUN not in folder.parents,'test run outside final viewer')
    require(not any(p.is_symlink() for p in (folder,folder/'index.html',folder/'frames')), 'linked output')
    if not check:
        (folder/'frames').mkdir(parents=True,exist_ok=True)
    names=['anchor','draft','still','real','retake','high','native',candidate]
    names.extend(a for a in ('adapted','camera',*VARIANTS) if a!=candidate and (root/a/'score7.json').exists())
    opts=scores(root,names)
    require(sha(JOINT/'score.json')==FROZEN[JOINT/'score.json'], 'changed video timeline')
    ref={r['key']:r for r in read(JOINT/'score.json')['curves']['windows']}
    cases={r['key']:r for r in read(anchor/'partial.json')['windows']}
    require(cases.keys()==set(ORDER),'unexpected source windows')
    def produce(k):
        return k, export(folder,root,anchor,ref[k],cases[k],opts,check)
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows=dict(pool.map(produce,ORDER))
    defaults=['truth','retake','draft','anchor',candidate]
    info_by_arm=info(candidate,names+['truth','source','proposal'])
    fields=('images','late_outside','late','end','latency_s','angle')
    groups={a:{g:{k:v for k,v in p['groups'][g].items() if k in fields}
               for g in ('all','large_right')} for a,p in opts.items()}
    for arm in groups:
        for g,scope in [('all',ORDER),('large_right',[k for k in ORDER if rows[k]['request'][-1]>0])]:
            packet=groups[arm][g]
            for phase,indices in [('late',range(4,8)),('end',[7])]:
                actual=packet[phase]
                for field in ['real','predicted','matched']:
                    total=sum(rows[k]['metrics'][arm][i][field] for k in scope for i in indices)
                    require(total==actual[field],f'invalid denominator {arm} {g} {phase} {field}')
    data=dict(info=info_by_arm,default=defaults,candidate=candidate,cases=rows,groups=groups,
              score_sha={a:r['sha'] for a,r in opts.items()})
    register(root,data)
    png(folder/'retake.png',np.asarray(retake_sheet(folder,data,root)),check)
    if not preview:
        data['video_sha256']=media(folder,data,check)
    else:
        require(folder!=TARGET and RUN not in folder.parents,'development viewer outside run')
        png(folder/'comparison.png',np.asarray(sheet(folder,data)),check)
        png(folder/'preview.png',np.asarray(movie(folder,data,'curve-05',8)),check)
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    template=TEMPLATE.read_text(encoding='utf-8')
    require(template.count('@@DATA@@')==1, 'template data hook')
    complete=template.replace('@@DATA@@',payload)
    dest=folder/'index.html'
    if check or dest.exists():
        require(dest.read_text(encoding='utf-8')==complete,'export differs')
    else:
        with dest.open('x', encoding='utf-8') as f:
            f.write(complete)
    print(dest, '7 windows, 56 timestamps,',56*len(info_by_arm),'lossless images,',sha(dest))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate')
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    build(args.candidate,args.check)
