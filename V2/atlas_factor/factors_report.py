"""Render synchronized factor comparisons from lossless arrays. No model or server writes."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from statistics import mean, median
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from V2.atlas_views.inputs import sha
from V2.atlas_views.make_video import CJK, encode, probe
from V2.atlas_factor.decide import decide

D = ROOT / 'runs/v2-atlas-factor-20261209'
ASSETS = D / 'factors-media'
ARMS = {'base':'基线', 'no_pan':'仅关旧转头修正', 'outside':'仅限制历史区域', 'both':'两项同时调整'}
COLORS = dict(zip(ARMS, ('#56657a','#9c4f16','#6953ae','#007862')))
PATHS = {'pan_left':'左摇镜','pan_right':'右摇镜','orbit_left':'左环绕','orbit_right':'右环绕'}
TESTS = {'warp':'对齐误差','motion':'运动幅度','coverage':'覆盖率','geometry':'几何形变','new':'新区域误差'}
PLOTS = ['common_warp_mae','common_new_warp_mae','motion_px','coverage','lk_nonrigid_px','grid',
         'edge_warp_mae','gradient','new_gradient','new_grid','lk_yaw_deg','requested_yaw_deg']
M, R = 'metrics.json','reverse.json'


def read(p):
    return json.loads(p.read_text())


def title(key):
    source, motion = key.split('-')
    return ('白天' if source == 'day' else '夜间') + ' · ' + PATHS[motion]


def check(condition, name):
    if not condition:
        raise ValueError(str(name))


def sprite(frames):
    sheet = np.zeros((8, 256, 8, 448, 3), np.uint8)
    for i, frame in enumerate(frames):
        sheet[i//8,:,i%8] = frame
    return sheet.reshape(2048,3584,3)


def composite(name, sources):
    n = len(sources)
    check(n in (2,4), 'Expected two or four outputs')
    height, width = 96 + 304*(n//2), 932
    bg = Image.new('RGB', (width,height), '#0e202d')
    draw = ImageDraw.Draw(bg)
    heading, label, note = [ImageFont.truetype(CJK, size) for size in (25,19,15)]
    draw.text((14,9),title(name)+'    /    '+('主实验' if n==4 else '反向复核'),font=heading,fill='#f3f9fd')
    tiles = []
    for j,(arm,imgs) in enumerate(sources.items()):
        x,y = 12+460*(j%2),55+304*(j//2)
        draw.rectangle((x,y,x+447,y+35),fill=COLORS[arm])
        draw.text((x+12,y+3),ARMS[arm],font=label,fill='white')
        tiles.append((x,y+36,imgs))
    draw.text((14,height-36),'原画幅 448 × 256 像素    ·    10 帧/秒    ·    留意车辆轮廓、路灯和画面边缘的移动。',font=note,fill='#b5cbd6')
    out = np.empty((61,height,width,3),np.uint8)
    for i in range(61):
        vis = bg.copy()
        ImageDraw.Draw(vis).text((width-14,24),f'第 {i:02d} / 60 帧     +{i/10:.1f} 秒',anchor='rm',font=label,fill='#86e0ca')
        out[i] = np.asarray(vis)
        for x,y,imgs in tiles:
            out[i,y:y+256,x:x+448] = imgs[i]
    return out


def inspect_video(path, frames):
    """Decode every frame again with ffmpeg and verify each aligned panel."""
    h,w = frames.shape[1:3]
    raw = subprocess.check_output(['ffmpeg','-loglevel','error','-threads','2','-i',str(path),
                                   '-threads','1','-f','rawvideo','-pix_fmt','rgb24','-'])
    images = np.frombuffer(raw,np.uint8).reshape(61,h,w,3)
    diffs = []
    for y in range(91,h-255,304):
        for x in (12,472):
            area = np.s_[:,y:y+256,x:x+448]
            err = np.abs(images[area].astype('i2')-frames[area]).mean((1,2,3))
            diffs.append(float(err.max()))
    check(len(diffs)==(4 if h==704 else 2) and max(diffs)<9, (path, diffs))
    return diffs


def render_case(src, verify=False):
    key, arms = src
    rgb, hashes = {}, {}
    for a,v in arms.items():
        folder=D/key/a
        rec=read(folder/'result.json')
        check(sha(folder/'result.json')==v['result_sha'],f'Changed source {key}/{a}')
        rgb[a]=np.load(folder/'rgb.npy',mmap_mode='r',allow_pickle=False)
        check(rgb[a].shape==(61,256,448,3) and rgb[a].dtype==np.uint8, folder)
        hashes[a]=hashlib.sha256(rgb[a]).hexdigest()
        check(hashes[a]==rec['rgb_sha'],folder)
        fn=ASSETS/f'{key}-{a}.png'
        sheet=sprite(rgb[a])
        if not verify and not fn.exists():
            Image.fromarray(sheet).save(fn,compress_level=2)
        with Image.open(fn) as im:
            check(np.array_equal(sheet,np.asarray(im)),fn)
    video=ASSETS/f'{key}.mp4'
    mosaic=composite(key,rgb)
    if not verify and not video.exists():
        encode(video,mosaic)
    stream=probe(video)
    check((stream['height'],stream['width'])==mosaic.shape[1:3],key)
    max_mae=inspect_video(video,mosaic)
    files=[video]+[ASSETS/f'{key}-{a}.png' for a in rgb]
    print(key,len(arms),'clips × 61 frames; exact PNG; video max panel MAE',round(max(max_mae),3),flush=True)
    return key,dict(source_rgb_sha256=hashes,files={p.name:sha(p) for p in files},stream=stream,
                    max_panel_mae=max_mae,raw_composite_sha256=hashlib.sha256(mosaic).hexdigest())


def media(data,verify=False):
    if not verify:
        ASSETS.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as ex:
        return dict(ex.map(lambda item:render_case(item,verify),data.items()))


def stats(data):
    out={}
    for key,arms in data.items():
        rows={}
        for name,score in arms.items():
            meta=read(D/key/name/'result.json')
            times=meta['seconds']
            values={k:[r[k] for r in score['rows']] for k in PLOTS}
            for k in ('common_warp_mae','common_new_warp_mae'):
                values['baseline_'+k]=[r['baseline_'+k] for r in score['rows']]
            if score['static_overlap']:
                values['static']=[r['error'] for r in score['static_overlap']['rows']]
            support=meta['detail']['support']
            values['support']=[r[2]/meta['detail']['subpixels_per_frame'] for r in support]
            rows[name]=dict(s=score['summary'],n=score['valid'],gate=score['gate'],angles=score['angles'],
                            static={k:v for k,v in score['static_overlap'].items() if k!='rows'} if score['static_overlap'] else None,
                            y=values,seconds=times)
        out[key]=dict(name=title(key),arms=rows)
    return out


def effects(main):
    result=[]
    for description,edges in [('关闭旧转头修正',[('base','no_pan'),('outside','both')]),
                              ('限制历史修正区域',[('base','outside'),('no_pan','both')])]:
        for ref,arm in edges:
            pairs=[x[arm] if ref=='base' else x[arm]['paired_with'][ref] for x in main.values()]
            vals=[]
            for metric in ('common_warp_mae','common_new_warp_mae'):
                xs=[s['summary'][metric]-s['summary']['baseline_'+metric] for s in pairs]
                vals.append(dict(delta=mean(xs),wins=sum(x<0 for x in xs),n=sum(s['valid'][metric] for s in pairs)))
            result.append(dict(effect=description,ref=ref,arm=arm,vals=vals))
    return result


def group(data):
    result={}
    for arm in next(iter(data.values()))['arms']:
        current=[r['arms'][arm] for r in data.values()]
        def avgstat(k):
            return mean(row['s'][k] for row in current)
        obs=[r['static']['mean'] for r in current if r['static']]
        result[arm]=dict(passed=sum(r['gate']['pass'] for r in current),static=mean(obs),
            warp=avgstat('common_warp_mae'),warp0=avgstat('baseline_common_warp_mae'),
            new=avgstat('common_new_warp_mae'),new0=avgstat('baseline_common_new_warp_mae'),
            grid=avgstat('grid'),edge=avgstat('edge_warp_mae'),coverage=avgstat('coverage'),
            time=median(row['seconds']['total'] for row in current),
            motion=avgstat('motion_px'),pairs=sum(r['n']['common_new_warp_mae'] for r in current))
    return result


def build(main, rev):
    decision=read(D/'choice.json')
    check(decision['metrics']==sha(D/M) and decision['plan']==sha(D/'PLAN.md'),'changed decision')
    check(decision['choice']=='both' and decide(main)['rank']==decision['rank'],'changed winner')
    check(all(tuple(a)==tuple(ARMS) for a in main.values()), 'Unexpected primary arms')
    check(all(tuple(a)==('base','both') for a in rev.values()), 'Unexpected reversed arms')
    check({x.replace('left','#').replace('right','left').replace('#','right') for x in main}==set(rev), 'direction control')
    for arm in ('base','both'):
        check(read(D/'replay'/arm/'result.json')['rgb_sha']==read(D/'day-pan_left'/arm/'result.json')['rgb_sha'],'replay')
    a,b=stats(main),stats(rev)
    data=dict(arms=ARMS,colors=COLORS,tests=TESTS,primary=list(a),reverse=list(b),cases={**a,**b},
              groups=[group(a),group(b)],effects=effects(main))
    return TEMPLATE.replace('__DATA__',json.dumps(data,ensure_ascii=False,allow_nan=False,
                              separators=(',',':')).replace('<','\\u003C'))


TEMPLATE = r'''<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>V2 路测分析 · 旧转头修正与历史区域</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f0f4f5;color:#162d3c;font:16px/1.65 system-ui,"Noto Sans CJK SC",sans-serif}main{max-width:1180px;margin:auto;padding:22px}header,section{border:1px solid #dbe5e9;border-radius:16px;margin-bottom:18px;padding:24px;background:white}header{background:#102b3a;color:#fff}header p{color:#dcebec;margin-bottom:0}nav,.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}nav{justify-content:space-between;padding:0 0 14px;font-weight:650}a,summary{color:#006954}a{text-underline-offset:4px}button,select{background:white;border:1px solid #b9cbd2;color:#1e3a4a;padding:8px 12px;border-radius:8px;font:inherit;cursor:pointer}button:hover,button.active{background:#e2f3ee;border-color:#007862;color:#005c48}button:disabled{opacity:.45}input{accent-color:#007963;flex:1;min-width:96px}h1,h2,h3,p{margin:0 0 .55em}h1{font-size:clamp(24px,3vw,32px);line-height:1.3}h2{font-size:23px}h3{font-size:17px;margin-top:14px}.eyebrow{font-size:13px;letter-spacing:1px;color:#08715f;font-weight:700}header .eyebrow{color:#8cdbcb}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:20px 0 5px}.cards div{border-radius:10px;padding:10px 15px;background:#1d414f;color:#c7e6ea}.cards b{font-size:26px;display:block;color:white}
.pictures,.plots{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:14px 0 10px}.pictures figure{margin:0;overflow:hidden;border-radius:8px}.pictures canvas{width:100%;aspect-ratio:7/4;display:block;background:#10212b}figcaption{display:flex;justify-content:space-between;align-items:center;padding:6px 12px;color:white;font-size:14px;gap:5px}figcaption b{font-weight:600}.plots article{border:1px solid #e1e8eb;border-radius:10px;padding:10px}.plots svg{width:100%;display:block;cursor:crosshair}.plots label{display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;font-size:14px}.plots b{font-size:14px}.caption{font-size:14px;color:#486273;margin-top:10px}.caption:last-child{margin-bottom:0}.scroll{overflow:auto;margin-top:10px}table{border-collapse:collapse;text-align:right;white-space:nowrap;width:100%;font-size:14px;font-variant-numeric:tabular-nums}th,td{padding:9px 12px;border-bottom:1px solid #dfe8ec}td:first-child,th:first-child{text-align:left;position:sticky;left:0;background:white}th,th:first-child{background:#ecf4f5}tr:last-child td{border-bottom:0}td button{font-size:14px;padding:3px 7px}.ok{color:#006e54}.warn{color:#ab4314}.hint{padding:12px 14px;border-left:4px solid #178265;background:#edf7f4}.clock{font-variant-numeric:tabular-nums;color:#005b4b;font-weight:700}video{width:100%;max-width:932px;display:block;margin:10px auto}summary{cursor:pointer}details{margin:12px 0}.row a{margin-left:auto}.pick{padding:12px;background:#f3f8f7;border-radius:11px}
@media(max-width:720px){main{padding:8px}header,section{padding:14px}h2{font-size:20px}body{font-size:15px}.cards{grid-template-columns:1fr;gap:6px}.cards div{display:flex;justify-content:space-between;align-items:center}.cards b{font-size:20px}.plots{grid-template-columns:1fr}figcaption{padding:5px;font-size:12px;flex-wrap:wrap}figcaption span{display:none}.pictures{gap:5px}button,select{font-size:14px;padding:6px}.row a{margin-left:0}input{width:100%;flex-basis:100%}}
</style></head>
<body><main>
<nav><span>V2　/　相机长镜头实验</span><div class="row"><a href="#compare">同步画面</a><a href="#effects">拆分改动</a><a href="#checks">逐案验收</a><a href="#source">证据</a></div></nav>
<header><div class="eyebrow">单路前视　·　两条行程　·　反方向复核</div>
<h1>关掉旧转头修正后更稳定，仍有车辆和路灯变形</h1>
<p id="headline"></p><div class="cards" id="high"></div>
<p>请先看白天左摇，再切换夜间右摇。对齐误差下降时，画面仍可能模糊或转过头。候选保留在离线实验中。</p></header>
<section id="compare"><div class="eyebrow">01　同一输入与机位</div><h2>拖动时间，逐帧看四种条件</h2>
<div id="cases" class="row pick"><select aria-label="实验组" id="group"><option value="primary">主实验 · 四组</option><option value="reverse">反向复核 · 两组</option></select><select id="scene" aria-label="行程和轨迹"></select><a id="down">下载同步视频 ↗</a></div>
<div id="pictures" class="pictures"></div>
<div class="row"><button id="play">播放</button><button id="prev" aria-label="上一帧">−1</button><button id="next" aria-label="下一帧">＋1</button><input aria-label="帧号" id="time" type="range" min="0" max="60" value="30"><span class="clock" id="now"></span></div>
<p class="caption" id="status" role="status">正在加载无损图片…</p>
<details id="movie"><summary>播放带标题的同步视频</summary><video controls muted playsinline preload="none"></video><p class="caption">图 2　无声 MP4 保留各路 448 × 256 像素画幅。每秒 10 帧，含最后一帧共显示 6.1 秒。视频仅供观看。</p></details>
<div class="hint">基线开启旧转头修正，并在所有有来源的格子使用历史修正。关旧转头修正仍保留相机射线。限制历史区域时，按每四帧中新方向的占比缩小历史修正。两项都保留道路视觉条件和跨帧细节网络。</div>
</section>
<section><div class="eyebrow">02　逐帧变化</div><h2>画面变稳时，运动和细节还在吗</h2>
<div class="row"><label for="arm">与基线对比</label><select id="arm"></select><b style="color:#56657a">灰线 · 基线</b><b id="legend"></b></div>
<p class="caption">点击曲线可跳到同一帧。横轴为目标帧的相对时间，单位为秒。线条断开表示缺测。每个点对应一对相邻帧，静态参照曲线使用单帧。</p>
<div class="plots" id="plots"></div><div id="detail"></div>
</section>
<section id="effects"><div class="eyebrow">03　主实验 · 每次只改变一项</div>
<h2>分别检查转头修正和历史读取</h2><div id="effect"></div>
<p class="caption">表 2　差值为改后减改前。每次切换使用两组共同有效的像素。对每案的可测帧对取平均，再对四案等权平均。括号内为误差下降的案例数和有效帧对数。负值表示画面更容易对齐。</p>
<div class="hint" id="finding"></div></section>
<section id="checks"><div class="eyebrow">04　主实验和反方向</div><h2>哪些案例通过了预定检查</h2>
<p>光流是两帧间的像素位移。先反向查找，再正向返回，只保留往返一致的像素。每个版本与基线在相同有效区域独立计算 RGB 颜色绝对差。色阶范围为 0 至 255。新区域只统计转出初始画幅的方向。</p>
<div id="groups"></div><div id="verdicts"></div>
<p class="caption">表 5　五项检查均需 60 对可测。共同区域和新区域对齐误差都不能增加。有效覆盖率最多下降 2 个百分点。实际位移至少保留基线的 90%。跟踪形变不能增大。缺测不算通过。点开场景可检查失败原因。</p>
<p class="hint">主实验先按通过案例数排序。并列时比较两条摇镜的静态重合误差。再并列时优先选择单项调整。反方向只运行基线和已选候选，不参与选择。两次使用同一行程，无法证明换行程也有效。</p></section>
<section id="source"><div class="eyebrow">05　范围与复核</div><h2>数据来自哪里</h2>
<p>comma2k19 单路前视。白天为 2018-10-30 第 9 段，截止原帧 640。夜间为 2018-07-04 第 10 段，截止原帧 940。每段取截止时刻及之前共 16 张图。两段都参与过开发或训练。每案只生成一轮，不读取未来录像。</p>
<p>同一路径固定种子 17、每块两步去噪、条件引导强度 1 和零噪声历史缓存。摇镜固定相机中心转 30°。环绕移动 60°，镜头朝向与移动方向相反。焦距为 650.54 像素。同一时刻的机位和初始噪声按原件核对。没有缩角、锐化或粘贴实拍。</p>
<p>主实验的基线和双项调整复用上轮封存值。白天左摇两组复跑均逐像素相同。计时来自 NVIDIA GB10 同步推理，含输入处理、采样、Wan 解码与无损文件保存。模型初始化、视频编码、页面发布和反复播放不计。各案只计一次，跨轮负载可有差异。</p>
<p>新区域以当前视线是否投出初始画幅估算。环绕时忽略了近物视差。历史支持率来自模型深度和过去车速，仅作为派生证据。摇镜静态参照由截止实拍按请求角度旋转，只评初始视野重合处。没有独立虚拟机位实拍，无法核实新露出物体的身份和位置。</p>
<div class="row"><a href="PLAN.md">原验收口径</a><a href="metrics.json">主实验逐帧值</a><a href="choice.json">候选选择</a><a href="reverse.json">反向逐帧值</a><a href="primary-env.json">权重和环境</a><a href="factors-media/index.json">视频和图像校验</a></div>
</section>
</main><script>
const d=__DATA__,$=id=>document.getElementById(id),n=(x,p=2)=>x==null?'未测':x.toFixed(p),pct=x=>x==null?'未测':n(x*100,1)+'%',diff=x=>x==null?'未测':(x>0?'+':'')+n(x,3)
const t=(head,body)=>'<div class="scroll"><table><thead><tr>'+head.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+body.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
const [p,r]=d.groups, blue=d.colors.base;
$('headline').textContent='在主实验里，同时调整两项后，四案平均对齐误差从 '+n(p.both.warp0)+' 降至 '+n(p.both.warp)+' 色阶。仅关旧转头修正也通过 '+p.no_pan.passed+' 案。两项调整在摇镜静态重合区误差更低，因此进入反方向复核。';
$('high').innerHTML=[['主实验 · 候选通过',p.both.passed+' / 4'],['反向复核 · 候选通过',r.both.passed+' / 4'],['实测规模','24 段 · 1,440 对']].map(([s,v])=>'<div>'+s+'<b>'+v+'</b></div>').join('');
const fmtEff=v=>diff(v.delta)+'（'+v.wins+'/4 · '+v.n+'/240）';
$('effect').innerHTML=t(['改动','条件切换','全图误差差值 · 色阶','新区域差值 · 色阶'],d.effects.map(e=>[e.effect,d.arms[e.ref]+' → '+d.arms[e.arm],...e.vals.map(fmtEff)]));
const eff=(j,f)=>diff((d.effects[j].vals[f].delta+d.effects[j+1].vals[f].delta)/2);
$('finding').textContent='将另一项打开和关闭时的差值等权平均，关掉旧转头修正的主效应为 '+eff(0,0)+' 色阶，限制历史区域为 '+eff(2,0)+' 色阶。新区域分别为 '+eff(0,1)+' 和 '+eff(2,1)+' 色阶。各对有效像素有差异，不能直接把两项相加。';
const gn=['主实验','反方向复核'];
$('groups').innerHTML=d.groups.map((group,i)=>'<h3>'+gn[i]+' · 四案等权</h3>'+t(['配置','通过','对齐 · 基线 → 本组','新区域 · 基线 → 本组','新区域有效对','摇镜静态误差','位移 · 像素/帧','覆盖率','整段 · 秒'],Object.entries(group).map(([a,v])=>[d.arms[a],a==='base'?'参照':v.passed+'/4',n(v.warp0)+' → '+n(v.warp),n(v.new0)+' → '+n(v.new),v.pairs+'/240',n(v.static),n(v.motion),pct(v.coverage),n(v.time)]))+'<p class="caption">表 '+(3+i)+'　图像误差以 RGB 色阶表示。逐案先对可测帧等权平均。静态误差仅含两条摇镜。耗时取 4 案中位数，单位为秒。</p>').join('');
const gateText=g=>g.pass?'<b class="ok">通过</b>':'<span class="warn">'+Object.entries(g.tests).filter(([k,v])=>v!==true).map(([k,v])=>d.tests[k]+(v==null?'缺测':'未通过')).join('、')+'</span>';
$('verdicts').innerHTML=t(['场景','仅关旧转头修正','仅限制历史区域','两项同时调整'],Object.entries(d.cases).map(([key,v])=>['<button data-key="'+key+'">'+(d.primary.includes(key)?'主 · ':'反 · ')+v.name+'</button>',...['no_pan','outside','both'].map(a=>v.arms[a]?gateText(v.arms[a].gate):'未测')]));
let current='day-pan_left',arm='both',frame=30,version=0,pairs=[],timer=null;
const data=()=>d.cases[current].arms;
const chartItems=[
['common_warp_mae','全图对齐误差 · 色阶','注意后半段是否持续升高。'],
['common_new_warp_mae','新区域误差 · 色阶','观察新露出的边缘有没有跳变。'],
['motion_px','实际位移 · 像素/帧','过快和过慢都要回看画面。'],
['lk_nonrigid_px','角点形变 · 像素','越大表示角点越偏离同一平面变换。'],
['grid','周期纹理 · 色阶','16 像素周期增强可能对应点阵。'],
['edge_warp_mae','边缘错位 · 色阶/像素','关注车灯和车身边缘是否有重影。'],
['static','静态重合误差 · 色阶','仅比较原视野内同一时刻的静态投影。'],
['support','深度投影支持率 · %','两个版本共用同一支持范围，线条会重叠。']];
function makePlots(){
 const group=data(),v=group[arm],b=group.base;
 $('legend').textContent=d.arms[arm];$('legend').style.color=d.colors[arm];
 $('plots').innerHTML=chartItems.filter(([k])=>v.y[k]).map(([k,title,note])=>{
  const convert=xs=>xs.map(x=>x==null?null:x*(k==='support'?100:1));
  const x=convert(k.startsWith('common')?v.y['baseline_'+k]:b.y[k]),y=convert(v.y[k]);
  const max=Math.max(.01,...x,...y)*1.05;
  function draw(xs,c){let path='',down=false;xs.forEach((val,i)=>{if(val==null){down=false;return}path+=(down?'L':'M')+(44+(i+1)*7.5)+' '+(133-120*val/max)+' ';down=true});return '<path d="'+path+'" stroke="'+c+'" fill="none" stroke-width="2"/>'}
  return '<article><label><b>'+title+'</b><span class="read" data-plot="'+k+'"></span></label><svg viewBox="0 0 510 162" aria-label="'+title+'" role="img"><g font-size="12" fill="#506373">'+[0,.5,1].map(h=>'<path stroke="#dae3e6" d="M44 '+(133-120*h)+'h450"/><text text-anchor="end" x="39" y="'+(137-120*h)+'">'+n(max*h, max<1?2:1)+'</text>').join('')+[0,1,2,3,4,5,6].map(s=>'<text text-anchor="middle" x="'+(44+75*s)+'" y="154">'+s+'s</text>').join('')+'</g>'+draw(x,blue)+draw(y,d.colors[arm])+'<line class="cursor" stroke="#bd501a" stroke-dasharray="3 3" y1="10" y2="134"/></svg><p class="caption">'+note+'</p></article>';
 }).join('');
 const keys=Object.keys(group), stat=!!v.static, f=r=>r==null?'未测':n(r);
 $('detail').innerHTML='<h3>'+d.cases[current].name+' · 全段统计</h3>'+t(['配置','全图 · 色阶','新区域 · 色阶','位移 · 像素/帧','有效覆盖','形变 · 像素','视线角合计','新区域有效对','耗时 · 秒'],keys.map(a=>{let z=group[a],s=z.s;return ['<a href="'+current+'/'+a+'/result.json">'+d.arms[a]+'</a>',n(s.baseline_common_warp_mae)+' → '+n(s.common_warp_mae),n(s.baseline_common_new_warp_mae)+' → '+n(s.common_new_warp_mae),n(s.motion_px),pct(s.coverage),n(s.lk_nonrigid_px,3),f(z.angles.lk_apparent_total_deg)+'°',z.n.common_new_warp_mae+'/60',n(z.seconds.total)]}))+
 '<p class="caption">表 1　箭头前后为本案相同有效像素上的基线和本组。角点跟踪估计相邻帧的视线角，再全段累加。请求转角为 '+n(b.angles.requested_total_deg,1)+'°，向右为正。环绕中的平移会改变视差，视线角不能直接视作相机角度。</p>'+
 (stat?t(['摇镜静态重合误差','前 8 帧 · 色阶','末 8 帧 · 色阶','全 60 帧 · 色阶'],keys.map(a=>{const s=group[a].static;return [d.arms[a],n(s.first8),n(s.last8),n(s.mean)]}))+'<p class="caption">只比较第 1 至 60 帧。观察同一角度下，车辆或道路有没有偏离原画面的旋转位置。</p>':'<p class="caption">环绕改变了相机中心。静态重合误差未测。</p>');
}
function stop(){clearInterval(timer);timer=null;$('play').textContent='播放'}
function drawFrame(i){
 if(!window.ready)return;
 frame=Math.min(60,Math.max(0,i));$('time').value=frame;$('now').textContent='第 '+frame+' / 60 帧   +'+n(frame/10,1)+' 秒';
 for(const [canvas,img] of pairs)canvas.getContext('2d').drawImage(img,frame%8*448,Math.floor(frame/8)*256,448,256,0,0,448,256);
 document.querySelectorAll('.cursor').forEach(l=>{l.setAttribute('x1',44+7.5*frame);l.setAttribute('x2',44+7.5*frame)});
 const v=data()[arm],b=data().base;
 document.querySelectorAll('.read').forEach(el=>{const k=el.dataset.plot,y=v.y[k][frame-1],x=(k.startsWith('common')?v.y['baseline_'+k]:b.y[k])[frame-1],f=k==='support'?pct:n;el.textContent=frame?f(x)+' → '+f(y):'起点'});
}
async function render(){
 stop();window.ready=false;const ticket=++version;
 const clip=document.querySelector('video');clip.pause();$('movie').open=false;clip.removeAttribute('src');clip.load();
 const names=Object.keys(data());if(!names.includes(arm))arm='both';
 $('arm').innerHTML=names.slice(1).map(a=>'<option value="'+a+'">'+d.arms[a]+'</option>').join('');$('arm').value=arm;
 $('down').href='factors-media/'+current+'.mp4';$('down').download=current+'.mp4';
 $('status').textContent='正在读取无损图…';$('pictures').innerHTML=names.map(a=>'<figure><figcaption style="background:'+d.colors[a]+'"><b>'+d.arms[a]+'</b><span>'+d.cases[current].name+'</span></figcaption><canvas width="448" height="256"></canvas></figure>').join('');
 makePlots();
 try{
  const canvases=document.querySelectorAll('canvas');
  const loaded=await Promise.all(names.map((a,j)=>new Promise((resolve,reject)=>{let img=new Image();img.onload=()=>resolve([canvases[j],img]);img.onerror=reject;img.src='factors-media/'+current+'-'+a+'.png'})));
  if(ticket!==version)return;
  pairs=loaded;window.ready=true;drawFrame(frame);
  $('status').textContent='图 1　各格来自同一目标帧，使用无损 RGB。第 0 帧为重建起点。观察相机移向画幅外时，路灯和车辆有没有拖尾或消失。';
 }catch(e){if(ticket===version)$('status').textContent='图像未加载，请保留 factors-media 目录。'}
}
function groupChange(name){const keys=d[$('group').value];current=name||keys[0];$('scene').innerHTML=keys.map(k=>'<option value="'+k+'">'+d.cases[k].name+'</option>').join('');$('scene').value=current;render()}
$('group').onchange=()=>groupChange();$('scene').onchange=e=>{current=e.target.value;render()};
$('arm').onchange=e=>{arm=e.target.value;makePlots();drawFrame(frame)};
$('time').oninput=e=>{stop();drawFrame(+e.target.value)};
$('prev').onclick=()=>{stop();drawFrame(frame-1)};$('next').onclick=()=>{stop();drawFrame(frame+1)};
$('play').onclick=()=>{if(timer){stop();return}if(!window.ready)return;if(frame===60)drawFrame(0);$('play').textContent='暂停';timer=setInterval(()=>{drawFrame(frame+1);if(frame===60)stop()},100)};
$('movie').ontoggle=()=>{const v=document.querySelector('video');if($('movie').open){stop();v.src=$('down').href}else v.pause()};
$('verdicts').onclick=e=>{const key=e.target.dataset.key;if(!key)return;$('group').value=d.primary.includes(key)?'primary':'reverse';arm='both';groupChange(key);$('compare').scrollIntoView()};
$('plots').onclick=e=>{const svg=e.target.closest('svg');if(!svg)return;const box=svg.getBoundingClientRect();stop();drawFrame(Math.round(((e.clientX-box.left)/box.width*510-44)/7.5))};
groupChange();
</script></body></html>'''


def browser():
    import io
    from playwright.sync_api import sync_playwright
    errors=[]
    with sync_playwright() as pw:
        b=pw.chromium.launch(headless=True)
        p=b.new_page(viewport={'width':1440,'height':930})
        p.on('pageerror',lambda e:errors.append(str(e)))
        p.on('requestfailed',lambda req:errors.append(req.url))
        p.goto((D/'factors.html').as_uri())
        p.wait_for_function('window.ready===true')
        # file:// canvases containing local images cannot be read via getImageData.
        # Inspect actual screen pixels at 1 CSS pixel per native pixel instead.
        css=p.add_style_tag(content='.pictures {grid-template-columns:448px 448px}.pictures figure{border-radius:0}')
        for g,source in [('primary',M),('reverse',R)]:
            p.select_option('#group',g)
            for key,arms in read(D/source).items():
                p.select_option('#scene',key)
                p.wait_for_function('window.ready===true')
                for a in list(arms)[1:]:
                    p.select_option('#arm',a)
                    check(p.locator('#plots svg').count()==(8 if 'pan_' in key else 7),key)
                for n in (0,30,60):
                    p.evaluate('n=>drawFrame(n)',n)
                    for arm,canvas in zip(arms,p.locator('canvas').all(),strict=True):
                        native=np.load(D/key/arm/'rgb.npy',mmap_mode='r')[n]
                        with Image.open(io.BytesIO(canvas.screenshot())) as im:
                            arr=np.asarray(im.convert('RGB'))
                            check(arr.shape[0] in (256,257) and arr.shape[1]==448,(key,arm,n,arr.shape))
                            check(any(np.array_equal(arr[start:start+256],native) for start in range(len(arr)-255)),(key,arm,n))
        css.evaluate('el=>el.remove()')
        p.click('#play')
        p.wait_for_function("Number(document.querySelector('#time').value)>0 && Number(document.querySelector('#time').value)<60")
        p.click('#play')
        p.locator('#plots svg').first.click()
        for width in (1440,390):
            p.set_viewport_size(dict(width=width,height=920))
            check(p.evaluate('document.documentElement.scrollWidth<=innerWidth'),'page width')
        check(not errors,errors)
        print('Chromium',b.version,'8 cases × 3 frames, 72 exact RGB screenshots, plots, playback and layouts OK')
        b.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--browser',action='store_true')
    args=parser.parse_args()
    primary,reverse=read(D/M),read(D/R)
    output=build(primary,reverse)
    files=media({**primary,**reverse},args.check)
    index=dict(videos=files,metrics=sha(D/M),reverse=sha(D/R),choice=sha(D/'choice.json'))
    for path,text in [(ASSETS/'index.json',json.dumps(index,indent=2)+'\n'),(D/'factors.html',output)]:
        if args.check:
            check(path.read_text()==text,path)
        else:
            tmp=path.with_suffix('.tmp')
            tmp.write_text(text)
            tmp.replace(path)
    print('verified' if args.check else 'rendered',D/'factors.html')
    if args.browser:
        browser()


if __name__=='__main__':
    main()
