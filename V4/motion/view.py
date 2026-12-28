"""Pair saved V4.1-A soft and B frames with the frozen post-hoc references.

python3 -B -m V4.motion.view ARM [--also OTHER ...]
The HTML and lossless frames/ directory can be opened together via file://.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
from statistics import fmean
import tempfile

from V4.diagnose.score import (JOINT, METRICS, ROOT, RUN as A, STAGES,
                               digest, np, pixels, read, require, sha)
from V4.diagnose.view import compact
from V2.atlas_factor.prepare import cv2


RUN = ROOT / 'runs/v41b-motion-20261228'


def save_clip(folder, path, expected):
    """Check both source and PNG round-trip. Frame zero is never a target."""
    x = pixels(path)
    require(digest(x) == expected, 'RGB digest mismatch ' + str(path))
    for i, frame in enumerate(x[1:], 1):
        rgb = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        out = str(folder / f'{expected}-{i}.png')
        require(cv2.imwrite(out, rgb, [cv2.IMWRITE_PNG_COMPRESSION, 1]), out)
        require(np.array_equal(cv2.imread(out), rgb), 'PNG drift ' + out)


def summary(scores, rows, window, seconds, common):
    """Use each arm's scored aggregates. Recompute angles on common tracks only."""
    totals = scores['groups']['all']['stages']['rgb']
    errors = defaultdict(list)
    for k in common:
        s = rows[k]['stages']['rgb']['stats']
        errors[window[k]['route']].append(s['tracking_mae_deg'])
    return dict(end=totals['end']['matched'], late=totals['late']['matched'],
                extra=totals['end']['extra'], images=totals['images'],
                angle=fmean(fmean(v) for v in errors.values()) if errors else None,
                valid=len(common), time=np.percentile(seconds, [50, 95]).tolist())


def collect(arms):
    require(arms and len(arms) == len(set(arms)) and
            all(re.fullmatch('[a-zA-Z0-9_-]+', name) for name in arms), 'invalid trials')
    paths = [A / 'soft'] + [RUN / arm for arm in arms]
    scores = [read(path / 'score.json') for path in paths]
    base = scores[0]
    stamp = JOINT / 'score.json'
    require(sha(stamp) == 'bf834dd1199d23114af6eb58a2915897a007357b03e7653d819b554a880113d8',
            'unrecognized timeline')
    require(sha(METRICS) == base['sources'][str(METRICS.relative_to(ROOT))], 'angle reference')
    angles = {w['key']:w['flow']['real']['angles_deg'] for w in read(METRICS)['windows']}
    idx = read(stamp)
    timeline = {w['key']:w for side in ('curves','original') for w in idx[side]['windows']}
    keys = set(timeline)
    rows = []
    for sc, path in zip(scores, paths, strict=True):
        items = {w['key']:w for w in sc['windows']}
        require(sc['arm'] == path.name and not sc['partial'] and
                len(sc['windows']) == len(keys) == 47 and keys == set(items) == set(sc['keys']) and
                all(sc[k] == base[k] for k in ('lpips','detector')), 'unpaired score ' + str(path))
        require(sc['groups']['all']['stages']['rgb']['end']['real'] == 170 and
                sc['groups']['all']['stages']['rgb']['late']['real'] == 683, 'reference drift')
        rows.append(items)

    curves = base['groups']['curves']['keys']
    right = base['groups']['large_right']['keys']
    tasks = {}
    windows = []
    times = [[] for _ in paths]
    order = sorted(keys, key=lambda k:(k != 'curve-14', k != 'curve-15', k not in curves, k))
    for key in order:
        a, t = rows[0][key], timeline[key]
        require(all(a[f] == t[f] for f in ('cutoff','route','truth_sha256')) and
                t['raw_frame_indices'] == [a['cutoff']+2*i for i in range(9)] and
                len(t['alignment_error_ms']) == 9, 'changed targets ' + key)
        tasks.setdefault(a['truth_sha256'], JOINT/'truth'/(key+'.npy'))
        sides = []
        for j, (table, folder) in enumerate(zip(rows, paths, strict=True)):
            row = table[key]
            path = folder/key/'result.json'
            require(sha(path) == row['result_sha256'], 'source drift ' + str(path))
            meta = read(path)
            require(all(a[f] == row[f] for f in ('truth_boxes','input_sha256','request_deg',
                                                   'steps','route','cutoff','truth_sha256')) and
                    not meta['noncausal'] and meta['seed'] == 17, 'unpaired conditions ' + key)
            if j == 0:
                reference = meta
            require(all(meta[f] == reference[f] for f in ('history','wide_sha256','target_c2w_m')) and
                    all(meta['trace'][f] == reference['trace'][f] for f in ('noise_sha256','camera_hashes')),
                    'camera/noise mismatch ' + key)
            seconds = meta['seconds']['total'] + meta['intervention'].get('cpu_seconds', 0.)
            require(np.isfinite(seconds) and seconds > 0, 'invalid time ' + key)
            times[j].append(seconds)
            side = {'time':seconds}
            for stage in STAGES:
                src = row['stages'][stage]
                h = src['sha256']
                require(meta[stage+'_sha256'] == h and re.fullmatch('[a-f0-9]{64}',h),
                        'forecast hash ' + key)
                tasks.setdefault(h, folder/key/(stage+'.npy'))
                side[stage] = dict(compact(src), yaw=src['flow']['angles_deg'])
            sides.append(side)
        windows.append(dict(key=key, steps=a['steps'], route=a['route'], kind='大右转' if key in right else
                            '弯道' if key in curves else '常规', raw=t['raw_frame_indices'],
                            dt=t['alignment_error_ms'], request=a['request_deg'], realYaw=angles[key],
                            truth=a['truth_sha256'], boxes=[[b['xyxy'] for b in frame]
                                                         for frame in a['truth_boxes']], sides=sides))

    groups = []
    for i in range(1,len(paths)):
        common = [k for k in order if all(rows[j][k]['stages']['rgb']['stats'] is not None
                                          for j in (0,i))]
        groups.append([summary(scores[j],rows[j],timeline,times[j],common) for j in (0,i)])
    return dict(arms=arms, windows=windows, groups=groups),tasks


PAGE = r'''<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>V4.1-B · 转弯与车辆运动</title>
<style>
:root{color-scheme:dark;--bg:#0b1119;--panel:#111d29;--line:#283949;--text:#edf4fb;--mute:#a1b4c9;--a:#94bbff;--b:#68e3c5;--ref:#f1cc78}
*{box-sizing:border-box}body{background:var(--bg);color:var(--text);margin:0 auto;padding:18px clamp(12px,2vw,42px) 32px;max-width:1880px;font:14px/1.6 system-ui,sans-serif;font-variant-numeric:tabular-nums}
h1,h2,figure,p{margin:0}h1{font-size:21px}h2{font-size:15px}header,.align,.bar,.meta,.legend,.toolbar,.line,.chartTitle,footer{display:flex;flex-wrap:wrap;align-items:center;gap:8px 13px}header,.meta,.line,.chartTitle{justify-content:space-between}
header{border-bottom:1px solid var(--line);padding-bottom:12px;margin-bottom:14px}
small,.meta,.legend,.note,p,footer{color:var(--mute);font-size:13px}
button,select{cursor:pointer;background:#152434;border:1px solid #33495f;border-radius:7px;color:var(--text);font:inherit;padding:5px 11px;max-width:100%;white-space:nowrap}
button:hover,select:hover,button:focus-visible,select:focus-visible{border-color:var(--b)}
button[aria-pressed=true],#play{background:var(--b);border-color:var(--b);color:#041e1a;font-weight:650}
button:disabled{cursor:auto;opacity:.42}label{cursor:pointer;white-space:nowrap}input{accent-color:var(--b);vertical-align:middle}
#arm{max-width:min(100%,360px)}#win{width:270px;max-width:100%}.bar{gap:8px;margin-bottom:10px}.spacer{flex:1}
.toolbar{background:var(--panel);border:1px solid var(--line);border-radius:11px;padding:10px;gap:8px 12px}
#slider{flex:1 1 145px;min-width:70px}#time{font-weight:700;color:var(--b);min-width:60px;font-size:17px}#play{width:77px}
.meta{margin:10px 0 6px}.cards{display:grid;gap:12px;grid-template-columns:repeat(3,minmax(0,1fr))}
.card,figure{background:var(--panel);border:1px solid var(--line);border-radius:11px;overflow:hidden}
.line{padding:8px 12px}.line b{font-size:15px}.line.lower{padding:6px 12px;color:var(--mute);font-size:13px}
.pic{border:0;padding:0;display:block;border-radius:0;background:#060b12;position:relative;aspect-ratio:7/4;width:100%;cursor:zoom-in}
.pic img,.pic svg{position:absolute;inset:0;display:block;width:100%;height:100%}
.pic:focus-visible{outline:2px solid var(--b);outline-offset:-2px}
.legend{margin:9px 0;gap:12px}.legend i{display:inline-block;width:24px;border-top:2px solid;margin:0 6px 4px 0}
.a{color:var(--a)}.b{color:var(--b)}.ref{color:var(--ref)}a{color:var(--b);text-decoration:none}
#charts .card{padding:10px 13px}#charts svg{display:block;width:100%;max-height:170px}
#charts{margin:14px 0}#err{color:#ffad7b}#summary{padding:12px 14px;overflow:auto}
table{border-collapse:collapse;text-align:right;width:100%;font-size:14px;white-space:nowrap}th,td{padding:5px 9px;border-bottom:1px solid var(--line)}th{color:var(--mute);font-size:13px;font-weight:500}td:first-child,th:first-child{text-align:left;padding-left:0}#summary p{margin-top:6px}footer{margin-top:14px}
dialog{width:min(96vw,1280px);background:#0c1420;color:var(--text);padding:10px;border:1px solid var(--line);border-radius:14px}
dialog::backdrop{background:#02070de0}dialog .pic{cursor:zoom-out}
@media(max-width:1050px){.cards{gap:8px}.line{font-size:13px}.line b{font-size:14px}.toolbar{gap:7px}}
@media(max-width:860px){.cards{grid-template-columns:1fr}.spacer{display:none}.meta,.legend{gap:3px 12px}.bar{gap:6px}#charts .card{padding:8px 10px}.line{gap:3px 6px}#win{width:100%}.toolbar #slider{min-width:90px}header{gap:5px}footer{display:block}}
</style></head><body>
<header><div class="align"><h1><span class="b">V4.1-B</span>　转弯与车辆运动</h1><small>离线对照　·　47 个开发窗口　·　376 个未来时刻</small></div>
<div class="align"><label for="arm">B 版方案</label><select id="arm"></select></div></header>
<div class="bar">
<select id="win" aria-label="选择窗口"></select>
<button id="first">优先看 14</button><button id="guard">复查 15</button><button id="fail">下一个末帧失配</button>
<span class="spacer"></span>
<select id="stage" aria-label="选择模型阶段"><option value="rgb">FlashRender 成片</option><option value="draft">历史投影草稿</option><option value="wan">Wan 编解码</option></select>
</div>
<div class="toolbar"><button id="play">慢放</button><button id="prev" aria-label="上一帧">◀</button>
<input id="slider" type="range" min="1" max="8" step="1" value="8" aria-label="未来时刻">
<button id="next" aria-label="下一帧">▶</button><output id="time" for="slider">+0.8 秒</output>
<label><input type="checkbox" id="real" checked> 实拍框</label>
<label><input type="checkbox" id="pred" checked> 检出框</label>
</div>
<div id="err" role="alert"></div>
<section id="pair">
<div class="meta"><span id="ids"></span><span id="target"></span></div>
<div class="cards" id="frames"></div>
<div class="legend"><span><i style="color:#f1cc78;border-top-style:dashed"></i>同帧实拍框</span>
<span><i style="color:#68e3c5"></i>已匹配</span><span><i style="color:#ff8a78"></i>未配对</span>
<span>先看车辆是否出现，再看位置与大小。点击画面可放大。</span></div>
</section>
<div class="cards" id="charts"></div>
<section class="card" id="summary"></section>
<footer>
<p>输入为 comma2k19 单路前视历史。两版共用截止帧、驾驶请求、去噪步数和种子 17。对照中的未来实拍只用于评分。</p>
<p>YOLOv5s 在实拍和预测中检测车辆。置信度至少 0.35。框的交集面积除以并集面积达到 0.50 才一对一匹配。未配对可能源于位置偏差、遮挡或漏检。</p>
<p>SSIM 衡量画面结构的相似度，越高越好。LPIPS 衡量外观差异，越低越好。两者均无单位。画面转角用像素运动估算，右转为正。</p>
<p>评分使用 448 × 256 无损原图。慢放速度为每秒两帧。第 0 帧不参加评分。同一辆车可能在多帧重复计数。这批数据仅用于开发。</p>
</footer>
<dialog id="zoom"><div class="line"><b id="caption"></b><button id="close">关闭</button></div><div id="zoomFrame"></div></dialog>
<script id="payload" type="application/json">__DATA__</script>
<script>
'use strict';
const data=JSON.parse(document.getElementById('payload').textContent);
const $=id=>document.getElementById(id);
const stageNames={rgb:'成片',draft:'草稿',wan:'Wan 往返'};
const palette=['#94bbff','#68e3c5','#f1cc78','#c4cee0'];
const num=(v,n=3)=>Number.isFinite(v)?v.toFixed(n):'未测';
const index=()=>Number($('arm').value);
let shown=null, ticket=0, timer=null;
data.arms.forEach((name,i)=>$('arm').add(new Option(name,i)));

function misses(w){
  const n=w.boxes[7].length;
  return n>0 && w.sides[index()+1].rgb.frames[7].pairs.length<n;
}
function choices(){
  const old=$('win').value;
  $('win').replaceChildren();
  data.windows.forEach((w,i)=>{
    const p=w.sides[index()+1].rgb.frames[7].pairs.length, n=w.boxes[7].length;
    $('win').add(new Option(w.key+'　'+w.kind+(n?'　'+p+'/'+n:'　无实拍框'),i));
  });
  $('win').value=old||'0';
  $('fail').disabled=!data.windows.some(misses);
  $('fail').title='按 B 版成片查找 +0.8 秒有实拍框且未全部匹配的窗口';
  $('win').title='窗口名后为 B 版成片 +0.8 秒的匹配数与实拍框数';
}
function rect(b,color,dashed=false){
  return '<rect x="'+b[0]+'" y="'+b[1]+'" width="'+(b[2]-b[0])+'" height="'+(b[3]-b[1])+'" fill="none" stroke="'+color+'" stroke-width="1.6" '+(dashed?'stroke-dasharray="4 2"':'')+'/>';
}
function boxes(ref,frame){
  const good=new Set((frame?.pairs||[]).map(p=>p[1]));
  const a=$('real').checked?ref.map(x=>rect(x,palette[2],true)).join(''):'';
  const b=frame && $('pred').checked?frame.boxes.map((x,i)=>rect(x,good.has(i)?palette[1]:'#ff8a78')).join(''):'';
  return '<svg viewBox="0 0 448 256" aria-hidden="true">'+a+b+'</svg>';
}
function chart(title,lines,t,n,caption,floor=true){
  const vals=lines.flatMap(d=>d[1]||[]).filter(Number.isFinite);
  let lo=floor?0:Math.min(0,...vals),hi=Math.max(0,...vals);
  if(hi===lo)hi=lo+1;
  const x=i=>45+49*i,y=v=>105-(v-lo)*90/(hi-lo);
  const legend=lines.map(([name,vs],j)=>'<span style="color:'+palette[j]+'">'+name+' '+num(vs?.[t],n)+'</span>').join('　');
  const paths=lines.map(([name,vs],j)=>{
    if(!vs || !vs.every(Number.isFinite))return '';
    return '<polyline fill="none" stroke="'+palette[j]+'" stroke-width="'+(j<2?2.5:1.4)+'" stroke-dasharray="'+['none','6 3','2 3','10 3'][j]+'" points="'+vs.map((v,i)=>x(i)+','+y(v)).join(' ')+'"/><circle cx="'+x(t)+'" cy="'+y(vs[t])+'" r="3.8" fill="'+palette[j]+'"/>';
  }).reverse().join('');
  const ticks=Array.from({length:8},(_,i)=>'<text x="'+x(i)+'" y="124" text-anchor="middle">+'+((i+1)/10).toFixed(1)+'</text>').join('');
  return '<article class="card"><h2>'+title+'</h2><div class="note">'+legend+'</div>'+
    '<svg viewBox="0 0 425 132" font-size="11" fill="#adc2d2"><path d="M45 15H388M45 105H388M'+x(t)+' 10V110" stroke="#344958"/><text x="40" y="18" text-anchor="end">'+num(hi,n)+'</text><text x="40" y="106" text-anchor="end">'+num(lo,n)+'</text>'+paths+ticks+'<text x="413" y="124">秒</text></svg><p>'+caption+'</p></article>';
}
function summary(i){
  const pair=data.groups[i];
  const rows=pair.map((s,j)=>'<tr><td class="'+(j?'b':'a')+'">'+(j?'B · '+data.arms[i]:'A · soft')+'</td>'+
      '<td>'+s.end+'/170</td><td>'+s.late+'/683</td><td>'+s.extra+'</td><td>'+num(s.images.ssim,4)+'</td><td>'+num(s.images.lpips,4)+'</td><td>'+num(s.angle)+'</td><td>'+num(s.time[0])+' / '+num(s.time[1])+'</td></tr>').join('');
  $('summary').innerHTML='<h2>全部 47 窗的成片汇总　<span class="note">与当前单帧分开统计</span></h2>'+
    '<table><thead><tr><th>方案</th><th>末帧匹配</th><th>后四帧匹配</th><th>末帧额外框</th><th>SSIM ↑</th><th>LPIPS ↓</th><th>转角误差 ↓（°）</th><th>整段中位数 / P95（秒）</th></tr></thead><tbody>'+rows+'</tbody></table>'+
    '<p>车辆按实拍框累计。画质按 24 趟行程等权。转角误差取两版共同可跟踪的 '+pair[0].valid+' 个窗口，按行程等权计算画面对请求的平均绝对角差。</p>'+
    '<p>耗时含单列的历史处理成本，截至 CPU 收齐八帧。P95 是第 95 百分位。离线估计不含浏览器显示。</p>';
}
function draw(state){
  const {w,t,stage,sides,imgs,i}=state;
  const a=sides[0],b=sides[1],total=w.boxes[t].length;
  $('first').setAttribute('aria-pressed',w.key==='curve-14');
  $('guard').setAttribute('aria-pressed',w.key==='curve-15');
  $('ids').textContent=w.key+'　·　'+w.route.split('|').pop()+'　·　截止原帧 '+w.raw[0]+'　·　'+w.steps+' 步';
  $('target').textContent='目标原帧 '+w.raw[t+1]+'　·　配对偏差 '+num(w.dt[t+1])+' 毫秒';
  $('time').textContent='+'+((t+1)/10).toFixed(1)+' 秒';
  $('frames').replaceChildren();
  const titles=['V4.1-A · soft　'+stageNames[stage],'V4.1-B · '+data.arms[i]+'　'+stageNames[stage],'同一时刻实拍'];
  titles.forEach((title,j)=>{
    const f=sides[j]?.frames[t],fig=document.createElement('figure');
    const count=f?(total?'匹配 '+f.pairs.length+' / '+total:'无实拍框'):'检出 '+total+' 个框';
    const note=f?'检出 '+f.boxes.length+'　·　额外 '+(f.boxes.length-f.pairs.length)+'　·　SSIM '+num(f.ssim)+'　·　LPIPS '+num(f.lpips):
      '原帧 '+w.raw[t+1]+'　·　请求 '+num(w.request[t],2)+'°　·　画面估计 '+num(w.realYaw?.[t],2)+'°';
    fig.innerHTML='<div class="line"><b style="color:'+palette[j]+'">'+title+'</b><strong>'+count+'</strong></div><button class="pic" aria-label="放大'+title+'">'+boxes(w.boxes[t],f)+'</button><figcaption class="line lower">'+note+'</figcaption>';
    const btn=fig.querySelector('.pic');
    btn.prepend(imgs[j]);
    btn.onclick=()=>{
      stop();$('caption').textContent=w.key+'　'+$('time').textContent+'　'+title+'　'+count;
      const clone=btn.cloneNode(true);
      clone.onclick=()=>$('zoom').close();
      $('zoomFrame').replaceChildren(clone);$('zoom').showModal();
    };
    $('frames').append(fig);
  });
  $('charts').innerHTML=chart('匹配车辆框 ↑',[['A',a.frames.map(f=>f.pairs.length)],['B',b.frames.map(f=>f.pairs.length)],['实拍',w.boxes.map(box=>box.length)]],t,0,'越接近实拍框数，找回的车辆越多。')+
    chart('画面转角（°）',[['A',a.yaw],['B',b.yaw],['实拍',w.realYaw],['请求',w.request]],t,2,'对照实拍与请求，检查画面是否转得过少。',false)+
    chart('外观差异 LPIPS ↓',[['A',a.frames.map(f=>f.lpips)],['B',b.frames.map(f=>f.lpips)]],t,3,'整图外观越接近实拍，数值越低。');
  summary(i);
}
async function render(){
  const serial=++ticket,i=index(),t=Number($('slider').value)-1;
  const w=data.windows[Number($('win').value)],stage=$('stage').value;
  const sides=[w.sides[0][stage],w.sides[i+1][stage]];
  const imgs=[sides[0].hash,sides[1].hash,w.truth].map((h,k)=>{
    const img=new Image();img.src='frames/'+h+'-'+(t+1)+'.png';img.alt=['A 版','B 版','实拍'][k];return img;
  });
  try{
    await Promise.all(imgs.map(img=>img.decode()));
    if(serial!==ticket)return;
    shown={i,w,t,stage,sides,imgs};
    $('err').textContent='';
    draw(shown);
  }catch(e){
    if(serial!==ticket)return;
    stop();shown=null;
    ['frames','target','ids','charts','summary'].forEach(id=>$(id).replaceChildren());
    $('err').textContent='未能同步显示本组画面。请核对 frames 文件夹和逐帧数据。';
    console.error(e);
  }
}
function stop(){clearInterval(timer);timer=null;$('play').textContent='慢放'}
function step(n){$('slider').value=(Number($('slider').value)+n+7)%8+1;render()}
function jump(w){
  stop();$('win').value=data.windows.indexOf(w);$('stage').value='rgb';$('slider').value=8;render();
}
$('first').onclick=()=>jump(data.windows.find(w=>w.key==='curve-14'));
$('guard').onclick=()=>jump(data.windows.find(w=>w.key==='curve-15'));
$('fail').onclick=()=>{
  const pos=Number($('win').value),ws=data.windows;
  const next=ws.slice(pos+1).concat(ws.slice(0,pos+1)).find(misses);
  if(next)jump(next);
};
$('play').onclick=()=>{if(timer)return stop();step(1);timer=setInterval(()=>step(1),500);$('play').textContent='暂停'};
$('prev').onclick=()=>{stop();step(-1)};$('next').onclick=()=>{stop();step(1)};
$('arm').onchange=()=>{stop();choices();render()};
$('slider').oninput=$('stage').onchange=$('win').onchange=()=>{stop();render()};
$('pred').onchange=$('real').onchange=()=>{if(shown)draw(shown)};
$('close').onclick=()=>$('zoom').close();
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()});
choices();render();
</script></body></html>'''


def render(data):
    return PAGE.replace('__DATA__',json.dumps(data,ensure_ascii=False,allow_nan=False,
                                               separators=(',',':')).replace('<',r'\u003c'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm')
    parser.add_argument('--also', nargs='+', default=[])
    args=parser.parse_args()
    output=RUN/'viewer'
    require(not output.exists(), 'preserving existing viewer '+str(output))
    data,tasks=collect([args.arm,*args.also])
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory(dir=RUN) as tmp:
        folder=Path(tmp)/'viewer'
        frames=folder/'frames'
        frames.mkdir(parents=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs=[pool.submit(save_clip,frames,path,h) for h,path in tasks.items()]
            for job in jobs:
                job.result()
        require(len(list(frames.glob('*.png')))==len(tasks)*8,'missing PNG')
        (folder/'index.html').write_text(render(data),encoding='utf-8')
        os.rename(folder,output)
    print(output/'index.html',len(tasks)*8,'verified PNGs')


if __name__=='__main__':
    main()
