"""Offline side-by-side viewer. Supply the default candidate first.

python3 -B -m V4.parallax.view ARM [--also OTHER ...]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
from pathlib import Path
import tempfile

from V4.motion.view import save_clip
from V4.diagnose.view import compact
from V4.parallax.metrics import RUN, BASE, PINS, SIDES, b, a, geometry
from V4.score import ROOT, np, read, require, sha

cv2 = geometry.cv2


def edge_pixels(source, expected, masks):
    """Sparse indices of exactly the undilated edges evaluated by the CPU scorer."""
    clip = a.pixels(source)
    require(a.digest(clip) == expected, 'pixel digest '+str(source))
    return [np.flatnonzero(geometry.edges(gray)[0] & mask).tolist()
            for gray,mask in zip(geometry.gray(clip[1:]),masks,strict=True)]


def summary(path):
    pair = read(path/'compare.json')
    require(pair['arm']==path.name and len(pair['windows'])==47
            and all(sha(ROOT/k)==v for k,v in pair['sources'].items()),'unverified pair '+str(path))
    groups = pair['groups']
    g = groups['all']
    rows = []
    for name in SIDES:
        side = g[name]
        road = groups['curves'][name]['road']['late']
        rows.append(dict(end=side['end']['matched'],late=side['late']['matched'],
                         edge=g['edge']['end'][name],small=g['small']['end'][name],
                         ssim=side['images']['ssim'],lpips=side['images']['lpips'],
                         yaw=side['angle']['tracking_mae_deg'],valid=side['angle']['valid_windows'],
                         road=road['edge_f1'],hits=road['success'],refs=road['references']))
    return rows


def collect(arms):
    require(arms and len(set(arms))==len(arms) and all(re.fullmatch('[a-z0-9_]+',arm)
            for arm in arms),'invalid trials')
    require(all(sha(f)==h for f,h in {**PINS,**geometry.PIN}.items()),'reference drift')
    paths = [BASE,*[RUN/arm for arm in arms]]
    scores = [read(p/'score.json') for p in paths]
    tables = [b.table(s) for s in scores]
    geos = [read(p/'geometry.json') for p in paths]
    groups = [summary(p) for p in paths[1:]]
    ref = scores[0]
    curves = set(ref['groups']['curves']['keys'])
    right = set(ref['groups']['large_right']['keys'])
    timeline = read(a.JOINT/'score.json')
    clips = {w['key']:w for part in ('curves','original') for w in timeline[part]['windows']}
    angles = {w['key']:w['flow']['real']['angles_deg'] for w in read(a.METRICS)['windows']}
    ids = set(clips)
    for path,sc,table,geo in zip(paths,scores,tables,geos,strict=True):
        require(sc['arm']==path.name==geo['arm'] and geo['complete'] and not sc['partial']
                and len(sc['windows'])==len(ids)==47 and ids==set(table)==set(geo['windows'])
                and all(sc[k]==ref[k] for k in ('lpips','detector','keys')),
                'unpaired score '+str(path))

    tasks,windows = {},[]
    for key in sorted(ids,key=lambda k:(k!='curve-14',k!='curve-15',k not in curves,k)):
        w = tables[0][key]
        t = clips[key]
        require(all(w[k]==t[k] for k in ('cutoff','route','truth_sha256')) and
                t['raw_frame_indices']==[w['cutoff']+i*2 for i in range(9)]
                and len(t['alignment_error_ms'])==9,'changed targets '+key)
        boxes = [[b['xyxy'] for b in f] for f in w['truth_boxes']]
        masks = [geometry.regions(f)['road'] for f in boxes]
        truth = a.JOINT/'truth'/(key+'.npy')
        tasks.setdefault(w['truth_sha256'],truth)
        real_edges = edge_pixels(truth,w['truth_sha256'],masks)
        sides,cache = [],{}
        for table,geo,folder in zip(tables,geos,paths,strict=True):
            row = table[key]
            meta = read(folder/key/'result.json')
            require(row['result_sha256']==sha(folder/key/'result.json') and meta['seed']==17
                    and not meta['noncausal'] and row['steps']==meta['steps']
                    and all(row[f]==w[f] for f in ('cutoff','truth_sha256','request_deg',
                                                    'truth_boxes','input_sha256','route')),
                    'capture drift '+key)
            if not sides:
                source = meta
            require(all(meta[f]==source[f] for f in ('history','wide_sha256','target_c2w_m')) and
                    all(meta['trace'][f]==source['trace'][f] for f in ('camera_hashes','noise_sha256')),
                    'changed request '+key)
            side = dict(steps=row['steps'])
            frames = geo['windows'][key]['frames']
            for stage in a.STAGES:
                src = row['stages'][stage]
                h = src['sha256']
                require(meta[stage+'_sha256']==h and re.fullmatch('[a-f0-9]{64}',h),'stage hash '+key)
                path = folder/key/(stage+'.npy')
                tasks.setdefault(h,path)
                if h not in cache:
                    cache[h] = edge_pixels(path,h,masks)
                out = dict(compact(src),yaw=src['flow']['angles_deg'])
                for i,(g,f) in enumerate(zip(frames,out['frames'],strict=True)):
                    road = g[stage]['road']
                    require(g['raw_frame']==t['raw_frame_indices'][i+1] and
                            g['alignment_ms']==t['alignment_error_ms'][i+1] and
                            g['refs']['road']['mask_sha']==geometry.digest(masks[i]) and
                            road['edges_real']==len(real_edges[i]) and road['edges_pred']==len(cache[h][i]),
                            'edge overlay drift '+key)
                    f.update(road=road['edge_f1'],points=cache[h][i])
                side[stage] = out
            sides.append(side)
        windows.append(dict(key=key,kind='大右转' if key in right else '弯道' if key in curves else '常规',
                            date=w['route'].split('|')[-1],raw=t['raw_frame_indices'],
                            dt=t['alignment_error_ms'],request=w['request_deg'],realYaw=angles[key],
                            truth=w['truth_sha256'],boxes=boxes,points=real_edges,sides=sides))
    return dict(arms=arms,windows=windows,groups=groups),tasks


PAGE = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>V4.1-C · 车辆与路面</title>
<style>
:root{color-scheme:dark;--fg:#edf3fc;--muted:#a8bacf;--bg:#0c121a;--panel:#131f2e;--line:#2a3b51;--c:#69e6c3}
*{box-sizing:border-box}
body{font:14px/1.6 system-ui,sans-serif;font-variant-numeric:tabular-nums;max-width:1850px;margin:auto;padding:14px clamp(12px,2vw,40px) 26px;color:var(--fg);background:var(--bg)}
header,nav,.row,.line,.legend,.controls{display:flex;align-items:center;flex-wrap:wrap;gap:8px 12px}
header,.row,.line{justify-content:space-between}
header{border-bottom:1px solid var(--line);padding-bottom:11px}h1,h2,figure,p{margin:0}h1{font-size:21px}h2,.line b{font-size:15px}b{overflow-wrap:anywhere}
p,.legend,.row,small,.muted{color:var(--muted);font-size:13px}
button,select{font:inherit;background:#17283b;color:var(--fg);cursor:pointer;border:1px solid #364e65;border-radius:7px;padding:5px 10px;max-width:100%}
button:hover,select:hover,button:focus-visible,select:focus-visible{border-color:var(--c)}
button[aria-pressed=true],#play{background:var(--c);color:#07231d;border-color:var(--c);font-weight:650}
select#arm{max-width:min(100%,350px)}#win{width:288px}#play{width:68px}button:disabled{opacity:.4;cursor:auto}
nav{padding:12px 0 10px}.space{flex:1}
.controls,.card,figure{background:var(--panel);border:1px solid var(--line);border-radius:10px}
.controls,.card{padding:10px 12px}input{accent-color:var(--c);vertical-align:middle}
label{white-space:nowrap;cursor:pointer}#slider{min-width:90px;flex:1 1 165px}
#time{font-size:17px;color:var(--c);font-weight:650;min-width:58px}
.row{margin:10px 0 6px}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
figure{overflow:hidden}.line{padding:7px 10px}.pic{position:relative;display:block;border:0;border-radius:0;padding:0;width:100%;aspect-ratio:7/4;cursor:zoom-in}
.pic img,.pic svg{position:absolute;inset:0;width:100%;height:100%;display:block}
.pic:focus-visible{outline:2px solid var(--c);outline-offset:-2px}
.legend{padding:8px 0}.legend i{display:inline-block;width:20px;border-top:2px solid;margin:0 5px 4px 0}
#charts{margin:4px 0 12px}#charts svg{width:100%;display:block;max-height:165px}
#summary{overflow:auto}table{width:100%;text-align:right;white-space:nowrap;border-collapse:collapse;margin:4px 0 7px}
th,td{padding:4px 8px;border-bottom:1px solid var(--line)}th{font-weight:500;color:var(--muted);font-size:13px}
th:first-child,td:first-child{text-align:left;padding-left:0}
footer{margin-top:14px}#error{color:#ffaf86}
dialog{background:var(--panel);color:var(--fg);border:1px solid var(--line);border-radius:11px;padding:10px;width:min(96vw,1280px)}
dialog::backdrop{background:#030710df}dialog .pic{cursor:zoom-out}
@media(max-width:1040px){.grid{gap:7px}.line{gap:4px 8px}.line b{font-size:14px}}
@media(max-width:840px){.grid{grid-template-columns:1fr}.space{display:none}.controls,nav,.row,.legend{gap:5px 8px}#win{width:100%}header{gap:4px}#slider{flex-basis:95px}}
</style></head>
<body>
<header><div><h1><span style="color:var(--c)">V4.1-C</span>　车辆位置与道路视差</h1>
<p>离线对照　·　47 个开发窗口　·　376 个未来时刻</p></div>
<div class="line"><label for="arm">C 版方案</label><select id="arm"></select></div></header>
<nav><select id="win" aria-label="选择窗口"></select>
<button id="first" title="快捷键 1">来车 14</button><button id="guard" title="快捷键 2">近车 15</button>
<button id="small" title="快捷键 3">小车 23</button><button id="fail">下一个失配</button><span class="space"></span>
<select id="stage" aria-label="视频阶段"><option value="rgb">FlashRender 成片</option>
<option value="draft">历史投影草稿</option><option value="wan">Wan 编解码</option></select></nav>
<div class="controls"><button id="play">慢放</button><button id="prev" aria-label="上一帧">◀</button>
<input type="range" min="1" max="8" step="1" value="8" id="slider" aria-label="未来时刻">
<button id="next" aria-label="下一帧">▶</button><output id="time" for="slider">+0.8 秒</output>
<label><input type="checkbox" id="real" checked> 实拍框</label><label><input type="checkbox" id="pred" checked> 检出框</label>
<label><input type="checkbox" id="road"> 道路边缘</label></div>
<div id="error" role="alert"></div>
<section id="pair"><div class="row"><span id="ids"></span><span id="target"></span></div>
<div id="frames" class="grid"></div><div id="legend" class="legend"></div></section>
<section id="charts" class="grid"></section><section id="summary" class="card"></section>
<footer>
<p>comma2k19 前视录像。B 与 C 共用历史、驾驶请求与种子 17。实拍只用于事后评分。448 × 256 无损画面，排除第 0 帧。慢放为每秒 2 帧。</p>
<p>实拍框与检出框均来自 YOLOv5s。置信度至少 0.35。框的交集面积除以并集面积达到 0.50 才匹配。检测框无法验证车辆身份和三维速度。</p>
<p>SSIM 衡量结构相似度，越高越好。LPIPS 衡量感知差异，越低越好。F1 衡量两组边缘的重合程度，越高越好。三者均无单位。</p>
<p>按 1、2、3 切换三个重点窗口，左右方向键逐帧，按 R 切换道路边缘。点击画面放大。</p>
</footer>
<dialog id="zoom"><div class="line"><b id="caption"></b><button id="close">关闭</button></div><div id="zoomFrame"></div></dialog>
<script id="payload" type="application/json">__DATA__</script><script>
'use strict';
const $=id=>document.getElementById(id),data=JSON.parse($('payload').textContent);
const palette=['#9abfff','#69e6c3','#f1cc78','#c9d2e0','#ff8e7c'];
const num=(v,d=3)=>Number.isFinite(v)?v.toFixed(d):'未测';
const stageName={draft:'草稿',wan:'Wan 往返',rgb:'成片'};
const arm=()=>Number($('arm').value);
let shown=null,serial=0,timer=null;
const label = name=>({pavement_ramp_ascent:'三维运动与近处路面',steady_traffic_ascent:'三维运动与中段路面',steady_fleet_ascent:'仅来车与道路'}[name]||name);
data.arms.forEach((name,i)=>$('arm').add(new Option(label(name),i)));
function misses(w){return w.boxes[7].length>w.sides[arm()+1].rgb.frames[7].pairs.length}
function choices(){
  const idx=$('win').value;
  $('win').replaceChildren();
  data.windows.forEach((w,i)=>{
    const n=w.boxes[7].length,h=w.sides[arm()+1].rgb.frames[7].pairs.length;
    $('win').add(new Option(w.key+'　'+w.kind+'　'+(n?h+'/'+n:'无实拍框'),i));
  });
  $('win').value=idx||0;
  $('win').title='窗口名后为 C 版末帧成片的匹配数和实拍框数';
  $('fail').disabled=!data.windows.some(misses);
}
function rect(box,color,dash=false){
  const [l,t,r,b]=box;
  return '<rect x="'+l+'" y="'+t+'" width="'+(r-l)+'" height="'+(b-t)+'" fill="none" stroke="'+color+'" stroke-width="1.5" stroke-dasharray="'+(dash?'4 2':'none')+'"/>';
}
function stroke(pixels,color){
  if(!pixels.length)return '';
  return '<path stroke="'+color+'" stroke-width="1.3" d="'+pixels.map(i=>'M'+(i%448)+' '+(Math.floor(i/448)+.5)+'h1').join('')+'"/>';
}
function overlay(w,t,f){
  let out='';
  if($('road').checked){
    out+=stroke(w.points[t],palette[2]);
    if(f)out+=stroke(f.points,palette[1]);
  }
  if($('real').checked)out+=w.boxes[t].map(box=>rect(box,palette[2],true)).join('');
  if(f && $('pred').checked){
    const keep=new Set(f.pairs.map(p=>p[1]));
    out+=f.boxes.map((box,j)=>rect(box,keep.has(j)?palette[1]:palette[4])).join('');
  }
  return '<svg viewBox="0 0 448 256" aria-hidden="true">'+out+'</svg>';
}
function legend(){
  const chip=(n,text,dash=false)=>'<span><i style="color:'+palette[n]+';border-top-style:'+(dash?'dashed':'solid')+'"></i>'+text+'</span>';
  let info=$('real').checked?chip(2,'同帧实拍框',true):'';
  if($('pred').checked)info+=chip(1,'已匹配')+chip(4,'未匹配');
  if($('road').checked)info+=chip(2,'实拍路面边缘')+chip(1,'预测路面边缘')+'<span>看道路标线是否对齐。实拍车框外扩 10 像素后排除。</span>';
  else info+='<span>先看车辆是否出现，再看位置与大小。点击画面可放大。</span>';
  $('legend').innerHTML=info;
}
function chart(label,lines,t,d,caption){
  const values=lines.flatMap(x=>x[1]||[]).filter(Number.isFinite);
  const low=Math.min(0,...values),high=Math.max(0,...values)||Number(low===0);
  const x=i=>45+49*i,y=v=>105-(v-low)*90/(high-low);
  const note=lines.map(([name,vs],j)=>'<span style="color:'+palette[j]+'">'+name+' '+num(vs?.[t],d)+'</span>').join('　');
  const paths=lines.map(([name,vs],j)=>{
    if(!vs)return '';
    let line='';
    vs.forEach((v,i)=>{if(Number.isFinite(v))line+=(i && Number.isFinite(vs[i-1])?'L':'M')+x(i)+' '+y(v)});
    const cursor=Number.isFinite(vs[t])?'<circle cx="'+x(t)+'" cy="'+y(vs[t])+'" r="3.4" fill="'+palette[j]+'"/>':'';
    return '<path d="'+line+'" fill="none" stroke="'+palette[j]+'" stroke-width="'+(j<2?2.4:1.6)+'" stroke-dasharray="'+['none','6 3','2 3','10 3'][j]+'"/>'+cursor;
  }).reverse().join('');
  const ticks=Array.from({length:8},(_,i)=>'<text x="'+x(i)+'" y="124" text-anchor="middle">+'+((i+1)/10).toFixed(1)+'</text>').join('');
  return '<article class="card"><h2>'+label+'</h2><p>'+note+'</p><svg viewBox="0 0 425 132" font-size="11" fill="#adc2d2">'+
  '<path d="M45 15H388M45 105H388M'+x(t)+' 10V110" stroke="#344958"/><text x="40" y="18" text-anchor="end">'+num(high,d)+
  '</text><text x="40" y="106" text-anchor="end">'+num(low,d)+'</text>'+paths+ticks+'<text x="413" y="124">秒</text></svg><p>'+caption+'</p></article>';
}
function summary(i){
  const rows=data.groups[i];
  const body=rows.map((s,j)=>'<tr><td style="color:'+palette[j]+'">'+(j?'C · '+data.arms[i]:'B · stabilize_wide')+'</td>'+
    '<td>'+s.end+'/170</td><td>'+s.late+'/683</td><td>'+s.edge+'/51</td><td>'+s.small+'/43</td><td>'+num(s.ssim,4)+'</td><td>'+num(s.lpips,4)+
    '</td><td>'+num(s.yaw)+'</td><td>'+num(s.road,4)+'</td><td>'+s.hits+'/'+s.refs+'</td></tr>').join('');
  $('summary').innerHTML='<h2>成片汇总　<span class="muted">固定 47 窗，与当前单帧分开统计</span></h2>'+
  '<table><thead><tr><th>方案</th><th>末帧匹配</th><th>后四帧</th><th>边缘车末帧</th><th>小车末帧</th><th>SSIM ↑</th><th>LPIPS ↓</th><th>转角误差 ↓（°）</th><th>路面 F1 ↑</th><th>运动达标点</th></tr></thead><tbody>'+body+'</tbody></table>'+
  '<p>车辆按目标帧实拍框累计。距左右边界不超过 40 像素为边缘车。宽度不超过 24 像素为小车。两组可以重叠。画质按 24 趟行程等权。</p>'+
  '<p>转角误差按两版共同可跟踪的 '+rows[0].valid+' 窗计算，先在行程内平均，再对行程等权。路面两列只统计 24 个弯道的后四帧。运动达标要求起点、终点和位移误差均不超过 3 像素。</p>';
}
function draw(state){
  const {i,t,stage,w,sides,imgs}=state;
  $('first').setAttribute('aria-pressed',w.key==='curve-14');
  $('small').setAttribute('aria-pressed',w.key==='curve-23');
  $('guard').setAttribute('aria-pressed',w.key==='curve-15');
  const dt='+'+((t+1)/10).toFixed(1)+' 秒';
  $('time').textContent=dt;
  $('ids').textContent=w.key+'　·　'+w.date+'　·　截止原帧 '+w.raw[0]+'　·　去噪 B '+w.sides[0].steps+' 步 / C '+w.sides[i+1].steps+' 步';
  $('target').textContent=dt+'　·　目标原帧 '+w.raw[t+1]+'　·　配对偏差 '+num(w.dt[t+1])+' 毫秒';
  const columns=['V4.1-B　'+stageName[stage],'V4.1-C · '+label(data.arms[i])+'　'+stageName[stage],'同一时刻实拍'];
  const n=w.boxes[t].length;
  $('frames').replaceChildren();
  columns.forEach((title,j)=>{
    const f=sides[j]?.frames[t],fig=document.createElement('figure');
    const count=f?(n?'匹配 '+f.pairs.length+' / '+n:'无实拍框'):'检出 '+n+' 个框';
    const note=f?'SSIM '+num(f.ssim)+'　·　LPIPS '+num(f.lpips)+'　·　路面 F1 '+num(f.road):
      '原帧 '+w.raw[t+1]+'　·　请求 '+num(w.request[t],2)+'°　·　实拍估计 '+num(w.realYaw?.[t],2)+'°';
    fig.innerHTML='<div class="line"><b style="color:'+palette[j]+'">'+title+'</b><strong>'+count+'</strong></div>'+
      '<button class="pic" aria-label="放大'+title+'">'+overlay(w,t,f)+'</button><figcaption class="line muted">'+note+'</figcaption>';
    const btn=fig.querySelector('button');
    btn.prepend(imgs[j]);
    btn.onclick=()=>{
      stop();$('caption').textContent=w.key+'　'+dt+'　'+title+'　'+count;
      const clone=btn.cloneNode(true);clone.onclick=()=>$('zoom').close();
      $('zoomFrame').replaceChildren(clone);$('zoom').showModal();
    };
    $('frames').append(fig);
  });
  legend();
  const [b,c]=sides;
  $('charts').innerHTML=chart('匹配车辆框 ↑',[['B',b.frames.map(f=>f.pairs.length)],['C',c.frames.map(f=>f.pairs.length)],['实拍',w.boxes.map(f=>f.length)]],t,0,'与实拍的差距越小，匹配到的车辆越多。')+
    chart('路面边缘 F1 ↑',[['B',b.frames.map(f=>f.road)],['C',c.frames.map(f=>f.road)]],t,3,'检查标线与其他路面边缘。没有实拍边缘时留空。')+
    chart('画面转角（°）',[['B',b.yaw],['C',c.yaw],['实拍',w.realYaw],['请求',w.request]],t,2,'看两版是否按请求转动。转角由像素运动估算，右转为正。');
  summary(i);
}
async function render(){
  const request=++serial,i=arm(),t=Number($('slider').value)-1;
  const w=data.windows[Number($('win').value)],stage=$('stage').value;
  const sides=[w.sides[0][stage],w.sides[i+1][stage]];
  const imgs=[sides[0].hash,sides[1].hash,w.truth].map((h,k)=>{
    const img=new Image();img.src='frames/'+h+'-'+(t+1)+'.png';img.alt=['B 版','C 版','实拍'][k];return img;
  });
  try{
    await Promise.all(imgs.map(img=>img.decode()));
    if(request!==serial)return;
    shown={w,i,t,stage,sides,imgs};
    $('error').textContent='';draw(shown);
  }catch(e){
    if(request!==serial)return;
    stop();shown=null;
    ['frames','target','ids','legend','charts','summary'].forEach(id=>$(id).replaceChildren());
    $('error').textContent='未能同步加载本组画面。请核对同目录下的 frames 文件夹。';
    console.error(e);
  }
}
function stop(){clearInterval(timer);timer=null;$('play').textContent='慢放'}
function step(d){$('slider').value=(Number($('slider').value)+d+7)%8+1;render()}
function jump(w){stop();$('win').value=data.windows.indexOf(w);$('slider').value=8;$('stage').value='rgb';render()}
$('first').onclick=()=>jump(data.windows[0]);
$('small').onclick=()=>jump(data.windows.find(w=>w.key==='curve-23'));
$('guard').onclick=()=>jump(data.windows[1]);
$('fail').onclick=()=>{
  const i=Number($('win').value),ws=data.windows;
  const next=ws.slice(i+1).concat(ws.slice(0,i+1)).find(misses);
  if(next)jump(next);
};
$('play').onclick=()=>{if(timer)return stop();step(1);timer=setInterval(()=>step(1),500);$('play').textContent='暂停'};
$('prev').onclick=()=>{stop();step(-1)};
$('next').onclick=()=>{stop();step(1)};
$('arm').onchange=()=>{stop();choices();render()};
$('win').onchange=$('stage').onchange=$('slider').oninput=()=>{stop();render()};
$('road').onchange=$('real').onchange=$('pred').onchange=()=>{if(shown)draw(shown)};
$('close').onclick=()=>$('zoom').close();
document.addEventListener('keydown',e=>{
  if($('zoom').open||e.altKey||e.ctrlKey||e.metaKey||e.target.matches('select,input'))return;
  const id=({'1':'first','2':'guard','3':'small','ArrowLeft':'prev','ArrowRight':'next','r':'road'})[e.key];
  if(id){e.preventDefault();$(id).click()}
});
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()});
choices();render();
</script></body></html>'''


def render(data):
    return PAGE.replace('__DATA__',json.dumps(data,ensure_ascii=False,allow_nan=False,
                                               separators=(',',':')).replace('<',r'\u003c'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm')
    parser.add_argument('--also',nargs='+',default=[])
    args=parser.parse_args()
    dest=RUN/'viewer'
    require(not dest.exists(),'preserving existing viewer '+str(dest))
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    data,tasks=collect([args.arm,*args.also])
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
        os.rename(folder,dest)
    print(dest/'index.html',len(tasks)*8,'verified PNGs')


if __name__=='__main__':
    main()
