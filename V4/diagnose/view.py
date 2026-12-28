"""Build a self-contained, lossless V4.1-A viewer with an aligned 47-window pair.

python3 -B -m V4.diagnose.view ARM [--unmixed]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import tempfile

from .score import RUN, JOINT, STAGES, digest, np, pixels, read, require, sha
from V2.atlas_factor.prepare import cv2


def clip_assets(folder, key, arm, stage, expected):
    path = JOINT/'truth'/(key+'.npy') if stage=='truth' else RUN/arm/key/(stage+'.npy')
    clip = pixels(path)
    require(digest(clip)==expected, 'changed pixels '+str(path))
    for i, frame in enumerate(clip[1:],1):
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        name = folder/f'{expected}-{i}.png'
        require(cv2.imwrite(str(name), bgr, [cv2.IMWRITE_PNG_COMPRESSION,1]), 'PNG write')
        require(np.array_equal(cv2.imread(str(name)), bgr), 'PNG round trip '+str(name))


def compact(stage):
    frames = []
    for boxes, vehicles, metrics in zip(stage['predictions'], stage['vehicle'],
                                        stage['images']['frames'], strict=True):
        frames.append(dict(boxes=[b['xyxy'] for b in boxes],
                           pairs=[[p['real_index'],p['pred_index']] for p in vehicles['pairs']],
                           lpips=metrics['lpips'], ssim=metrics['ssim'], psnr=metrics['psnr_db']))
    require(len(frames)==8,'expected eight scored frames')
    return dict(hash=stage['sha256'], frames=frames)


def collect(arm, unmixed=False):
    joint = JOINT/'score.json'
    require(sha(joint)=='bf834dd1199d23114af6eb58a2915897a007357b03e7653d819b554a880113d8',
            'timestamps drift')
    audit = read(joint)
    time = {w['key']:w for part in ('curves','original') for w in audit[part]['windows']}
    base, trial = [read(RUN/a/'score.json') for a in ('baseline',arm)]
    require(base['arm']=='baseline' and trial['arm']==arm and
            all(base[k]==trial[k] for k in ('detector','lpips','sources','keys')) and
            len(base['keys'])==len(set(base['keys']))==47 and set(base['keys'])==set(time),
            'need the same 47 scored windows')
    all_rows = [{w['key']:w for w in run['windows']} for run in (base,trial)]
    if unmixed:
        probe = read(RUN/'direct/score.json')
        require(probe['arm']=='direct' and
                all(base[k]==probe[k] for k in ('detector','lpips','sources','keys')),
                'missing matched unmixed replay')
        probes = {w['key']:w for w in probe['windows']}
    tasks = {}
    windows = []
    large = base['groups']['large_right']['keys']
    curves = base['groups']['curves']['keys']
    for key in sorted(base['keys'],key=lambda k:(k!='curve-15', k not in curves, k)):
        a,b = [rows[key] for rows in all_rows]
        stamp = time[key]
        require(all(a[f]==b[f] for f in ('truth_boxes','input_sha256','request_deg','steps')) and
                all(a[f]==b[f]==stamp[f] for f in ('route','cutoff','truth_sha256')) and
                stamp['raw_frame_indices'][0]==a['cutoff'] and len(stamp['raw_frame_indices'])==9,
                'unpaired inputs '+key)
        tasks.setdefault(a['truth_sha256'],(key,'baseline','truth'))
        sides = []
        for name, row in zip(('baseline',arm),(a,b),strict=True):
            require(sha(RUN/name/key/'result.json')==row['result_sha256'], 'capture drift '+key)
            for s in STAGES:
                h = row['stages'][s]['sha256']
                tasks.setdefault(h,(key,name,s))
            sides.append([compact(row['stages'][s]) for s in STAGES])
        direct = None
        if unmixed:
            q = probes[key]
            path = RUN/'direct'/key/'result.json'
            require(sha(path)==q['result_sha256'] and
                    all(a[f]==q[f] for f in ('truth_boxes','truth_sha256','route','cutoff',
                                            'input_sha256','request_deg','steps')) and
                    all(a['stages'][s]['sha256']==q['stages'][s]['sha256'] for s in ('draft','wan')),
                    'unmatched direct replay '+key)
            m = read(path)
            ref = read(RUN/'baseline'/key/'result.json')
            require(m['trace']['latent_sha256']==ref['trace']['control']['base_latent'] and
                    m['intervention'].get('bypass')=='target integration' and
                    all(m['trace'][f]==ref['trace'][f] for f in
                        ('source_sha256','noise_sha256','camera_hashes','target_c2w_m')),
                    'unmixed must differ only after generation '+key)
            direct = compact(q['stages']['rgb'])
            tasks.setdefault(direct['hash'], (key,'direct','rgb'))
        windows.append(dict(key=key, kind='大右转' if key in large else '弯道' if key in curves else '常规',
                            route=a['route'], raw=stamp['raw_frame_indices'],
                            dt=stamp['alignment_error_ms'], steps=a['steps'], truth=a['truth_sha256'],
                            boxes=[[b['xyxy'] for b in t] for t in a['truth_boxes']], sides=sides,
                            direct=direct))
    return dict(arm=arm, unmixed=unmixed, windows=windows),tasks


PAGE = r'''<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>V4.1-A · 逐帧诊断</title>
<style>
:root{color-scheme:dark;--bg:#09121b;--card:#11212e;--ink:#edf7fc;--line:#273b4c;--muted:#a5bac9;--a:#80bfff;--b:#72ebcb;--c:#ffc679}
*{box-sizing:border-box}
body{background:var(--bg);color:var(--ink);margin:0 auto;max-width:1980px;padding:18px clamp(12px,2.3vw,48px) 32px;font:14px/1.6 system-ui,sans-serif;font-variant-numeric:tabular-nums}
h1,h2,p,figure{margin:0}h1{font-size:21px}h2{font-size:15px}
header,.tools,.sub,.legend,.cap,.head{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header,.cap,.head,.sub{justify-content:space-between}
small,.muted,.sub,.legend,footer,p{font-size:13px;color:var(--muted)}
header b,.row:first-child h2{color:var(--a)}.row:last-child h2,output{color:var(--b)}
button,select{font:inherit;background:#172a3b;border:1px solid #385367;border-radius:7px;color:var(--ink);padding:5px 11px;cursor:pointer}
button:hover,button:focus-visible,select:hover{border-color:var(--b)}
select{max-width:100%}label{white-space:nowrap;cursor:pointer}input{accent-color:var(--b);vertical-align:middle;cursor:pointer}
.tools{margin:12px 0 7px;padding:10px 12px;border:1px solid var(--line);border-radius:10px;background:var(--card)}
#slider{flex:1 1 120px;min-width:100px}#play{color:#06251c;background:var(--b);font-weight:700;min-width:76px}
output{min-width:59px;font-size:16px;font-weight:700}
.head{margin:12px 0 5px;gap:5px}
.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px}
figure{background:var(--card);border:1px solid var(--line);border-radius:9px;overflow:hidden}
.cap{line-height:1.45;padding:6px 10px;font-size:13px}
.cap strong{font-weight:600}.cap b{font-weight:600;color:#e1edf6}
.pic{display:block;position:relative;width:100%;border:none;border-radius:0;padding:0;background:#05090e;cursor:zoom-in;overflow:hidden;aspect-ratio:7/4}
.pic img,.pic svg{display:block;position:absolute;width:100%;height:100%;inset:0}
.pic:focus-visible{outline:2px solid var(--b);outline-offset:-2px}
.note{font-size:12px;color:var(--muted);padding:5px 9px 6px}
.legend{margin:9px 0}.legend i{display:inline-block;width:17px;vertical-align:middle;margin-right:5px;border-top:2px solid}
.trends{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:12px 0}
.trend{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px}
.trend svg{width:100%;display:block;max-height:170px}
footer{border-top:1px solid var(--line);padding-top:10px}a{color:var(--a)}code{overflow-wrap:anywhere}#err{color:#ff988a}
dialog{width:min(96vw,1200px);padding:12px;background:var(--card);border:1px solid #405672;border-radius:10px}
dialog::backdrop{background:#01070dd9}dialog .pic{cursor:zoom-out}dialog .cap{padding-top:0}
@media(max-width:1020px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}.trends{grid-template-columns:1fr}}
@media(max-width:560px){body{padding:10px}.grid{grid-template-columns:1fr}.tools{padding:8px;gap:7px}select{width:100%}.sub{gap:4px}}
</style></head><body>
<header><h1><b>V4.1-A</b>　车辆与道路逐帧对照</h1><span class="muted">47 个开发窗口　·　8 个未来时刻　·　单路前视</span></header>
<div class="tools">
<select id="win" aria-label="选择窗口"></select>
<select id="arm" aria-label="选择优化方案"></select>
<button id="play">慢放</button><button id="before" aria-label="前一帧">◀</button>
<input id="slider" type="range" min="1" max="8" value="8" step="1" aria-label="未来时刻">
<button id="after" aria-label="后一帧">▶</button><output id="time" for="slider">+0.8 秒</output>
<label><input id="real" type="checkbox" checked> 实拍框</label>
<label><input id="pred" type="checkbox" checked> 检出框</label>
<label id="mode" hidden><input id="direct" type="checkbox"> 原版看融合前</label>
</div>
<div class="sub"><span id="id"></span><span id="target"></span></div>
<div id="err" role="alert"></div>
<main id="rows"></main>
<div class="legend">
<span><i style="color:#7cd5ff;border-top-style:dashed"></i>实拍位置</span>
<span><i style="color:#7bf1a3"></i>匹配的检出框</span>
<span><i style="color:#ffad63"></i>未配对的检出框</span>
<span>点击画面放大。先看车辆位置，再看道路边缘。</span></div>
<p>每行从左向右看。Wan 往返把生成时使用的草稿编码单独解码，只用于诊断。第三格默认展示 FlashRender 生成、目标融合再解码的完整成片。最右侧两张是同一帧实拍。</p>
<p id="probe" hidden>勾选「原版看融合前」后，第一行第三格切换为另一遍固定输入、草稿编码与噪声的回放。它在区域控制后跳过目标融合，直接解码 FlashRender 输出。第一行的数值和下方蓝线同步切换。候选版始终展示完整成片。</p>
<section class="trends" id="trends"></section>
<footer>
<p>来源为 comma2k19 留存前视录像和本次离线回放。各图均用 448 × 256 无损像素。慢放每秒两帧，原预测每帧间隔 0.1 秒。</p>
<p>用同一 YOLOv5s 检测器找车，分数门槛为 0.35。两个框的交集面积除以并集面积达到 0.50 才能一对一匹配。失配可能来自位置、大小、遮挡或漏检。检测框未经人工逐车标注。</p>
<p>感知距离（LPIPS）衡量整幅图的外观差异，越小越接近实拍。它不能单独判断车辆运动是否正确。每个时刻只统计当前窗口。实拍仅用于事后核验。</p>
<p id="source"></p>
</footer>
<dialog id="zoom"><div class="cap"><strong id="caption"></strong><button id="close">关闭</button></div><div id="zoomContent"></div></dialog>
<script id="payload" type="application/json">__DATA__</script>
<script>
'use strict';
const $ = id => document.getElementById(id);
const data = JSON.parse($('payload').textContent);
const labels=['历史投影草稿','Wan 往返','FlashRender 成片','未来实拍'];
const colors=['#80bfff','#72ebcb'];
const labelsArm={flow:'历史光流',protect:'光流与外观保护',surface:'车辆与路面分区',soft:'分区与边界约束'};
const names=['原版','候选版'];
for(const k of data.arms)$('arm').add(new Option(labelsArm[k]+' · '+k,k));
let timer, ticket=0, current=null;
data.windows.forEach((w,i)=>$('win').add(new Option(w.key+'　'+w.kind,i)));
$('source').innerHTML='原始记录　<a href="../baseline/score.json">原版逐帧评分</a>　<a id="armSource" href="../'+data.arm+'/score.json">候选逐帧评分</a>';
if(data.unmixed){
  $('mode').hidden=$('probe').hidden=false;
  $('source').innerHTML+='　<a href="../direct/score.json">融合前逐帧评分</a>';
}
function label(w,r,j){return w.before && r===0 && j===2 ? '区域控制后，目标融合前' : labels[j]}
function rect(xy,color,dash){
  const [x,y,u,v]=xy;
  return '<rect x="'+x+'" y="'+y+'" width="'+(u-x)+'" height="'+(v-y)+'" stroke="'+color+'" '+(dash?'stroke-dasharray="4 2"':'')+' fill="none" stroke-width="1.8" />';
}
function boxes(real,f){
  const matched = new Set((f?.pairs||[]).map(pair=>pair[1]));
  const refs = $('real').checked ? real.map(b=>rect(b,'#7cd5ff',true)).join('') : '';
  const preds = f && $('pred').checked ? f.boxes.map((b,i)=>rect(b,matched.has(i)?'#7bf1a3':'#ffad63',false)).join('') : '';
  return '<svg viewBox="0 0 448 256" aria-hidden="true">'+refs+preds+'</svg>';
}
function chart(w,t,score){
  const ys=w.sides.map(row=>row[2].frames.map(f=>score?f.lpips:f.pairs.length));
  const max=score?Math.max(.1,Math.ceil(10*Math.max(...ys.flat()))/10):Math.max(1,...w.boxes.map(b=>b.length));
  const x=i=>40+65*i, y=v=>111-v*97/max;
  const dots=ys.map((series,j)=>'<polyline points="'+series.map((v,i)=>x(i)+','+y(v)).join(' ')+'" stroke="'+colors[j]+'" stroke-width="2.3" '+(j?'stroke-dasharray="6 3"':'')+' fill="none"/>'+series.map((v,i)=>'<circle cx="'+x(i)+'" cy="'+y(v)+'" r="'+(i===t?5:3)+'" fill="'+colors[j]+'"/>').join('')).join('');
  const ticks=ys[0].map((_,i)=>'<text x="'+x(i)+'" y="131" text-anchor="middle">+'+((i+1)/10).toFixed(1)+'</text>').join('');
  const vals=ys.map((v,j)=>'<span style="color:'+colors[j]+'">'+(j?'候选成片 ':w.before?'原版融合前 ':'原版成片 ')+(score?v[t].toFixed(3):v[t])+'</span>').join('　');
  return '<div class="trend"><div class="sub"><h2>'+(score?'整图感知距离 ↓':'匹配车辆数（辆）↑')+'</h2><span>'+vals+'</span></div>'+
    '<svg viewBox="0 0 550 141" font-size="12" fill="#abc0d1"><path d="M40 14 H495 M40 111 H495" stroke="#365168"/><text x="8" y="19">'+max+'</text><text x="15" y="114">0</text><path d="M'+x(t)+' 9 V115" stroke="#9aaebb"/>'+ticks+'<text x="526" y="131">秒</text>'+dots+'</svg><p>'+
    (score?'比较两行第三格。曲线越低，整图外观越接近实拍。':'统计两行第三格。实拍框数随时间变化，零匹配也可能源于没有实拍框。')+'</p></div>';
}
function draw(w,t,imgs){
  const real=w.boxes[t], total=real.length;
  names[1]='候选版 · '+labelsArm[w.arm];
  $('armSource').href='../'+w.arm+'/score.json';
  $('id').textContent=w.route+'　·　截止原帧 '+w.raw[0]+'　·　'+w.steps+' 步';
  $('target').textContent='实拍原帧 '+w.raw[t+1]+'　·　配对偏差 '+w.dt[t+1].toFixed(3)+' 毫秒';
  $('time').textContent='+'+((t+1)/10).toFixed(1)+' 秒';
  $('rows').replaceChildren();
  w.sides.forEach((row,r)=>{
    const sec=document.createElement('section');
    sec.className='row';
    const f=row[2].frames[t];
    sec.innerHTML='<div class="head"><h2>'+names[r]+(w.before && r===0?' · 融合前重跑':'')+'</h2><small>第三格检出 '+f.boxes.length+' 个框　·　匹配 '+f.pairs.length+' 个　·　实拍 '+total+' 个</small></div><div class="grid"></div>';
    for(let j=0;j<4;j++){
      const q=row[j]?.frames[t], fig=document.createElement('figure');
      const count=q?(total?'匹配 '+q.pairs.length+' / '+total:'无实拍框'):'实拍 '+total+' 个框';
      const info=q?'检出 '+q.boxes.length+' 个框　·　LPIPS '+q.lpips.toFixed(3):'原帧 '+w.raw[t+1]+'　·　两行共用此参照';
      const title=label(w,r,j);
      fig.innerHTML='<div class="cap"><strong>'+title+'</strong><b>'+count+'</b></div><button class="pic" aria-label="放大'+names[r]+title+'">'+boxes(real,q)+'</button><figcaption class="note">'+info+'</figcaption>';
      const btn=fig.querySelector('button');
      btn.prepend(imgs[r*4+j]);
      btn.onclick=()=>{
        stop();
        $('caption').textContent=w.key+'　'+$('time').textContent+'　'+names[r]+'　'+title+'　'+count;
        const enlarged=btn.cloneNode(true);
        enlarged.onclick=()=>$('zoom').close();
        $('zoomContent').replaceChildren(enlarged);
        $('zoom').showModal();
      };
      sec.querySelector('.grid').append(fig);
    }
    $('rows').append(sec);
  });
  $('trends').innerHTML=chart(w,t,false)+chart(w,t,true);
}
async function render(){
  const n=++ticket, src=data.windows[Number($('win').value)], t=Number($('slider').value)-1;
  const before=data.unmixed && $('direct').checked;
  const arm=$('arm').value;
  const w={...src,before,arm,sides:[before?[...src.sides[0].slice(0,2),src.direct]:src.sides[0],src.sides[1+data.arms.indexOf(arm)]]};
  const urls=w.sides.flatMap(row=>[...row.map(s=>s.hash),w.truth].map(h=>'frames/'+h+'-'+(t+1)+'.png'));
  const imgs=urls.map((url,i)=>{const pic=new Image();pic.alt=label(w,Math.floor(i/4),i%4);pic.src=url;return pic});
  try{
    await Promise.all(imgs.map(pic=>pic.decode()));
    if(n!==ticket)return;
    $('err').textContent='';
    current={w,t,imgs};
    draw(w,t,imgs);
  }catch(e){
    if(n!==ticket)return;
    stop();current=null;$('rows').replaceChildren();$('trends').replaceChildren();
    $('err').textContent='图片读取失败。请检查同目录下的 frames 文件夹。';
  }
}
function stop(){clearInterval(timer);timer=null;$('play').textContent='慢放'}
function step(d){$('slider').value=(Number($('slider').value)+d+7)%8+1;render()}
$('play').onclick=()=>{if(timer)return stop();step(1);timer=setInterval(()=>step(1),500);$('play').textContent='暂停'};
$('before').onclick=()=>{stop();step(-1)};
$('after').onclick=()=>{stop();step(1)};
$('arm').onchange=$('slider').oninput=$('win').onchange=$('direct').onchange=()=>{stop();render()};
$('pred').onchange=$('real').onchange=()=>{if(current)draw(current.w,current.t,current.imgs)};
$('close').onclick=()=>$('zoom').close();
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()});
render();
</script></body></html>'''


def render(data):
    payload = json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    return PAGE.replace('__DATA__', payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm')
    parser.add_argument('--unmixed',action='store_true',help='include the separate pre-integration replay')
    parser.add_argument('--also',nargs='*',default=[],choices=['flow','protect','surface','soft'])
    args = parser.parse_args()
    require(re.fullmatch('[a-z0-9_]+',args.arm) and args.arm!='baseline','expected a candidate arm')
    output = RUN/'viewer'
    require(not output.exists(), 'preserving existing viewer '+str(output))
    data,tasks = collect(args.arm,args.unmixed)
    data['arms']=[args.arm]
    for arm in args.also:
        require(arm not in data['arms'],'duplicate trial')
        trial,extra=collect(arm)
        data['arms'].append(arm)
        tasks.update(extra)
        for w,b in zip(data['windows'],trial['windows'],strict=True):
            require(w['key']==b['key'] and w['truth']==b['truth'],'misaligned variant')
            w['sides'].append(b['sides'][1])
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory(dir=RUN) as tmp:
        folder = Path(tmp)/'viewer'
        files = folder/'frames'
        files.mkdir(parents=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = [pool.submit(clip_assets,files,*case,h) for h,case in tasks.items()]
            for job in jobs:
                job.result()
        require(len(list(files.glob('*.png')))==len(tasks)*8,'asset count')
        (folder/'index.html').write_text(render(data),encoding='utf-8')
        os.rename(folder,output)
    print(output/'index.html',len(tasks)*8,'lossless PNGs')


if __name__=='__main__':
    main()
