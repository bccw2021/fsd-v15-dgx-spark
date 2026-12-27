<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark">
<title>V4 · 大右转车辆运动核验</title>
<style>
:root{--bg:#0b131b;--ink:#f1f6fa;--dim:#b2c4d0;--line:#2b3d4b;--panel:#142432;--a:#8bead0;--b:#ffd09a;--c:#a5cafe;color-scheme:dark}
*{box-sizing:border-box}
body{margin:0 auto;padding:16px clamp(12px,2vw,34px) 42px;max-width:1560px;background:var(--bg);color:var(--ink);font:15px/1.6 "Noto Sans CJK SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
h1,h2,h3,p,figure{margin:0}h1{font-size:clamp(21px,2.1vw,31px);letter-spacing:.02em}
h2{font-size:21px}h3{font-size:16px;font-weight:600}p,figcaption,footer,.dim{color:var(--dim)}strong{color:var(--ink)}small{font-size:13px}
a{color:var(--a);text-decoration:none}a:hover{text-decoration:underline}
header,.row,.tabs,.inline,article>div,nav,.switch,.legend,footer div{display:flex;align-items:center;flex-wrap:wrap;gap:8px}
header,.row,article>div{justify-content:space-between}
header{margin-bottom:7px}nav{gap:18px;font-size:14px}h1 span{color:var(--a);font-size:.78em;margin-right:14px}
#lead{font-size:16px;color:#e0ecf4}#lead b{color:var(--a)}
button,select{font:inherit;font-size:14px;cursor:pointer;padding:5px 11px;border-radius:6px;border:1px solid #3b5264;max-width:100%;color:inherit;background:#152736}
button:not(:disabled):hover,select:hover{background:#244154}
button[aria-pressed=true],#play{color:#0c2624;background:var(--a);border-color:var(--a);font-weight:600}
button:disabled{opacity:.55;cursor:default}button:focus-visible,select:focus-visible,a:focus-visible,canvas:focus-visible{outline:2px solid var(--b);outline-offset:3px}
.tabs{gap:5px}.switch{color:var(--dim);font-size:14px}.switch select{color:var(--ink)}
#control{margin-top:16px;border-top:1px solid var(--line);padding-top:13px}
#timing{margin:9px 0;gap:9px}#play{min-width:80px}#clock{color:var(--a);font-size:18px;font-weight:650;min-width:81px;text-align:right}
#rail{flex:1}#rail button{flex:1;padding-inline:2px}#stamp{font-size:14px}
#tools{gap:8px;font-size:14px;margin:4px 0 9px}#overlay{font-size:13px}#state{color:var(--b);font-weight:500}
#shots{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
article{background:var(--panel);border:1px solid #263a49;border-radius:9px;overflow:hidden}
article .metrics{font-size:14px}article>div{padding:7px 10px;gap:4px}
article:nth-child(5){background:#13342e;border-color:#407569}article:nth-child(5) h3{color:var(--a)}
article:nth-child(6){background:#172c42;border-color:#405b77}article:nth-child(6) h3{color:var(--c)}
canvas{display:block;width:100%;height:auto;cursor:crosshair;image-rendering:pixelated}
#shots:not([data-ready=yes]) canvas,#shots:not([data-ready=yes]) .metrics{visibility:hidden}
.legend{font-size:14px;gap:15px;margin-top:9px}.ok{color:var(--a)}.miss{color:var(--b)}.ref{color:var(--c)}
figcaption,.note{font-size:14px;margin-top:6px}
section,footer{padding-top:17px;margin-top:20px;border-top:1px solid var(--line)}
.table{overflow-x:auto;margin-top:11px;border:1px solid var(--line);border-radius:9px}
table{border-collapse:collapse;white-space:nowrap;width:100%;font-size:14px}th,td{padding:8px 13px;text-align:center;border-bottom:1px solid #293b49;color:var(--dim)}
th{background:#1a2c39;font-weight:500}th:first-child,td:first-child{text-align:left;position:sticky;left:0;z-index:1;background:#162734;color:var(--ink)}td:last-child{color:var(--ink)}
tr:last-child>*{border-bottom:none}
td button{font-size:14px;border:none;padding:3px 10px;min-width:66px}
tr.focus td{background:#15342e;color:var(--ink)}tr.focus td:first-child{color:var(--a)}
#object td button{font-size:13px}#object td,#object th{padding:6px 10px}
#focus{margin-top:14px}
#changes{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-top:15px}
#changes div{padding-left:14px;border-left:2px solid #3c5665}
#changes p{margin-top:5px;font-size:14px}
#trend{display:block;width:100%;min-width:690px;height:auto;max-height:275px}
#trend path{fill:none}#trend text{font-size:14px;fill:var(--dim)}#trend g{cursor:pointer}
#trendkey{font-size:14px}#trendkey .miss,#trendkey .ok{font-weight:600}
footer{font-size:14px}footer p{margin-bottom:7px}footer div{gap:16px}
@media(max-width:1120px){article>div{padding:6px 8px}article h3{font-size:14px}.metrics{font-size:12px!important}#shots{gap:7px}#changes{gap:7px}}
@media(max-width:920px){#shots{grid-template-columns:repeat(2,minmax(0,1fr))}#changes{grid-template-columns:1fr;gap:12px}#rail{min-width:100%;order:3}#clock{margin-left:auto}#timing{gap:6px}#windows{gap:5px}.switch,.switch select{font-size:13px}}
@media(max-width:640px){.tabs button,select,button{font-size:12px;padding:5px 7px}#rail button{font-size:11px}#rail{gap:3px}#windows{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));width:100%}#windows button{padding:5px 1px;font-size:11px}#lead{font-size:14px}#shots{gap:6px}article h3{font-size:13px}article>div{display:block;padding:4px 5px}article .metrics{display:block;font-size:11px!important}.legend{gap:6px;font-size:12px}#stamp{font-size:13px}h2{font-size:18px}td,th{padding:6px 9px}td button{padding:3px 5px;min-width:50px}#tools{font-size:12px}.switch{gap:5px}}

article:first-child{background:#192b3a;color:#c3d8ed}
article:first-child canvas{cursor:zoom-in}
button[data-action=gained],.gained{color:var(--a);border-color:#3c7566}
button[data-action=miss],.absent{color:var(--b);border-color:#7a6345}
button[data-action=lost],.lost{color:#ff9a9c;border-color:#904848}
#goto{display:flex;gap:6px;flex-wrap:wrap;align-items:center}
#goto button{font-size:13px}
#sample{font-weight:600;color:var(--ink)}
dialog{background:var(--panel);color:var(--ink);width:min(94vw,112vh,1110px);border:1px solid var(--line);border-radius:13px;padding:14px}
dialog::backdrop{background:#070e17c9}dialog img{display:block;width:100%;margin:11px 0}
#widebar{font-size:14px}
@media(max-width:640px){#goto button{font-size:12px}}
</style>
</head>
<body>
<header>
<h1><span>V4</span>大右转时，哪些车重新匹配上了？</h1>
<nav><a id="video" href="comparison.mp4">主候选慢放视频 ↗</a><a id="contact" href="comparison.png">新增与失配示例 ↗</a><a href="../../v4-trace-20261214/viewer/index.html">上轮的生成过程 ↗</a></nav>
</header>
<p id="lead"></p>
<div id="control">
<div class="row">
<div id="windows" class="tabs" aria-label="大右转窗口"></div>
<div class="switch">
<small>后四帧</small><div id="goto"></div>
<label for="trial">本轮候选</label><select id="trial"></select>
</div>
</div>
<div id="timing" class="inline"><button id="play">慢放</button><div id="rail" class="tabs" aria-label="目标时间，单位秒"></div><output id="clock"></output></div>
<div class="row"><p id="stamp"></p><span id="state" role="status"></span></div>
<div id="tools" class="row">
<div class="inline"><div id="zoom" class="tabs" aria-label="同步放大"></div>
<button id="overlay" aria-pressed="true">检测框</button><span id="position" class="dim"></span></div>
<span class="dim">点宽图单独查看。点未来画面同步放大。用 ← → 键逐帧查看。</span>
</div>
</div>
<figure>
<dialog id="widebox"><div id="widebar" class="row"><strong id="widecaption"></strong><button id="close">关闭</button></div>
<div id="extra" hidden><p id="earlier"></p><img id="extraimage" alt="截止前的相邻实拍宽图"></div>
<p id="cutlabel"></p>
<img id="wideimage" alt="截止时刻的前视宽图">
<p>原始宽图为 832 × 256 像素。中央 448 列是当前前视输入。两侧各多保留 192 列。车辆在转弯时可能离开或进入中央画面。</p>
</dialog><div id="shots" data-ready="no"></div>
<div class="legend">
<span class="ref">┄ 实拍框位置</span><span class="ok">━ 已匹配的检测框</span><span class="miss">━ 未匹配的检测框</span>
<span class="dim">右上角按整帧计数。框与指标都来自放大前的画面。</span>
</div>
<figcaption>图 1　左上是固定的历史输入。其余五格对应同一目标时刻。先看两版草稿中的位置差别，再核对下排的车身与实拍。宽图中的橙框标注本轮位置或宽度发生调整的历史框。</figcaption>
<p id="sample"></p><p id="method" class="note"></p>
</figure>
<div id="focus">
<div class="row"><h3>实拍框逐个核对</h3><small class="dim">编号只在当前帧有效。点编号放大该位置。</small></div>
<div class="table" id="object"><table><thead></thead><tbody></tbody></table></div>
<p class="note">交并比是两框重叠面积除以总覆盖面积。达到 0.50 才能配对。匹配时显示配对交并比。失配时显示与全部检出框的最大交并比。数值按原始精度判断，显示时保留三位小数。</p>
</div>
<section>
<div class="row"><h2>哪些车辆的运动估计变了？</h2><small class="dim">当前窗口 · 草稿投影 · 单位为像素</small></div>
<div class="table" id="tracks"><table>
<thead><tr><th>截止宽图编号</th><th>自适应版中心横坐标</th><th>新版中心横坐标</th><th>自适应版框宽</th><th>新版框宽</th><th>新版横向位置</th></tr></thead>
<tbody></tbody></table></div>
<p class="note">编号对应截止宽图的橙框。表内只列出新版新增或修改了位置、宽度的历史轨迹。自适应版没有同一历史框时写“无对应”。预测画面左侧为 0，右侧为 447。框宽按裁剪前计算。历史编号与实拍编号独立，无法证明车辆身份。</p>
</section>
<section>
<div class="row"><h2>后四帧的匹配变化</h2><small class="dim">5 窗合计 · +0.5 至 +0.8 秒 · 60 个实拍检测框</small></div>
<div id="changes"></div>
<p class="note">按同一实拍框逐个比较。丢失表示前者匹配、后者失配。新增表示前者失配、后者匹配。两者均未匹配时记为仍失配。失配可能来自位置偏差、外观变化或检测器漏检。</p>
<div class="table" id="targets"><table>
<thead><tr><th>生成画面核验</th><th>后四帧匹配</th><th>末帧匹配</th><th>严格末帧匹配</th><th>连续匹配</th><th>后四帧查准率</th></tr></thead>
<tbody></tbody></table></div>
<p class="note">表 1　严格匹配把交并比门槛从 0.50 提到 0.60。连续匹配要求相邻帧都能找到同一参考轨迹。查准率是匹配框数除以检出框数。此表只检查车辆，不代表整体验收。</p>
</section>
<section>
<div class="row"><h2>五个窗口的车辆匹配数</h2><small class="dim">共 40 个时刻 · 115 个实拍检测框 · 时间单位秒</small></div>
<figure>
<div class="legend" id="trendkey"></div>
<div class="table"><svg id="trend" viewBox="0 0 1000 223" aria-label="每个时刻的实拍车辆框匹配比例" role="img"></svg></div>
<figcaption>图 2　看两条线从什么时候开始分开。每个时刻用匹配框数除以五窗实拍框总数。分母随时刻变化，见下表。点图可切换时间。</figcaption>
</figure>
<div class="table" id="summary"><table><thead></thead><tbody></tbody></table></div>
<p class="note">表 2　每格显示匹配框数与实拍框数。点击表格中的时间列可回到同一时刻。按框合计，同一辆车可能在多帧中重复计数。</p>
</section>
<footer>
<p><strong>来源与限制</strong>　comma2k19 单前视开发录像。5 个窗口来自 4 趟行程。每窗仅计截止后 8 帧，间隔约 0.1 秒。截止宽图为 832 × 256 像素。未来画面为 448 × 256 像素。页面使用无损 RGB。实拍只用于核验。实拍路径和驾驶请求可能不同。</p>
<p>YOLOv5s 是自动识别车辆的检测器。保留分数至少 0.35 的汽车、卡车和公交车框。每个框只配一次。这里没有人工确认的车辆身份。5 窗结果不足以证明整体通过验收。</p>
<div id="files"><strong>原始评分记录</strong></div>
</footer>
<script id="payload" type="application/json">@@DATA@@</script>
<script>
'use strict';
const data=JSON.parse(document.getElementById('payload').textContent);
const $=id=>document.getElementById(id);
$('video').textContent=data.arms[0]+' 慢放视频 ↗';
const keys=Object.keys(data.cases), all=Object.values(data.cases);
let key='curve-05', t=7, z=1, cx=224, cy=128, show=true, ticket=0, timer=null, pending=[];
const trial=()=>$('trial').value,base=()=>'adaptive',updated=()=>'draft_'+trial();
const methods={crossing:'根据历史位置与框大小，修正横穿车辆的运动。',expand:'在横穿修正的基础上，调整近车的框大小。',arrival:'再读一帧历史图，检查刚进入视野的车辆。',radial:'用估计的接近速度修正新进车辆的位置与大小。',tangent:'用估计的接近速度修正新进车辆的位置，保留原框宽度估计。',local:'调整新进车辆位置，在局部保留它的外观。'};
methods.cruise='修正横穿车辆与新进车辆的位置，并对路面和其他背景分别调整草稿的保留比例。';
const cols=()=>['wide','draft',updated(),base(),trial(),'truth'];
const src=(k,a,i)=>'frames/'+k+'-'+a+'-'+(a==='wide'?0:i+1)+'.png';
let selected=null;
const focus={'curve-01':[392,125],'curve-03':[149,114],'curve-05':[178,125],'curve-07':[334,123],'curve-09':[332,126]};
const stamp=i=>'+0.'+(i+1);
const set=(el,a,b)=>{el.setAttribute('aria-pressed',String(a===b))};
function button(text,fn){const b=document.createElement('button');b.textContent=text;b.onclick=fn;return b;}
function count(f){return f.mapping.filter(x=>x!==null).length;}
function actions(){return data.cases[key];}
for(const k of keys)$('windows').append(button(k,()=>{stop();key=k;[cx,cy]=focus[k];render()}));
for(const a of data.arms)$('trial').append(new Option(a,a));
for(let i=0;i<8;i++)$('rail').append(button(stamp(i),()=>seek(i)));
for(const s of [1,2,4])$('zoom').append(button(s===1?'整帧':s+' 倍',()=>{stop();z=s;draw()}));
for(const [name,v] of Object.entries(data.evidence)){
 const a=document.createElement('a');a.href='../../'+v.file;a.textContent=data.names[name]+(data.arms.length>1&&name!=='draft'&&name!=='adaptive'?' · '+name.replace(/^draft_/,''):'')+' ↗';$('files').append(a);
}
const panels=Array.from({length:6},(_,index)=>{
 const p=document.createElement('article'),title=document.createElement('h3'),metric=document.createElement('span');
 const bar=document.createElement('div'),canvas=document.createElement('canvas');
 metric.className='metrics';bar.append(title,metric);
 canvas.width=index?448:832;canvas.height=index?256:475;canvas.setAttribute('role','img');
 p.append(bar,canvas);$('shots').append(p);
 canvas.onclick=e=>{
  if($('shots').dataset.ready!=='yes')return;
  stop();
  if(index===0){
   const info=actions().extra[trial()];
   $('widecaption').textContent=key+'　·　'+actions().day+'　·　历史输入';
   $('cutlabel').textContent='截止原帧 '+actions().cut;
   $('extra').hidden=!info;
   if(info){
    $('earlier').textContent='上一原帧 '+info.frame+'　·　早 '+info.ms.toFixed(1)+' 毫秒　·　对照右边缘的车辆';
    $('extraimage').src=src(key,'extra',-1);
   }
   $('wideimage').src=pending[0].src;$('widebox').showModal();return;
  }
  const box=canvas.getBoundingClientRect(),[x,y,w,h]=viewport();
  cx=x+w*(e.clientX-box.left)/box.width;cy=y+h*(e.clientY-box.top)/box.height;
  if(z===1)z=2;
  draw();
 };
 return {p,title,metric,canvas};
});
function seek(i){stop();t=(i+8)%8;render();}
function stop(){clearInterval(timer);timer=null;$('play').textContent='慢放';}
$('play').onclick=()=>{
 if(timer)return stop();
 $('play').textContent='暂停';
 function next(){if($('shots').dataset.ready==='yes'){t=(t+1)%8;render()}}
 next();timer=setInterval(next,600);
};
$('trial').onchange=()=>{stop();render()};
$('close').onclick=()=>$('widebox').close();
$('overlay').onclick=()=>{show=!show;draw()};
window.addEventListener('keydown',e=>{
 if(e.target.tagName==='SELECT'||e.altKey||e.ctrlKey||e.metaKey)return;
 if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();seek(t+(e.key==='ArrowRight'?1:-1));}
 if(e.key==='Escape'){stop();z=1;draw();}
});
function viewport(){
 const w=448/z,h=256/z;
 return [Math.round(Math.max(0,Math.min(448-w,cx-w/2))),Math.round(Math.max(0,Math.min(256-h,cy-h/2))),w,h];
}
function draw(){
 if($('shots').dataset.ready!=='yes')return;
 const [x,y,w,h]=viewport(),c=actions();
 Array.from($('zoom').children).forEach((b,i)=>set(b,2**i,z));set($('overlay'),show,true);
 $('position').textContent=z===1?'448 × 256 像素':'横向 '+x+'–'+(x+w-1)+' · 纵向 '+y+'–'+(y+h-1)+' 像素';
 cols().forEach((name,i)=>{
  const {canvas}=panels[i],ctx=canvas.getContext('2d');
  ctx.imageSmoothingEnabled=false;
  if(name==='wide'){
   ctx.fillStyle='#12212d';ctx.fillRect(0,0,832,475);
   ctx.drawImage(pending[i],0,103);
   ctx.fillStyle='#c8dae9';ctx.font='26px "Noto Sans CJK SC",sans-serif';ctx.textAlign='center';
   ctx.fillText('左侧 192 列',96,64);ctx.fillText('中央前视 448 列',416,64);ctx.fillText('右侧 192 列',736,64);
   ctx.fillText('832 × 256 像素　·　固定输入　·　点按放大',416,426);
   ctx.setLineDash([7,6]);ctx.lineWidth=2;ctx.strokeStyle='#ffffffcf';
   for(const u of [192,640]){ctx.beginPath();ctx.moveTo(u,75);ctx.lineTo(u,374);ctx.stroke()}
   if(show)c.trajectories[trial()].forEach((track,h)=>{
    const [x1,y1,x2,y2]=track.box;
    ctx.setLineDash([]);ctx.strokeStyle='#ffb555';ctx.lineWidth=3;
    ctx.strokeRect(x1,103+y1,x2-x1,y2-y1);
    const xx=Math.max(2,Math.min(x1,784)),yy=103+y1-35;
    ctx.fillStyle='#ffb555';ctx.fillRect(xx,yy,46,33);ctx.fillStyle='#241812';
    ctx.font='bold 25px sans-serif';ctx.fillText('H'+(h+1),xx+23,yy+26);
   });
   return;
  }
  ctx.drawImage(pending[i],x,y,w,h,0,0,448,256);
  if(!show)return;
  function box(b,color,dash){
   ctx.lineWidth=dash?1.6:2;ctx.strokeStyle=color;ctx.setLineDash(dash?[5,3]:[]);
   ctx.strokeRect((b[0]-x)*z,(b[1]-y)*z,(b[2]-b[0])*z,(b[3]-b[1])*z);
  }
  if(name!=='truth'){
   const frame=c.arms[name][t];
   frame.boxes.forEach((b,q)=>box(b,frame.mapping.includes(q)?'#70ffbe':'#ffb555',false));
  }
  c.real[t].forEach((b,j)=>{
   box(b,selected===j?'#fff49d':'#a7d0ff',true);
   if(name==='truth'){
    const px=Math.max(0,Math.min(428,Math.round((b[0]-x)*z))), py=Math.max(0,Math.round((b[1]-y)*z)-21);
    if(b[2]<x||b[0]>x+w||b[3]<y||b[1]>y+h)return;
    ctx.fillStyle='#0c263e';ctx.fillRect(px,py,19,20);ctx.font='bold 15px sans-serif';ctx.fillStyle='#f6fcff';ctx.fillText(j+1,px+5,py+15);
   }
  });
 });
}
function cells(parent,values,tag='td'){
 const tr=document.createElement('tr');
 for(const v of values){
  const td=document.createElement(tag);
  if(v instanceof Node)td.append(v);else td.textContent=v;
  tr.append(td);
 }
 parent.append(tr);return tr;
}
function trend(){
 const x=i=>78+124*i,y=v=>17+164*(1-v);
 let svg='<rect x="'+(x(t)-46)+'" y="10" width="92" height="178" rx="4" fill="#162e3e"/>';
 for(const n of [0,25,50,75,100]){
  const v=y(n/100);
  svg+='<path d="M60 '+v+'H985" stroke="#334755"/><text x="50" y="'+(v+5)+'" text-anchor="end">'+n+'%</text>';
 }
 let legend='';
 for(const a of [base(),trial()]){
  const color=a===trial()?'#8bead0':'#ffd09a',points=[],part=[];
  for(let i=0;i<8;i++){
   const n=all.reduce((v,w)=>v+w.real[i].length,0),m=all.reduce((v,w)=>v+count(w.arms[a][i]),0);
   points.push([x(i),y(m/n)]);part.push(100*m/n);
  }
  const baseLine=a===base();
  svg+='<polyline fill="none" stroke-width="2.4" stroke="'+color+'" points="'+points.map(p=>p.join(',')).join(' ')+'" '+(baseLine?'stroke-dasharray="6 5"':'')+'/>';
  for(const [xx,yy] of points)svg+='<circle cx="'+xx+'" cy="'+yy+'" r="'+(baseLine?5:3)+'" fill="'+(baseLine?'#0b131b':color)+'" stroke="'+color+'" stroke-width="2"/>';
  legend+='<span class="'+(baseLine?'miss':'ok')+'">'+(baseLine?'┄ ':'━ ')+data.names[a]+'　'+part[t].toFixed(1)+'%</span>';
 }
 for(let i=0;i<8;i++){
  svg+='<g><text x="'+x(i)+'" y="209" text-anchor="middle">'+stamp(i)+'</text><rect x="'+(x(i)-58)+'" y="3" width="116" height="214" fill="transparent"/></g>';
 }
 $('trend').innerHTML=svg;
 $('trendkey').innerHTML='<span>实拍框匹配比例　'+stamp(t)+' 秒</span>'+legend;
 $('trend').querySelectorAll('g').forEach((g,i)=>g.onclick=()=>{seek(i);$('control').scrollIntoView()});
}
function state(w,i,j,a=base(),b=trial()){
 const prev=w.arms[a][i].mapping[j]!==null,now=w.arms[b][i].mapping[j]!==null;
 return prev?(now?'retained':'lost'):(now?'gained':'absent');
}
const labels={retained:'保留',gained:'新增',lost:'丢失',absent:'仍失配'};
function marker(label){
 const item=document.createElement('span');item.className=label;item.textContent=labels[label];return item;
}
function focusOn(k,i,j){
 stop();key=k;t=i;
 const b=actions().real[t][j];
 cx=(b[0]+b[2])/2;cy=(b[1]+b[3])/2;
 z=b[2]-b[0]<85&&b[3]-b[1]<55?4:2;
 render(j);$('control').scrollIntoView();
}
function jumpMenu(){
 const target=$('goto');target.replaceChildren();
 const ordered=['curve-05','curve-07','curve-01','curve-03','curve-09'];
 const links={gained:[],absent:[],lost:[]};
 for(let i=7;i>=4;i--)for(const k of ordered){
  const w=data.cases[k];
  w.real[i].forEach((_,j)=>{
   const field=state(w,i,j);if(field in links)links[field].push([k,i,j]);
  });
 }
 for(const [kind,rows] of Object.entries(links)){
  const index=rows.findIndex(([k,i,j])=>key===k&&t===i&&j===selected);
  const b=button(labels[kind]+' '+rows.length+(rows.length?' ↗':''),()=>focusOn(...rows[(index+1)%rows.length]));
  b.dataset.action=kind==='absent'?'miss':kind;b.disabled=!rows.length;
  b.title='循环查看五窗后四帧的'+labels[kind]+'框';target.append(b);
 }
}
function explain(){
 const arms=cols().slice(1,5), c=actions();
 $('contact').href=trial()===data.arms[0]?'comparison.png':'comparison-'+trial()+'.png';
 jumpMenu();
 const tracks=$('tracks').querySelector('tbody');tracks.replaceChildren();
 c.trajectories[trial()].forEach((m,j)=>{
  const a=m.prev?.[t],b=m.now[t],l=b.x-b.width/2,r=b.x+b.width/2;
  const label=r<=0?'左侧出画':l>=448?'右侧出画':l<0?'左侧部分出画':r>448?'右侧部分出画':'横向完整';
  cells(tracks,['H'+(j+1),a?a.x.toFixed(1):'无对应',b.x.toFixed(1),a?a.width.toFixed(1):'无对应',b.width.toFixed(1),label]);
 });
 if(!tracks.children.length)cells(tracks,['本窗没有符合条件的历史轨迹。']).cells[0].colSpan=6;
 const extra=c.extra[trial()];
 $('method').textContent='草稿由历史前视画面和预测轨迹计算。'+(methods[trial()]||'')+(extra?'本窗另检查了截止前 '+extra.ms.toFixed(1)+' 毫秒的原帧 '+extra.frame+'。点击宽图可对照。':'')+'两版生成均经过 FlashRender 和 Wan 解码。上方按钮可定位后四帧的新增、仍失配或丢失框。';
 $('sample').textContent=selected===null?'':key+' · '+stamp(t)+' 秒 · 实拍框 '+(selected+1)+' · '+labels[state(c,t,selected)]+'。黄色虚线标出这个框。';
 const table=$('object').querySelector('table');
 table.tHead.replaceChildren();table.tBodies[0].replaceChildren();
 cells(table.tHead,['实拍位置','生成变化',...arms.map(a=>data.names[a])],'th');
 if(!c.real[t].length){
  const tr=cells(table.tBodies[0],['这一帧没有实拍检测框，无法计算召回率。']);
  tr.cells[0].colSpan=6;
 }
 c.real[t].forEach((b,j)=>{
  const pick=button('框 '+(j+1)+' ↗',()=>focusOn(key,t,j));
  const fields=arms.map(a=>{
   const s=document.createElement('span'),f=c.arms[a][t],q=f.mapping[j];
   s.textContent=f.iou[j]===null?'整帧未检出':(q===null?'失配 ':'匹配 ')+f.iou[j].toFixed(3);
   s.className=q===null?'miss':'ok';return s;
  });
  const tr=cells(table.tBodies[0],[pick,marker(state(c,t,j)),...fields]);tr.classList.toggle('focus',selected===j);
 });
 const changes=$('changes');changes.replaceChildren();
 for(const [a,b] of [['draft',updated()],[updated(),trial()],[base(),trial()]]){
  let keep=0,loss=0,add=0;
  for(const w of all)for(let i=4;i<8;i++)w.real[i].forEach((_,j)=>{
   const was=w.arms[a][i].mapping[j]!==null,now=w.arms[b][i].mapping[j]!==null;
   if(was&&now)keep++;if(was&&!now)loss++;if(!was&&now)add++;
  });
  const div=document.createElement('div'),title=document.createElement('h3'),txt=document.createElement('p');
  title.textContent=data.names[a]+' 与 '+data.names[b];
  txt.innerHTML='保留 '+keep+' 框　<span class="miss">丢失 '+loss+' 框</span>　<span class="ok">新增 '+add+' 框</span>　仍失配 '+(60-keep-loss-add)+' 框';
  div.append(title,txt);changes.append(div);
 }
 const summary=$('summary').querySelector('table');
 trend();
 summary.tHead.replaceChildren();summary.tBodies[0].replaceChildren();
 cells(summary.tHead,['阶段或模型',...Array.from({length:8},(_,i)=>stamp(i)),'后四帧'],'th');
 const end={};
 for(const a of arms){
  let late=0;
  const items=Array.from({length:8},(_,i)=>{
   const n=all.reduce((v,w)=>v+w.real[i].length,0),m=all.reduce((v,w)=>v+count(w.arms[a][i]),0);
   if(i>=4)late+=m;if(i===7)end[a]=m;
   const b=button(m+' / '+n,()=>{seek(i);$('control').scrollIntoView()});
   b.title=data.names[a]+' '+stamp(i)+' 秒';set(b,t,i);return b;
  });
  const tr=cells(summary.tBodies[0],[data.names[a],...items,late+' / 60']);
  tr.classList.toggle('focus',a===trial());
 }
 const total=(a)=>all.reduce((n,w)=>n+w.arms[a].slice(4).reduce((q,f)=>q+count(f),0),0);
 const predicted=all.reduce((n,w)=>n+w.arms[trial()].slice(4).reduce((q,f)=>q+f.boxes.length,0),0);
 const scores=$('targets').querySelector('tbody');scores.replaceChildren();
 const checks=data.stats[trial()];
 for(const a of [base(),trial()]){
  const v=data.stats[a];
  if(v.late!==total(a)||v.end!==end[a])throw Error('summary mismatch');
  cells(scores,[data.names[a],v.late+' / 60',v.end+' / 14',v.strict+' / 14',
   v.continuous===null?'未测':v.continuous+' / 37',v.predicted?(100*v.late/v.predicted).toFixed(1)+'%':'未测']);
 }
 cells(scores,['门槛','> 30 / 60','> 7 / 14','≥ 5 / 14','≥ 19 / 37','≥ 60%']);
 const gates=[checks.late>30,checks.end>7,checks.strict>=5,checks.continuous===null?null:checks.continuous>=19,checks.predicted>0&&checks.late*5>=checks.predicted*3];
 cells(scores,['新版结果',...gates.map(v=>{const s=document.createElement('span');s.className=v?'ok':'miss';s.textContent=v===null?'未测':v?'通过':'未通过';return s})]);
 const change=(p,q,n)=>p===q?'仍为 <b>'+q+'/'+n+'</b>':'从 '+p+'/'+n+' 变为 <b>'+q+'/'+n+'</b>';
 $('lead').innerHTML='5 个大右转。后四帧匹配'+change(total(base()),total(trial()),60)+'。末帧匹配'+change(end.adaptive,end[trial()],14)+'。新版后四帧共检出 '+predicted+' 框，其中 '+(predicted-total(trial()))+' 框未配对。';
}
async function render(j=null){
 selected=j;
 const current=++ticket,c=actions(),sequence=cols();
 $('shots').dataset.ready='no';$('state').textContent='正在载入同一时刻的画面';
 Array.from($('windows').children).forEach((b,i)=>set(b,key,keys[i]));
 Array.from($('rail').children).forEach((b,i)=>set(b,i,t));
 $('clock').textContent=stamp(t)+' 秒';
 $('stamp').textContent=key+'　·　'+c.day+'　·　截止原帧 '+c.cut+' → 目标原帧 '+c.targets[t]+'　·　实际间隔 '+c.ms[t].toFixed(1)+' 毫秒　·　请求右转 '+c.request[t].toFixed(2)+'°';
 explain();
 try{
  const images=await Promise.all(sequence.map(name=>new Promise((resolve,reject)=>{
   const img=new Image();img.onload=()=>img.naturalWidth===(name==='wide'?832:448)&&img.naturalHeight===256?resolve(img):reject(name);
   img.onerror=()=>reject(name);img.src=src(key,name,t);
  })));
  if(current!==ticket)return;
  pending=images;
  sequence.forEach((a,i)=>{
   const p=panels[i],n=c.real[t].length;
   p.title.textContent=data.names[a];p.p.dataset.name=a;
   p.canvas.setAttribute('aria-label',data.names[a]+' '+key+' '+(a==='wide'?'截止帧':stamp(t)+' 秒'));
   if(a==='wide')p.metric.textContent='原帧 '+c.cut+'　固定';
   else if(a==='truth')p.metric.textContent='检测到 '+n+' 框';
   else{
    const f=c.arms[a][t];
    p.metric.textContent=(n?'匹配 '+count(f)+' / '+n:'实拍无框')+'　检出 '+f.boxes.length+' 框';
   }
  });
  $('state').textContent='';$('shots').dataset.ready='yes';draw();
 }catch(err){if(current===ticket){stop();$('state').textContent='文件缺失或尺寸有误，请核对 '+err;}}
}
[cx,cy]=focus[key];render();
</script>
</body>
</html>
