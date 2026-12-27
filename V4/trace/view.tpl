<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark">
<title>V4 · 大右转车辆核验</title>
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
</style>
</head>
<body>
<header>
<h1><span>V4</span>大右转时，车辆在哪里失配？</h1>
<nav><a href="comparison.png">五窗末帧图 ↗</a><a href="../../v4-region-20261214/viewer/index.html">上一轮的 47 窗 ↗</a></nav>
</header>
<p id="lead"></p>
<div id="control">
<div class="row">
<div id="windows" class="tabs" aria-label="大右转窗口"></div>
<div class="switch">
<label for="base">V4 对照</label><select id="base"><option value="region">分区域</option><option value="zero">关控制</option></select>
<label for="trial">本轮候选</label><select id="trial"></select>
</div>
</div>
<div id="timing" class="inline"><button id="play">慢放</button><div id="rail" class="tabs" aria-label="目标时间，单位秒"></div><output id="clock"></output></div>
<div class="row"><p id="stamp"></p><span id="state" role="status"></span></div>
<div id="tools" class="row">
<div class="inline"><div id="zoom" class="tabs" aria-label="同步放大"></div>
<button id="overlay" aria-pressed="true">检测框</button><span id="position" class="dim"></span></div>
<span class="dim">点任一画面同步放大。用 ← → 键逐帧查看。</span>
</div>
</div>
<figure>
<div id="shots" data-ready="no"></div>
<div class="legend">
<span class="ref">┄ 实拍框位置</span><span class="ok">━ 已匹配的检测框</span><span class="miss">━ 未匹配的检测框</span>
<span class="dim">右上角按整帧计数。放大只改变显示范围。</span>
</div>
<figcaption>图 1　先比较上排的车辆轮廓，再对照下排实拍。Wan 直接往返只把草稿压缩再解码。FlashRender 读取草稿的压缩特征，生成未来画面。两条路径都使用 Wan 解码器。</figcaption>
<p id="method" class="note"></p>
</figure>
<div id="focus">
<div class="row"><h3>实拍框逐个核对</h3><small class="dim">编号只在当前帧有效。点编号放大该位置。</small></div>
<div class="table" id="object"><table><thead></thead><tbody></tbody></table></div>
<p class="note">交并比是两框重叠面积除以总覆盖面积。达到 0.50 才能配对。匹配时显示配对交并比。失配时显示与全部检出框的最大交并比。数值按原始精度判断，显示时保留三位小数。</p>
</div>
<section>
<div class="row"><h2>后四帧的匹配变化</h2><small class="dim">5 窗合计 · +0.5 至 +0.8 秒 · 60 个实拍检测框</small></div>
<div id="changes"></div>
<p class="note">这里逐个比较同帧实拍框。丢失表示前一组匹配，后一组失配。新增表示反过来。候选与对照是并列实验。失配可能来自位置偏差、外观变化或检测器漏检。</p>
</section>
<section>
<div class="row"><h2>五个窗口的车辆匹配数</h2><small class="dim">共 40 个时刻 · 115 个实拍检测框 · 时间单位秒</small></div>
<figure>
<div class="legend" id="trendkey"></div>
<div class="table"><svg id="trend" viewBox="0 0 1000 223" aria-label="每个时刻的实拍车辆框匹配比例" role="img"></svg></div>
<figcaption>图 2　看两条线从什么时候开始分开。每个时刻用匹配框数除以五窗实拍框总数。分母随时刻变化，见下表。点图可切换时间。</figcaption>
</figure>
<div class="table" id="summary"><table><thead></thead><tbody></tbody></table></div>
<p class="note">表 1　每格显示匹配框数与实拍框数。点击表格中的时间列可回到同一时刻。按框合计，同一辆车可能在多帧中重复计数。</p>
</section>
<footer>
<p><strong>来源与限制</strong>　comma2k19 单前视开发录像。5 个窗口来自 4 趟行程。每窗仅计截止后 8 帧，间隔约 0.1 秒。画面为 448 × 256 像素的无损 RGB 导出。实拍只用于核验。实拍路径和驾驶请求可能不同。</p>
<p>YOLOv5s 是自动识别车辆的检测器。保留分数至少 0.35 的汽车、卡车和公交车框。每个框只配一次。这里没有人工确认的车辆身份。5 窗结果不足以证明整体通过验收。</p>
<div id="files"><strong>原始评分记录</strong></div>
</footer>
<script id="payload" type="application/json">@@DATA@@</script>
<script>
'use strict';
const data=JSON.parse(document.getElementById('payload').textContent);
const $=id=>document.getElementById(id);
const keys=Object.keys(data.cases), all=Object.values(data.cases);
let key=keys[0], t=7, z=1, cx=224, cy=128, show=true, ticket=0, timer=null, pending=[];
const trial=()=>$('trial').value,base=()=>$('base').value;
const methods={adaptive:'依据截止帧的纹理和预计转向幅度调整修正强度。',object:'只在历史车辆轨迹附近加强草稿特征。',guided:'优先保留历史车辆，再按局部纹理调整背景。',preserve:'同时加强草稿中的车辆和大部分背景。',project:'把几何信息加入目标特征，再按位置调节保留强度。',balance:'分开修正车辆和背景，增加背景几何细节。',detail:'分开修正车辆和背景，降低背景修正强度。'};
const cols=()=>['draft','wan',base(),'anchor',trial(),'truth'];
const focus={'curve-01':[392,125],'curve-03':[149,114],'curve-05':[178,125],'curve-07':[334,123],'curve-09':[332,126]};
const stamp=i=>'+0.'+(i+1);
const set=(el,a,b)=>{el.setAttribute('aria-pressed',String(a===b))};
function button(text,fn){const b=document.createElement('button');b.textContent=text;b.onclick=fn;return b;}
function count(f){return f.mapping.filter(x=>x!==null).length;}
function actions(){return data.cases[key];}
for(const k of keys)$('windows').append(button(k,()=>{stop();key=k;[cx,cy]=focus[k];render()}));
for(const a of data.arms)$('trial').append(new Option(data.names[a]===a?a:data.names[a]+' · '+a,a));
for(let i=0;i<8;i++)$('rail').append(button(stamp(i),()=>seek(i)));
for(const s of [1,2,4])$('zoom').append(button(s===1?'整帧':s+' 倍',()=>{stop();z=s;draw()}));
for(const [name,v] of Object.entries(data.evidence)){
 const a=document.createElement('a');a.href='../../'+v.file;a.textContent=data.names[name]+' ↗';$('files').append(a);
}
const panels=Array.from({length:6},()=>{
 const p=document.createElement('article'),title=document.createElement('h3'),metric=document.createElement('span');
 const bar=document.createElement('div'),canvas=document.createElement('canvas');
 metric.className='metrics';bar.append(title,metric);
 canvas.width=448;canvas.height=256;canvas.setAttribute('role','img');
 p.append(bar,canvas);$('shots').append(p);
 canvas.onclick=e=>{
  if($('shots').dataset.ready!=='yes')return;
  stop();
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
$('base').onchange=$('trial').onchange=()=>{stop();render()};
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
   box(b,'#a7d0ff',true);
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
function explain(){
 const arms=cols().slice(0,5), c=actions();
 const description=methods[trial().replace(/^dev_/,'')]||'';
 const policy=c.controls[trial()];
 const kind=policy?'从历史画面完整推理':'中间特征回放，仅供诊断';
 const detail=trial()==='adaptive'&&policy?' 本窗在上方 160 行提取到 '+policy.corners+' 个角点，'+(policy.corners<70?'少于':'达到或超过')+' 70 个，使用'+(policy.route==='detail'?'细节':'平衡')+'修正。转向权重为 '+(100*policy.gain).toFixed(1)+'%。':'';
 $('method').textContent=trial()+'　·　'+kind+'。'+description+detail;
 const table=$('object').querySelector('table');
 table.tHead.replaceChildren();table.tBodies[0].replaceChildren();
 cells(table.tHead,['实拍位置',...arms.map(a=>data.names[a])],'th');
 if(!c.real[t].length){
  const tr=cells(table.tBodies[0],['这一帧没有实拍检测框，无法计算召回率。']);
  tr.cells[0].colSpan=6;
 }
 c.real[t].forEach((b,j)=>{
  const pick=button('框 '+(j+1)+' ↗',()=>{stop();cx=(b[0]+b[2])/2;cy=(b[1]+b[3])/2;z=b[2]-b[0]<85&&b[3]-b[1]<55?4:2;draw();$('control').scrollIntoView()});
  const fields=arms.map(a=>{
   const s=document.createElement('span'),f=c.arms[a][t],q=f.mapping[j];
   s.textContent=f.iou[j]===null?'整帧未检出':(q===null?'失配 ':'匹配 ')+f.iou[j].toFixed(3);
   s.className=q===null?'miss':'ok';return s;
  });
  cells(table.tBodies[0],[pick,...fields]);
 });
 const changes=$('changes');changes.replaceChildren();
 for(const [a,b] of [['draft','wan'],['wan',base()],[base(),trial()]]){
  let keep=0,loss=0,add=0;
  for(const w of all)for(let i=4;i<8;i++)w.real[i].forEach((_,j)=>{
   const was=w.arms[a][i].mapping[j]!==null,now=w.arms[b][i].mapping[j]!==null;
   if(was&&now)keep++;if(was&&!now)loss++;if(!was&&now)add++;
  });
  const div=document.createElement('div'),title=document.createElement('h3'),txt=document.createElement('p');
  title.textContent=data.names[a]+' 与 '+data.names[b];
  txt.innerHTML='保留 '+keep+' 框　<span class="miss">丢失 '+loss+' 框</span>　<span class="ok">新增 '+add+' 框</span>';
  div.append(title,txt);changes.append(div);
 }
 const summary=$('summary').querySelector('table');
 trend();
 summary.tHead.replaceChildren();summary.tBodies[0].replaceChildren();
 cells(summary.tHead,['阶段或模型',...Array.from({length:8},(_,i)=>stamp(i)),'后四帧'],'th');
 const end={};
 for(const a of Object.keys(data.evidence)){
  let late=0;
  const items=Array.from({length:8},(_,i)=>{
   const n=all.reduce((v,w)=>v+w.real[i].length,0),m=all.reduce((v,w)=>v+count(w.arms[a][i]),0);
   if(i>=4)late+=m;if(i===7)end[a]=m;
   const b=button(m+' / '+n,()=>{if(data.arms.includes(a))$('trial').value=a;if(a==='zero'||a==='region')$('base').value=a;seek(i);$('control').scrollIntoView()});
   b.title=data.names[a]+' '+stamp(i)+' 秒';set(b,t,i);return b;
  });
  const tr=cells(summary.tBodies[0],[data.names[a],...items,late+' / 60']);
  tr.classList.toggle('focus',a===trial());
 }
 $('lead').innerHTML='末帧共 14 个实拍框。草稿匹配 '+end.draft+' 个，Wan 往返匹配 '+end.wan+' 个，'+data.names[base()]+' 匹配 '+end[base()]+' 个。<b>'+data.names[trial()]+'匹配 '+end[trial()]+' 个</b>。V3 匹配 '+end.anchor+' 个。';
}
async function render(){
 const current=++ticket,c=actions(),sequence=cols();
 $('shots').dataset.ready='no';$('state').textContent='正在载入同一时刻的画面';
 Array.from($('windows').children).forEach((b,i)=>set(b,key,keys[i]));
 Array.from($('rail').children).forEach((b,i)=>set(b,i,t));
 $('clock').textContent=stamp(t)+' 秒';
 $('stamp').textContent=key+'　·　截止原帧 '+c.cut+' → 目标原帧 '+c.targets[t]+'　·　实际间隔 '+c.ms[t].toFixed(1)+' 毫秒　·　请求右转 '+c.request[t].toFixed(2)+'°';
 explain();
 try{
  const images=await Promise.all(sequence.map(name=>new Promise((resolve,reject)=>{
   const img=new Image();img.onload=()=>img.naturalWidth===448&&img.naturalHeight===256?resolve(img):reject(name);
   img.onerror=()=>reject(name);img.src='frames/'+key+'-'+name+'-'+(t+1)+'.png';
  })));
  if(current!==ticket)return;
  pending=images;
  sequence.forEach((a,i)=>{
   const p=panels[i],n=c.real[t].length;
   p.title.textContent=data.names[a];p.p.dataset.name=a;
   p.canvas.setAttribute('aria-label',data.names[a]+' '+key+' '+stamp(t)+' 秒');
   if(a==='truth')p.metric.textContent='检测到 '+n+' 框';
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
