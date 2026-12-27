<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark">
<title>FlashRender 与 V3 · 同帧对照</title>
<style>
*{box-sizing:border-box}
:root{--bg:#0b1216;--stage:#111d23;--line:#26373e;--text:#edf4f6;--soft:#a7bbc3;--dim:#86a0a9;--good:#74e1c1;--gold:#ffd08c;--blue:#9fc7ff}
html{background:var(--bg);color:var(--text);font:15px/1.6 "Noto Sans CJK SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
body{max-width:2100px;margin:auto;padding:0 clamp(12px,2.5vw,48px) 44px}
h1,h2,p,figure{margin:0}
h1{font-size:clamp(22px,2vw,32px);letter-spacing:-.03em;line-height:1.4}
h2{font-size:20px}
a{text-decoration:none;color:var(--good)}
a:hover{text-decoration:underline}
header,.row,.links,.tabs,.rail,.source,.plot-head{display:flex;flex-wrap:wrap;align-items:center;gap:10px}
header,.row,.plot-head{justify-content:space-between}
header{padding:24px 0 18px}
.overline{font-size:12px;text-transform:uppercase;color:var(--good);font-weight:650;letter-spacing:.15em;margin-bottom:2px}
.links{font-size:14px;gap:16px}
small,.caption,.source{display:block;font-size:13px;color:var(--soft)}
.lead{color:#c0cfd6;font-size:15px;line-height:1.8}
.gold{color:var(--gold)}.green{color:var(--good)}.swatch{display:inline-block;width:8px;height:8px;border-radius:2px;background:currentColor;margin:0 5px 1px 0}
button,select{font:inherit;font-size:14px;color:var(--text);min-height:38px;border-radius:7px;padding:6px 12px;background:#17272e;border:1px solid #30434c;cursor:pointer;transition:background .15s}
button:hover,select:hover{background:#243943}
:focus-visible{outline:2px solid #f8d88e;outline-offset:2px}
button[aria-pressed=true]{color:var(--good);background:#193d36;border-color:#396d61}
#play{min-width:97px;color:#0b2821;background:var(--good);font-weight:650}
#play:hover{background:#a2eed8}
.controller{border-top:1px solid var(--line);border-bottom:1px solid var(--line);padding:15px 0;margin:17px 0}
#segment{font-weight:600}
.rail{gap:8px;margin-top:14px}
#times{display:flex;flex:1;gap:5px;min-width:310px}
#times button{flex:1;color:var(--soft);min-width:0;border:1px solid #24343c;background:#111e25;padding:4px;font-size:14px}
#times button[aria-pressed=true]{background:var(--good);color:#0b2821;font-weight:700}
#times button:hover{border:1px solid #4e8b81}
#next,#prev{padding:3px 13px;font-size:18px}
#clock{font-size:20px;color:var(--good);font-weight:650;padding-left:6px;min-width:88px;text-align:right}
#meta{color:var(--soft);font-size:13px}
#views{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px}
[data-kind=reference]{--ink:var(--text)}
[data-kind=observed]{--ink:var(--gold)}
[data-kind=causal]{--ink:var(--good)}
[data-kind=source]{--ink:var(--blue)}
.cell{min-width:0;padding:9px 0 10px;background:var(--stage);border-top:2px solid var(--ink);border-radius:5px;overflow:hidden}
.tag{display:block;color:var(--ink);font-size:12px;margin:0 11px 4px;letter-spacing:.02em}
.cell select{padding:0 6px 1px;font-weight:600;font-size:clamp(14px,1.16vw,19px);max-width:98%;background:transparent;border:none;min-height:29px;display:block;margin:0 0 8px 5px;color:var(--text)}
option{background:var(--stage);color:var(--text)}
.cell canvas{display:block;width:100%;height:auto;background:#0f1a20}
.cell canvas.full{cursor:crosshair}
.cell[data-arm=source] canvas.full{cursor:auto}
#views:not([data-ready=true]) canvas{visibility:hidden}
.cut{margin:8px 0 0;border-top:1px solid var(--line)}
#views[data-zoom=no] .cut{display:none}
.mini{margin:8px 10px 0;font-size:13px;line-height:1.7;color:var(--soft)}
.mini strong{color:var(--text);font-weight:550}
.zoomtools{gap:7px}
.zoomtools button{padding:3px 10px;min-height:32px;font-size:13px}
.zoomtools label{margin-right:8px;font-size:14px}
input{vertical-align:middle;accent-color:var(--good)}
#guide{font-size:14px;color:var(--soft);line-height:1.7}
.fine{font-size:13px;color:var(--dim)}
#status[data-state=error]{color:#ff8679}
.summary{padding-top:22px;margin-top:22px;border-top:1px solid var(--line)}
.table{overflow:auto;margin-top:12px}
table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap}
th,td{border-bottom:1px solid #1f333b;text-align:right;padding:10px 12px}
th{color:var(--soft);font-weight:500;background:#132128}
td:nth-child(-n+2),th:nth-child(-n+2){text-align:left}
td:first-child{color:var(--ink)}
tr.chosen{background:#132329}
td a{color:var(--dim);text-decoration:underline;text-underline-offset:4px}
td em{font-size:12px;color:var(--dim);font-style:normal}
.plot{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-top:23px}
.plot figure{padding:15px;border:1px solid var(--line);border-radius:10px}
.plot svg{display:block;width:100%;height:auto}
#legend{display:flex;gap:18px;flex-wrap:wrap;margin-top:12px;font-size:13px}
.explain{display:grid;grid-template-columns:repeat(2,1fr);gap:12px 26px;margin-top:15px}
.explain section{color:var(--soft);font-size:14px}
.explain b{color:var(--ink);display:block;margin-bottom:2px}
footer{border-top:1px solid var(--line);margin-top:25px;padding-top:12px}
@media(max-width:1100px){#views{grid-template-columns:repeat(3,minmax(0,1fr))}.plot{grid-template-columns:1fr}}
@media(max-width:740px){#views{grid-template-columns:repeat(2,minmax(0,1fr))}.rail #times{order:2;flex-basis:100%;min-width:0}.rail{justify-content:space-between}.tabs{gap:5px}.tabs button{padding:4px 8px}.explain{grid-template-columns:1fr}.links{gap:12px}.mini{margin:5px 6px 0;font-size:12px}.cell select{margin-left:1px}.tag{margin-left:7px}.plot figure{padding:8px}.controller{margin:10px 0}.tag{font-size:11px}}
@media(max-width:360px){#views{grid-template-columns:1fr}#times{gap:2px}#times button{font-size:12px}}
</style>
</head>
<body>
<header>
<div><div class="overline">FlashRender &nbsp; / &nbsp; V3 &nbsp; · &nbsp; 7 个转弯窗口</div><h1>同一帧，换视角与预测未来</h1></div>
<nav class="links"><a href="comparison.mp4">慢放视频 ↗</a><a href="comparison.png">末帧对比图 ↗</a><a href="retake.png">8° 换视角图 ↗</a><a href="../regular.png">常规路段 ↗</a><a href="../README.md">实验记录 ↗</a></nav>
</header>
<p class="lead"><span class="gold"><i class="swatch"></i>换视角</span> 已看到同一时刻的源视频，只需改变拍摄方向。 &nbsp; <span class="green"><i class="swatch"></i>预测</span> 只能用截止时刻和此前的画面，还要推测车会怎样移动。</p>
<p class="fine">V3 候选仅供离线对照。它未通过全部验收，未替换在线版本。</p>
<section class="controller">
 <div class="row"><div class="tabs"><select id="segment" aria-label="录像窗口"></select><span id="meta"></span></div><div id="presets" class="tabs"></div></div>
 <div class="rail"><button id="play">▶ 慢放</button><button id="prev" aria-label="上一帧">‹</button><div id="times"></div><button id="next" aria-label="下一帧">›</button><output id="clock"></output></div>
</section>
<div class="row" style="margin:0 0 12px">
 <p id="guide"></p>
 <div class="tabs zoomtools"><label><input type="checkbox" id="zoom" checked> 局部放大</label><button id="left">左侧</button><button id="center">中央</button><button id="right">右侧</button><button id="reset">恢复取景</button></div>
</div>
<main id="views"></main>
<div class="row" style="margin-top:9px"><p class="caption">上方为整帧。点击车身，可在各列下方同步放大同一位置。彩色角标显示取景范围。用 ← → 键逐帧查看。</p><span id="status" class="fine" role="status"></span></div>
<p class="fine" id="timing"></p>
<section class="summary">
 <div class="row"><h2>同一时刻，镜头转到位了吗？</h2><button id="retake">看偏转源视频与输出</button></div>
 <p style="margin:10px 0 4px" id="registered"></p>
 <p class="fine">以同一时刻的偏转实拍为起点，计算各张图相对它的转角。可靠匹配点不足或分布太窄时，标为未测。这个角度与驾驶请求分开统计。<a href="retake.png">查看白车的位置标记 ↗</a></p>
 <div class="table"><table id="shift"></table></div>
 <p class="caption">每列为同一时刻的转角，单位为度。向右为正，向左为负。越接近第一行越好。数值接近零表示画面仍接近偏转源视频的朝向。</p>
 <p class="fine" style="margin-top:8px"><span id="angle-summary"></span> <a href="../texture/README.md">核对纹理与角度 ↗</a></p>
</section>
<section class="summary">
 <div class="row"><h2>这一窗的误差怎样变化？</h2><span class="fine">以下曲线对应当前选择的输出。点越低，差异越小。</span></div>
 <div id="legend"></div>
 <div class="plot" id="plots"></div>
</section>
<section class="summary">
 <div class="row">
  <h2>同一组录像的汇总</h2>
  <select id="group" aria-label="统计范围"><option value="all">全部大转角 · 7 窗</option><option value="large_right">大右转 · 5 窗</option></select>
 </div>
 <p id="scope" class="caption"></p>
 <div class="table"><table><thead><tr><th>输入范围</th><th>运行方式</th><th>LPIPS ↓</th><th>SSIM ↑</th><th>PSNR ↑<br>分贝</th><th>后四帧越界色差 ↓</th><th>后四帧匹配 ↑</th><th>末帧匹配 ↑</th><th>计时中位数<br>秒</th></tr></thead><tbody id="aggregate"></tbody></table></div>
 <p class="fine" style="margin-top:10px">LPIPS 衡量感知差异。SSIM 衡量结构相似度。PSNR 衡量像素还原程度。箭头表示改善方向。越界区是转弯后超出截止帧中央视野的位置。色差按 RGB 三通道取平均绝对误差，范围 0 至 255。后四帧指 +0.5 至 +0.8 秒。</p>
 <p class="fine" style="margin-top:5px">车辆匹配用同一套 YOLOv5s。分数至少 0.35，检测框交并比至少 0.50，按帧一对一配对。交并比指重叠面积占合并面积的比例。漏检或错位都会导致配对失败。这里统计车框，同一辆车可以跨帧重复出现。</p>
 <p class="fine" style="margin-top:5px">官方管线从准备好的视频输入开始计时，不含制作 V3 草稿或拍摄实景的时间。V3 原版与候选计入驾驶与生成。不同范围的耗时不能直接比较。这里没有测量浏览器的发布时间。</p>
</section>
<section class="summary">
 <h2>每种方法看到了什么？</h2>
 <p class="caption">点击每列标题可更换画面。官方结果来自本机按统一条件调用的官方管线。使用给定相机参数、固定文本和 4 步采样。片段仅 9 帧，输入和参数可能与其他演示不同。</p>
 <p class="fine" style="margin-top:6px">UVE 是两个分支共用的视觉编码器。原始草稿由 V3 根据历史画面和预测轨迹构建。官方管线读取保存为 8 位 RGB 的草稿。V3 在取整前编码草稿，再用 UVE 修正其特征。下列 V3 试验都保留修正后的生成条件。它们改变解码前的特征融合。</p>
 <div id="explain" class="explain"></div>
</section>
<footer class="fine">来源 &nbsp; comma2k19 单前视开发录像 &nbsp; / &nbsp; 7 窗 · 56 个目标时刻 &nbsp; / &nbsp; 仅比较 +0.1 至 +0.8 秒，不计起始帧。无损 RGB 按 448 × 256 像素核对。视频为压缩预览。<br>这些窗口反复用于开发。缺少完全独立的测试。画面只用于离线研究。</footer>
<script>
'use strict';
const data=@@DATA@@;
const $=id=>document.getElementById(id);
const fmt=(v,n=3)=>Number.isFinite(v)?v.toFixed(n):'未测';
const yaw=v=>(v<0?'左':'右')+fmt(Math.abs(v),2)+'°';
const names=Object.keys(data.info);
const cases=Object.keys(data.cases);
const colors=['#ffcb83','#a4bcff','#ec90bb','#6de2be','#e0da81'];
let key=cases[0], time=8, selected=[...data.default], zoom=data.cases[key].centers, ticket=0, clock=null, showing=[];
const presets=[
 ['同帧对比',data.default],
 ['换视角',['truth','source','retake',data.info.high?'high':'real',data.info.high?'real':'anchor']],
 ['只读历史',['truth','still','draft','anchor',data.candidate]],
 ['高清同草稿',['truth','draft','native','anchor',data.candidate]],
 ['看草稿',['truth','proposal','draft','anchor',data.candidate]]
];
if(data.info.bypass)presets.push(['看视觉修正',['truth','draft','anchor','bypass',data.candidate]]);
if(data.info.native)presets.push(['看分辨率',['truth','draft','native','retake',data.info.high?'high':'anchor']]);
if(data.info.adapted&&data.info.camera)presets.push(['看适配器',['truth','retake','adapted','draft','camera']]);
function option(select,value,text){
 const node=document.createElement('option');node.value=value;node.textContent=text;select.append(node);
}
function tag(name){
 const field=data.info[name];
 return ({observed:'已见未来',causal:'只读历史',source:'只读历史',reference:'对照'})[field.kind]+'  ·  '+name;
}
function resetFrames(){
 $('views').replaceChildren();
 showing=[];
 selected.forEach((name,j)=>{
  const parent=document.createElement('figure');parent.className='cell';
  parent.dataset.kind=data.info[name].kind;parent.dataset.arm=name;
  parent.innerHTML='<span class="tag"></span><select></select><canvas width="448" height="256" class="full"></canvas><canvas width="448" height="216" class="cut"></canvas><figcaption class="mini"></figcaption>';
  parent.querySelector('.tag').textContent=tag(name);
  const select=parent.querySelector('select');select.setAttribute('aria-label','第'+(j+1)+'列画面');
  for (const alt of names) option(select,alt,data.info[alt].label);
  select.value=name;
  select.onchange=()=>{pause();selected[j]=select.value;resetFrames();redraw()};
  const full=parent.querySelector('.full');
  full.onclick=e=>{
   if(name==='source')return;
   const r=full.getBoundingClientRect();
   setZoom((e.clientX-r.left)*448/r.width,(e.clientY-r.top)*256/r.height);
  };
  $('views').append(parent);
 });
 [...$('presets').children].forEach((b,j)=>b.setAttribute('aria-pressed',selected.join('|')===presets[j][1].join('|')));
 table();
}
function setZoom(x,y){
 zoom=[Math.max(112,Math.min(336,Math.round(x))),Math.max(54,Math.min(202,Math.round(y)))];
 $('zoom').checked=true;paint();
}
function paint(){
 $('views').dataset.zoom=$('zoom').checked?'yes':'no';
 showing.forEach(({name,img,node})=>{
  const full=node.querySelector('.full').getContext('2d');
  const cut=node.querySelector('.cut').getContext('2d');
  const x=zoom[0]-112, y=zoom[1]-54;
  full.drawImage(img,0,0);
  if(!$('zoom').checked)return;
  if(name==='source'){
   cut.fillStyle='#0b171e';cut.fillRect(0,0,448,216);
   cut.fillStyle='#ffd08c';cut.font='21px sans-serif';cut.textAlign='center';
   cut.fillText('偏转源视频与中央视角',224,92);cut.fillText('的坐标不同，不同步放大。',224,132);
   return;
  }
  cut.imageSmoothingEnabled=false;
  cut.drawImage(img,x,y,224,108,0,0,448,216);
  full.strokeStyle=getComputedStyle(node).getPropertyValue('--ink');full.lineWidth=2;
  full.beginPath();
  for(const a of [0,1])for(const b of [0,1]){
   const u=x+a*223,v=y+b*107;
   full.moveTo(u+(a?-12:12),v);full.lineTo(u,v);full.lineTo(u,v+(b?-12:12));
  }
  full.stroke();
 });
}
function frameNotes(name,idx){
 const w=data.cases[key];
 if(name==='truth')return '<strong>实拍检出 '+w.metrics.anchor[idx].real+' 框</strong><br>记录转角 '+yaw(w.recorded[idx]);
 if(name==='source')return '<strong>反向偏转 '+Math.abs(w.source[idx])+'°</strong><br>视野重合 '+fmt(w.overlap[idx]*100,1)+'%';
 if(name==='proposal')return '<strong>生成前的条件画面</strong><br>同一历史输入';
 const f=w.metrics[name][idx];
 return '<strong>'+(f.real?'匹配 '+f.matched+' / '+f.real+' 框':'无实拍框')+'</strong>　检出 '+f.predicted+' 框<br>LPIPS '+fmt(f.lpips)+'　色差 '+fmt(f.mae,1);
}
async function redraw(){
 const seq=++ticket,idx=time-1,w=data.cases[key];
 $('views').dataset.ready='false';$('status').dataset.state='loading';$('status').textContent='正在同步读取无损帧';
 const entries=[...$('views').children].map((node,j)=>{
   const name=selected[j],img=new Image();img.src='frames/'+key+'/'+name+'-'+time+'.png';return {name,node,img};
 });
 try{
   await Promise.all(entries.map(m=>m.img.decode()));
   if(ticket!==seq)return;
   showing=entries;
   for(const m of entries)m.node.querySelector('.mini').innerHTML=frameNotes(m.name,idx);
   paint();
   $('meta').textContent='截止原帧 '+w.cutoff+'　→　实拍原帧 '+w.target[idx]+'　·　驾驶请求 '+yaw(w.request[idx]);
   $('clock').textContent='+0.'+time+' 秒';
   $('guide').textContent=({'curve-05':'看桥下蓝灰车与白车的位置和间距。','curve-07':'看右侧白车的位置。再点左侧，检查前车遮挡。','curve-03':'看夜间白车的轮廓与路旁灯光。'})[key]||'看两侧车身的位置和远处道路的清晰度。';
   if(['draft','native','anchor'].every(a=>selected.includes(a)))$('guide').textContent='官方两路读同一份草稿。高清版放大后生成。V3 还用视觉特征修正草稿。';
   if(selected.includes('bypass')&&selected.includes('anchor'))$('guide').textContent='对照 V3 原版和仅撤去噪前修正。注意车身是否更清楚，车道线是否错位。';
   $('timing').textContent='行程 '+w.route.split('|')[1]+'　·　实拍间隔 '+fmt(w.dt[idx])+' 毫秒　·　对照页不使用起始帧。';
   const fits=['truth','retake','high'].map(a=>{
     const v=w.alignment[a][idx];
     const angle=v.angle===null?'未测':(v.angle<0?'左':'右')+fmt(Math.abs(v.angle))+'°';
     return data.info[a].label+' '+angle+'（'+v.points+' 点）';
   });
   $('registered').textContent='当前需向'+yaw(-w.source[idx])+'　·　'+fits.join('　');
   const series=[['要求转角',w.source.map(x=>-x)],...['truth','retake','high'].map(a=>[
        data.info[a].label,w.alignment[a].map(v=>v.angle)])];
   const sign=v=>v===null?'未测':(v>0?'+':'')+fmt(v);
   $('shift').innerHTML='<thead><tr><th>换视角</th>'+w.source.map((_,i)=>'<th style="text-align:right">+0.'+(i+1)+' 秒</th>').join('')+
     '</tr></thead><tbody>'+series.map(([label,values],j)=>'<tr data-kind="'+(j<2?'reference':'observed')+'"><td>'+label+'</td>'+
     values.map((v,i)=>'<td style="text-align:right;'+(idx===i?'background:#1b333d;':'')+'">'+sign(v)+'</td>').join('')+'</tr>').join('')+'</tbody>';
   [...$('times').children].forEach((b,j)=>b.setAttribute('aria-pressed',j===idx));
   charts();
   $('views').dataset.ready='true';$('status').dataset.state='ready';$('status').textContent='已同步 · '+key+' · '+time+' / 8';
 }catch(e){
   if(ticket!==seq)return;
   pause();$('status').dataset.state='error';$('status').textContent='图像缺失。请确认 frames 文件夹与此页在一起。';console.error(e);
 }
}
function charts(){
 const w=data.cases[key];
 const arms=[...new Set(selected.filter(a=>w.metrics[a]))];
 const color=n=>colors[arms.indexOf(n)];
 $('legend').replaceChildren();
 for(const arm of arms){
  const lab=document.createElement('span');lab.style.color=color(arm);lab.textContent='●  '+data.info[arm].label;$('legend').append(lab);
 }
 $('plots').replaceChildren();
 for (const [field,title,caption] of [['lpips','感知差异  ·  LPIPS','与实拍相比，关注后四帧的感知差异。'],['mae','平均色差  ·  RGB 码值','同一位置的像素颜色差异。车辆错位也会引起色差。']]){
   const figure=document.createElement('figure');
   const peak=Math.max(.001,...arms.flatMap(a=>w.metrics[a].map(m=>m[field])));
   const x=i=>58+i*79, y=v=>168-v/peak*142;
   let html='<h3 style="margin:0;font-size:15px">'+title+'</h3><svg viewBox="0 0 650 212" role="img" aria-label="'+title+'">';
   for(let i=0;i<=4;i++){
    const v=peak*i/4;
    html+='<path d="M58 '+y(v)+'H611" stroke="#26373e"/><text text-anchor="end" x="49" y="'+(y(v)+5)+'" fill="#a7bbc3" font-size="14">'+fmt(v,field==='lpips'?3:1)+'</text>';
   }
   html+='<path stroke="#d4dfe9" stroke-dasharray="4 4" d="M'+x(time-1)+' 18V168"/>';
   for(let i=0;i<8;i++)html+='<text x="'+x(i)+'" y="195" text-anchor="middle" fill="#a7bbc3" font-size="14">+0.'+(i+1)+' 秒</text>';
   for(const a of arms){
     const points=w.metrics[a].map((r,i)=>x(i)+','+y(r[field]));
     html+='<polyline points="'+points.join(' ')+'" fill="none" stroke="'+color(a)+'" stroke-width="2.5"/>';
     html+='<circle cx="'+x(time-1)+'" cy="'+y(w.metrics[a][time-1][field])+'" r="4" fill="'+color(a)+'"/>';
   }
   figure.innerHTML=html+'</svg><figcaption class="caption">'+(arms.length?caption:'请选择至少一路模型输出。')+'</figcaption>';
   $('plots').append(figure);
 }
}
function table(){
 const group=$('group').value;
 $('aggregate').replaceChildren();
 $('scope').textContent=(group==='all'?'7 个大转角窗口，5 条行程，56 帧。':'5 个大右转窗口，4 条行程，40 帧。')+'图像指标按帧、窗口、行程逐级等权。匹配按框合并计数。';
 for(const arm of names){
   if(!data.groups[arm])continue;
   const g=data.groups[arm][group],r=document.createElement('tr');
   r.dataset.kind=data.info[arm].kind;r.className=selected.includes(arm)?'chosen':'';
   const count=s=>s.real?s.matched+' / '+s.real:'未测';
   const link='<a href="../'+arm+'/score7.json">'+arm+'</a>';
   const body=[r.dataset.kind==='observed'?'已见未来':'只读历史',data.info[arm].label+'　'+link,fmt(g.images.lpips),fmt(g.images.ssim),fmt(g.images.psnr_db,2),fmt(g.late_outside.mae,2),count(g.late),count(g.end),fmt(g.latency_s.median)];
   r.innerHTML=body.map(s=>'<td>'+s+'</td>').join('');$('aggregate').append(r);
 }
}
function jump(t){time=t<1?8:t>8?1:t;redraw()}
function pause(){clearInterval(clock);clock=null;$('play').textContent='▶ 慢放'}
function start(){
 const pairs=Object.values(data.cases).filter(w=>['truth','high'].every(a=>Number.isFinite(w.alignment[a][7].angle)));
 if(pairs.length){
   const turn=a=>fmt(pairs.reduce((sum,w)=>sum+Math.abs(w.alignment[a][7].angle),0)/pairs.length);
   $('angle-summary').textContent='高清换视角的末帧有 '+pairs.length+' / '+cases.length+' 窗可与实拍共同测量。各窗等权，实拍平均转动 '+turn('truth')+'°，高清输出平均转动 '+turn('high')+'°。其余窗口无法判断。';
 }
 for(const k of cases)option($('segment'),k,k+' · '+yaw(data.cases[k].request[7]));
 $('segment').onchange=()=>{pause();key=$('segment').value;zoom=data.cases[key].centers;redraw()};
 for(const [label,modes] of presets){
   const b=document.createElement('button');b.textContent=label;
   b.onclick=()=>{pause();selected=[...modes];resetFrames();redraw()};$('presets').append(b);
 }
 for(let t=1;t<=8;t++){
   const b=document.createElement('button');b.textContent='+0.'+t;b.ariaLabel='查看 +0.'+t+' 秒';b.onclick=()=>{pause();jump(t)};$('times').append(b);
 }
 for(const name of names){
   const row=document.createElement('section');row.dataset.kind=data.info[name].kind;
   const title=document.createElement('b');title.textContent=data.info[name].label+'　·　'+name;
   row.append(title,document.createTextNode(data.info[name].note));$('explain').append(row);
 }
 $('group').onchange=table;
 $('retake').onclick=()=>{$('presets').children[1].click();$('views').scrollIntoView({block:'center'})};
 $('play').onclick=()=>{
   if(clock)return pause();
   if(time===8)jump(1);
   clock=setInterval(()=>{if($('views').dataset.ready==='true')jump(time+1)},500);$('play').textContent='Ⅱ 暂停';
 };
 $('prev').onclick=()=>{pause();jump(time-1)};$('next').onclick=()=>{pause();jump(time+1)};
 $('zoom').onchange=paint;$('left').onclick=()=>setZoom(112,130);$('center').onclick=()=>setZoom(224,130);$('right').onclick=()=>setZoom(336,130);
 $('reset').onclick=()=>setZoom(...data.cases[key].centers);
 window.addEventListener('keydown',e=>{
   if(e.target.tagName==='SELECT'||!['ArrowLeft','ArrowRight'].includes(e.key))return;
   e.preventDefault();pause();jump(time+(e.key==='ArrowLeft'?-1:1));
 });
 resetFrames();redraw();
}
start();
</script>
</body>
</html>
