<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark">
<title>V4 · 未来画面对照</title>
<style>
*{box-sizing:border-box}
:root{--bg:#0a1217;--stage:#13222c;--deck:#101c24;--rule:#2c3f4a;--ink:#eff7fb;--muted:#a6bdc9;--mint:#a8e6cf;--blue:#a2cafa;--amber:#ffca92}
html{background:var(--bg);color:var(--ink);font:15px/1.6 "Noto Sans CJK SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums;scroll-padding-top:12px}
body{margin:0 auto;padding:0 clamp(12px,2.6vw,56px) 56px;max-width:2130px}
h1,h2,h3,p,figure{margin:0}h1{font-size:clamp(22px,2.1vw,35px);line-height:1.3;font-weight:650}
h2{font-size:21px;line-height:1.4}h3{font-size:17px}small,.muted,figcaption{color:var(--muted);font-size:13px}
strong{font-weight:600}a{color:var(--mint);text-decoration:none}a:hover{text-decoration:underline}
button,select{display:inline-block;cursor:pointer;min-height:36px;padding:5px 12px;border:1px solid var(--rule);border-radius:7px;font:inherit;font-size:14px;color:var(--ink);background:#15242d;max-width:100%}
button:hover,select:hover,button[aria-pressed=true]{background:#213944;border-color:#56717c}
button[aria-pressed=true]{background:#1d3936;color:var(--mint);border-color:#3a685b}
button:focus-visible,select:focus-visible,a:focus-visible,canvas:focus-visible{outline:2px solid var(--amber);outline-offset:3px}
.green{color:var(--mint)}.amber{color:var(--amber)}
.flex,.row,nav,.head,.rail,.shots,.line-caption{display:flex;flex-wrap:wrap;align-items:center;gap:8px}
.row,.head,.line-caption{justify-content:space-between}
.header{padding:22px 0 17px}
.head{gap:12px}
.logo{display:inline-grid;place-items:center;width:52px;height:52px;border-radius:15px;color:#122c26;background:var(--mint);font-size:23px;font-weight:800;line-height:1;letter-spacing:-1px}
.brand{font-size:12px;letter-spacing:.04em;color:var(--muted)}
nav{gap:20px;font-size:14px}
.lead{margin:0 0 14px;font-size:15px;color:#d8e5ea}
.controller{padding:15px 0;border-block:1px solid var(--rule);margin-bottom:17px}
#segment{font-weight:600;max-width:345px}
#play{background:var(--mint);color:#113027;font-weight:700;min-width:94px;border:0}
#clock{font-size:19px;width:90px;text-align:right;font-weight:650}
#times{display:flex;gap:5px;flex:1}
#times button{flex:1;min-width:0;background:#13222a;color:#bad0da;padding-inline:2px}
#times button:hover{background:#1f3843}
#times button[aria-pressed=true]{background:var(--mint);color:#133029;font-weight:700}
.rail{margin-top:14px}
.rail .arrow{font-size:19px;line-height:1;padding:4px 15px}
.line-caption{margin-top:9px;color:var(--muted);font-size:13px}
#state[data-state=failed]{color:var(--amber)}
.shots{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;align-items:stretch}
.panel{background:var(--stage);border-radius:12px;overflow:hidden;min-width:0;display:flex;flex-direction:column}
.panel-head{padding:10px 13px;display:flex;align-items:center;justify-content:space-between;gap:4px;flex-wrap:wrap}
.panel-head h3{color:var(--accent);font-size:clamp(14px,1.19vw,20px)}
.panel-head h3:before,.key:before{display:inline-block;content:"";width:8px;height:8px;border-radius:3px;background:var(--accent);margin:0 7px 2px 0}
canvas{display:block;width:100%;height:auto;background:#0f1c25}
canvas.wide{cursor:crosshair}
.close{margin-top:6px;image-rendering:pixelated}
.shots[data-zoom=off] .close{display:none}
.shots:not([data-ready=yes]) canvas{visibility:hidden}
.per{padding:9px 13px;color:var(--muted);font-size:13px;display:flex;justify-content:space-between;gap:3px 9px;flex-wrap:wrap}
.per b{color:var(--ink);font-size:14px;font-weight:600}
#inspect{margin-top:15px}
#mode-note{margin:6px 0 0;color:var(--muted);font-size:13px}
section{padding:21px 0;margin-top:17px;border-top:1px solid var(--rule)}
.caption{font-size:14px;margin-top:7px;color:#bdcfd9}
.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin-top:15px}
.plot{background:var(--deck);border-radius:12px;padding:16px;min-width:0}
.plot svg{display:block;width:100%;overflow:visible;max-height:260px;margin-top:12px}
.plot figcaption{margin-top:8px}.plot h3{font-size:16px}
.legend{display:flex;align-items:center;flex-wrap:wrap;gap:15px;font-size:13px;color:var(--muted)}
.scroller{overflow-x:auto;margin-top:13px;border:1px solid var(--rule);border-radius:12px}
table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap}
th,td{text-align:right;padding:11px 14px;border-bottom:1px solid #283944}
thead th{font-size:13px;font-weight:500;color:#b6cdd6;background:var(--deck)}
tbody th{text-align:left;color:var(--accent);font-weight:600}
th:first-child{text-align:left;position:sticky;left:0;background:#13222c}
tbody tr:last-child>*{border-bottom:0}
tbody tr:last-child{background:#132622}
tbody tr:hover td{background:#1b3139}
.explain{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:15px 24px;margin-top:14px}
.explain p{color:var(--muted);font-size:14px}
.explain b{color:var(--ink)}
#train-info{font-size:14px;line-height:1.8}
#train-info p{margin-top:7px;color:var(--muted)}
#train-info strong{color:var(--ink)}
figure img{display:block;width:100%;background:var(--deck);border-radius:10px;margin:12px auto 8px}
#architecture img{max-width:1120px}
#train img{max-width:1440px}
#archText{max-width:1120px;margin:7px auto}
#gates{max-width:1120px;margin:24px auto 0}
#gates canvas{margin-top:12px;border-radius:6px;image-rendering:pixelated}
#gates .pitch{font-size:14px;font-weight:500}
#ramp{display:inline-block;width:126px;height:11px;background:linear-gradient(to right,#14242e,#ffca92);border-radius:2px}
#misc{padding:16px 0;border-top:1px solid var(--rule);font-size:14px;overflow-wrap:anywhere;color:var(--muted)}
#misc a{margin-right:14px}
[data-test]{color:var(--amber)}
@media(max-width:1170px){.shots{grid-template-columns:repeat(2,minmax(0,1fr))}#times{min-width:465px}}
@media(max-width:870px){.pair,.explain{grid-template-columns:1fr}.row{gap:10px}.line-caption{font-size:12px}
#times{min-width:100%;order:2}.logo{height:45px;width:45px}#clock{margin-left:auto}.header{gap:16px;padding-top:16px}
.panel-head{padding:8px}.panel-head small{font-size:12px}.per{padding:8px;font-size:12px}.per b{font-size:12px}
#segment{max-width:100%}.plot{padding:12px}.plot svg{max-height:none}}
@media(max-width:530px){.shots{gap:8px}.key:before{margin-right:5px}button,select{font-size:13px;padding:5px 8px}.panel-head h3{font-size:14px}
#segment{width:100%}#times{gap:3px}#times button{font-size:12px}nav{font-size:13px;gap:14px}
.legend{gap:9px;font-size:12px}h2{font-size:19px}.rail .arrow{padding-inline:10px}#clock{font-size:17px}
#inspect .flex{gap:5px}.lead{font-size:14px}}
@media(prefers-reduced-motion:no-preference){html{scroll-behavior:smooth}}
</style>
</head>
<body>
<header class="row header" id="top">
 <div class="head"><span class="logo">V4</span><div><h1>未来画面对照</h1><div class="brand">FlashRender　·　单前视相机　/　离线开发回放</div></div></div>
 <nav><a href="#summary">分组结果</a><a href="#architecture">网络结构</a><a href="#train">训练曲线</a><a href="comparison.png">同帧大图 ↗</a></nav>
</header>
<p class="lead" id="lead"></p>
<main>
<div class="controller">
 <div class="row">
  <div class="flex">
   <select id="group" aria-label="比较范围"></select>
   <select id="segment" aria-label="录像窗口"></select>
  </div>
  <div class="flex" id="shortcuts">
   <button id="junction">桥下白车</button>
   <button id="regular">常规道路</button>
   <button id="worst">组内误差最大</button>
   <button id="changed">相对 V3 最差</button>
  </div>
 </div>
 <div class="rail">
  <button id="play">▶ 慢放</button>
  <button class="arrow" id="prev" aria-label="前一帧">←</button>
  <button class="arrow" id="next" aria-label="后一帧">→</button>
  <div id="times" aria-label="预测时刻"></div>
  <span id="clock" class="green"></span>
 </div>
 <div class="line-caption"><span id="meta"></span><span id="state" role="status"></span></div>
</div>
<div id="views" class="shots" data-zoom="on"></div>
<div id="inspect" class="row">
 <div class="flex" id="modes">
  <button data-mode="rgb" aria-pressed="true">原画</button>
  <button data-mode="cars" aria-pressed="false">车辆框</button>
  <button data-mode="outside" aria-pressed="false">新露出区</button>
  <button data-mode="heat" aria-pressed="false">误差图</button>
 </div>
 <div class="flex">
  <span class="muted">点原画可同步放大</span>
  <button id="left">左侧</button><button id="middle">中央</button><button id="right">右侧</button>
  <button id="zoom" aria-pressed="true">收起放大</button>
 </div>
</div>
<p id="mode-note"></p>
<p class="caption" id="guide"></p>
<section id="profile">
 <div class="row"><h2>同一窗口，向后看 8 帧</h2><div class="legend" id="legend"></div></div>
 <p id="current" class="caption"></p>
 <p class="muted">“组内误差最大”按 V4 的 8 帧平均感知误差排序。“相对 V3 最差”按 V4 减 V3 的结果排序。两者都取组内最大值。</p>
 <div class="pair">
  <figure class="plot"><h3>感知误差 LPIPS　↓</h3><div id="lpips"></div><figcaption>LPIPS 用视觉网络比较生成图与实拍的差别。无单位，越低越接近实拍。竖线标出当前帧。</figcaption></figure>
  <figure class="plot"><h3>生成画面的转角误差　↓</h3><div id="angles"></div><figcaption id="angle-note"></figcaption></figure>
 </div>
</section>
<section id="summary">
 <div class="row"><h2>分组结果</h2><select id="scope" aria-label="分组统计"></select></div>
 <p id="aggregate" class="caption"></p>
 <div class="scroller"><table>
  <thead><tr><th>模型</th><th>LPIPS ↓</th><th>SSIM ↑</th><th>PSNR ↑<br>分贝</th><th>转角误差 ↓<br>度</th><th>可测窗口<br>个</th><th>后四帧越界色差 ↓<br>码值</th><th>推理中位数<br>秒</th><th>第 95 百分位<br>秒</th><th>0.8 秒内<br>窗</th></tr></thead>
  <tbody id="results"></tbody>
 </table></div>
 <div id="scope-note" class="line-caption"></div>
 <div class="explain">
  <p><b>如何读画质。</b> SSIM 衡量局部结构相似度。PSNR 用分贝表示图像与实拍接近的程度。两者越高越好。图像与角度按有效帧、窗口、行程逐级等权平均。</p>
  <p><b>如何读速度。</b> 推理用秒计时，按窗口汇总。运行条件和机器负载可能不同。慢放速度只影响本页播放。未计入浏览器显示。</p>
 </div>
</section>
<section id="vehicles">
 <div class="row"><h2>大右转的车辆还在吗？</h2><button id="show-right">查看 5 个大右转 ↑</button></div>
 <p class="caption">固定 5 个窗口，4 趟行程。后四帧覆盖 +0.5 至 +0.8 秒。所有数值按检测框直接相加。</p>
 <div class="scroller"><table>
  <thead><tr><th>模型</th><th>后四帧匹配 / 实拍</th><th>末帧匹配 / 实拍</th><th>严格末帧匹配 / 实拍</th><th>末帧生成框</th><th>末帧未匹配生成框</th></tr></thead>
  <tbody id="cars"></tbody>
 </table></div>
 <p class="caption">同一检测器读取实拍和预测。两框交集占并集至少 50% 算匹配，严格标准为 60%。每个框只使用一次。计数无法确认车辆身份，也无法排除检测器漏检。</p>
</section>
<section id="architecture">
 <div class="row"><h2>两条路径在 FlashRender 汇合</h2><a href="architecture.png">打开结构大图 ↗</a></div>
 <figure><a href="architecture.png"><img src="architecture.png" width="1600" alt="外观和几何控制进入 FlashRender 的独立路径"></a>
 <figcaption id="archText">橙色路径把对齐后的深度、视觉特征、相机请求和遮挡信息送入可训练模块。绿色路径保留 Wan 的原始草稿编码。关闭新模块后，旧相机适配器仍在工作。</figcaption></figure>
 <div id="gates" hidden>
  <div class="row"><h3 id="gate-key"></h3><div class="flex muted">权重　0 <i id="ramp"></i> 1</div></div>
  <p class="caption">门控权重决定各位置保留多少修正量。每块使用一张 28 × 16 的权重图。亮色表示权重较大。权重不能直接表示修正幅度或预测可信度。</p>
  <div class="pair">
   <figure class="plot"><h3 class="pitch">第 1 块　+0.1 至 +0.4 秒</h3><canvas id="early" width="28" height="16" aria-label="前四帧门控权重"></canvas><figcaption id="early-stats"></figcaption></figure>
   <figure class="plot"><h3 class="pitch">第 2 块　+0.5 至 +0.8 秒</h3><canvas id="late" width="28" height="16" aria-label="后四帧门控权重"></canvas><figcaption id="late-stats"></figcaption></figure>
  </div>
  <p id="gate-note" class="caption"></p>
 </div>
</section>
<section id="train">
 <div class="row"><h2>冻结驾驶分支，训练条件控制模块</h2><a href="training.png">打开训练大图 ↗</a></div>
 <figure><a href="training.png"><img src="training.png" width="1600" alt="逐步总损失、几何和车辆损失变化"></a>
 <figcaption>一轮内每步使用不同的弯道窗口。第 1、5、7、22、26、30 步没有车辆监督区域。车辆损失记为 0，无法判断这些样本的车辆画质。不能仅凭首尾差判断模型是否改善。</figcaption></figure>
 <div class="pair">
  <div class="plot">
   <div class="row"><select id="loss" aria-label="损失分量"></select><select id="step" aria-label="训练步"></select></div>
   <div id="trend"></div>
  </div>
  <div id="train-info" class="plot"></div>
 </div>
</section>
</main>
<footer id="misc">
 <p>来源　comma2k19 单前视本地录像。输出 448 × 256 像素。预测使用截至当前帧的信息。未来实拍仅用于评分和对照。全部 47 窗来自 24 趟重复使用的开发行程。</p>
 <p>同一窗口固定历史、驾驶请求与种子 17。排除第 0 帧重建。原片每 2 帧取 1 帧，步长约 0.1 秒。展示图从无损 RGB 导出。</p>
 <nav><a href="../anchor/score47.json">V3 评分</a><a href="../zero/score47.json">关闭新模块评分</a><a href="../v4/score47.json">V4 评分</a><a href="../fit/steps.json">训练记录</a><a href="#top">回到顶部 ↑</a></nav>
</footer>
<script id="packet" type="application/json">@@DATA@@</script>
<script>
'use strict';
const data=JSON.parse(document.getElementById('packet').textContent);
const $=id=>document.getElementById(id);
const cases=data.cases,groups=data.groups,arms=['anchor','zero','v4'],cols=['truth',...arms];
const names=data.names,colors=data.colors,train=data.training;
let key='curve-05',idx=7,mode='rgb',zoom=true,centre=[243,126],timer=null,seq=0;
const fmt=(v,n=4)=>v==null?'未测':v.toFixed(n);
const signed=(v,n=4)=>v==null?'未测':(v>0?'+':'')+fmt(v,n);
const yaw=v=>v==null?'未测':Math.abs(v)<.005?'0.00°':(v>0?'右 ':'左 ')+fmt(Math.abs(v),2)+'°';
const fnum=(t)=>'+'+((t+1)*.1).toFixed(1);
function opt(select,value,label){select.add(new Option(label,value))}
function keymark(n){return '<span class="key" style="--accent:'+colors[n]+'">'+names[n]+'</span>'}
const captions={
 rgb:'同一时刻用相同位置放大 2 倍。LPIPS 越低越好，SSIM 越高越好。每列下方显示本帧指标。',
 cars:'实拍列显示检测框。其余三列的绿色框与实拍配对，橙色框没有配对。白色虚线框标出预测未匹配的实拍车。',
 outside:'蓝色为中央画面外、仍有宽图或历史来源的区域。橙色为历史也没有覆盖的区域。采用固定 V3 掩码。它只说明画面来源。',
 heat:'实拍列保留原画。其他列按同一像素的 RGB 平均绝对差着色。深蓝接近 0，红色约 48，黄色达到或超过 64 码值。'
};
const views={};
for(const col of cols){
 const el=document.createElement('article');el.className='panel';el.dataset.arm=col;el.style.setProperty('--accent',colors[col]);
 el.innerHTML='<div class="panel-head"><h3>'+names[col]+'</h3><small></small></div><canvas class="wide" width="448" height="256" tabindex="0" aria-label="'+names[col]+'，点选局部"></canvas><canvas class="close" width="448" height="160" aria-label="相同位置放大"></canvas><div class="per"></div>';
 $('views').append(el);
 const wide=el.querySelector('.wide');
 views[col]={el,wide,close:el.querySelector('.close')};
 wide.addEventListener('click',event=>{
   const b=wide.getBoundingClientRect();
   setZoom(true, Math.round((event.clientX-b.left)*448/b.width), Math.round((event.clientY-b.top)*256/b.height));
 });
 wide.addEventListener('keydown',e=>{if(e.key==='Enter'){e.preventDefault();setZoom(!zoom)}});
}
function setZoom(open,x=centre[0],y=centre[1]){
 zoom=open;centre=[Math.max(112,Math.min(336,x)),Math.max(40,Math.min(216,y))];
 $('zoom').setAttribute('aria-pressed',String(open));
 $('zoom').textContent=open?'收起放大':'展开局部';$('views').dataset.zoom=open?'on':'off';
 if($('views').dataset.ready==='yes')paint();
}
function drawbox(ctx,xy,color,dashed=false){
 ctx.setLineDash(dashed?[4,3]:[]);ctx.lineWidth=1.7;ctx.strokeStyle=color;
 const [l,t,r,b]=xy;ctx.strokeRect(l,t,r-l,b-t);ctx.setLineDash([]);
}
function paint(){
 const w=cases[key],real=w.boxes[idx];
 for(const col of cols){
   const v=views[col],ctx=v.wide.getContext('2d');
   ctx.drawImage(v.img,0,0);
   if(mode==='outside'){
     ctx.save();ctx.globalAlpha=.56;ctx.globalCompositeOperation='screen';ctx.drawImage(v.mask,0,0);ctx.restore();
   }
   if(mode==='cars'){
     if(col==='truth')real.forEach(b=>drawbox(ctx,b,colors.truth));
     else{
       const r=w.arms[col].frames[idx],matched=Object.values(r.match);
       real.forEach((b,i)=>{if(!matched.includes(i))drawbox(ctx,b,colors.truth,true)});
       r.boxes.forEach((b,i)=>drawbox(ctx,b,Object.hasOwn(r.match,i)?'#65ffd1':'#ffad44'));
     }
   }
   if(zoom){
     const [x,y]=centre.map((v,j)=>v-[112,40][j]);
     const detail=v.close.getContext('2d');detail.imageSmoothingEnabled=false;
     detail.drawImage(v.wide,x,y,224,80,0,0,448,160);
     ctx.save();ctx.strokeStyle='#f5ffffa8';ctx.lineWidth=1;ctx.strokeRect(x+.5,y+.5,223,79);ctx.restore();
   }
 }
}
function chart(id,series,tick,current,precision){
 const count=series[0].values.length,all=series.flatMap(s=>s.values).filter(v=>v!==null);
 if(!all.length){$(id).innerHTML='<p class="muted">此窗口无法追踪角度</p>';return}
 const high=Math.max(...all)||1,base=10**Math.floor(Math.log10(high));
 const limit=Math.ceil(high/base*5)/5*base;
 const x=i=>75+510*i/(count-1),y=v=>198-v/limit*166;
 const html=['<svg viewBox="0 0 620 238" role="img" aria-label="'+(id==='trend'?'训练步的记录曲线':'预测误差随时间变化')+'">'];
 const label=(a,b,s,anchor='middle')=>'<text x="'+a+'" y="'+b+'" font-size="14" fill="#b3c6cf" text-anchor="'+anchor+'">'+s+'</text>';
 for(let i=0;i<=4;i++){
  const value=i*limit/4, py=y(value);
  html.push('<path d="M75 '+py+'H585" stroke="#2c424e"/>',label(65,py+5,fmt(value,precision),'end'));
 }
 for(let i=0;i<count;i++)if(tick(i))html.push(label(x(i),225,tick(i)));
 html.push('<path d="M'+x(current)+' 23V199" stroke="#c8dbe1" stroke-dasharray="4 5"/>');
 for(const s of series){
  const xy=s.values.map((v,i)=>v===null?null:[x(i),y(v)]).filter(Boolean);
  const points=xy.map(point=>point.join(',')).join(' ');
  html.push('<polyline points="'+points+'" fill="none" stroke="'+s.color+'" stroke-width="2.6" stroke-linejoin="round"/>');
  s.values.forEach((v,i)=>{if(v!==null)html.push('<circle cx="'+x(i)+'" cy="'+y(v)+'" r="'+(i===current?5.5:3)+'" fill="'+s.color+'"><title>'+s.name+'　'+fmt(v,5)+'</title></circle>')});
 }
 html.push('</svg>');$(id).innerHTML=html.join('');
}
function curves(){
 const w=cases[key];
 for(const [field,id] of [['lpips','lpips'],['angle','angles']]){
    const sets=arms.map(a=>({name:names[a],color:colors[a],values:w.arms[a].frames.map(r=>r[field])}));
    chart(id,sets,t=>fnum(t)+' 秒',idx,field==='lpips'?3:3);
 }
 const unavailable=arms.filter(a=>w.arms[a].frames[idx].angle===null).map(a=>names[a]);
 $('angle-note').textContent='从背景特征追踪画面转动，比较驾驶请求，单位为度。'+(unavailable.length?'无法可靠测量的组为 '+unavailable.join('、')+'。':'三组均可追踪。');
 const diff=w.arms.v4.images.lpips-w.arms.anchor.images.lpips;
 $('current').textContent='8 帧平均 LPIPS　'+arms.map(a=>names[a]+' '+fmt(w.arms[a].images.lpips)).join('　·　')+'　　V4 减 V3 为 '+signed(diff);
}
function source(path){
 const image=new Image();image.src=path;return image.decode().then(()=>{if(image.naturalWidth!==448||image.naturalHeight!==256)throw Error('像素尺寸不符');return image});
}
function gates(c){
 $('gates').hidden=!c;
 if(!c||$('gates').dataset.key===key)return;
 $('gates').dataset.key=key;
 $('gate-key').textContent=key+'　·　V4 的空间控制';
 for(const [i,id] of ['early','late'].entries()){
   const b=c.blocks[i],ctx=$(id).getContext('2d'),pixels=ctx.createImageData(28,16);
   b.grid.forEach((v,j)=>pixels.data.set([20+235*v/255,36+166*v/255,46+100*v/255,255],j*4));
   ctx.putImageData(pixels,0,0);
   $(id+'-stats').textContent='448 格均值 '+fmt(b.mean)+'　·　最小 '+fmt(b.min)+'　·　最大 '+fmt(b.max);
 }
 $('gate-note').textContent='本窗有 '+c.changed.toLocaleString('zh-CN')+' / '+c.total.toLocaleString('zh-CN')+' 个未来相机条件数值发生变化。修正量的均方根为 '+fmt(c.rms,6)+'。它表示典型幅度，无单位。权重来自 gate.npy，统计使用原始精度。';
}
async function show(){
 const job=++seq, w=cases[key],folder='frames/'+key+'/',end='-'+(idx+1)+'.png';
 $('views').dataset.ready='no';$('state').dataset.state='loading';$('state').textContent='正在对齐同一时刻的 4 幅画面';
 const img=cols.map(a=>source(folder+a+(mode==='heat'&&a!=='truth'?'-heat':'')+end));
 try{
  const [pictures,mask]=await Promise.all([Promise.all(img),mode==='outside'?source(folder+'region'+end):Promise.resolve(null)]);
  if(job!==seq)return;
  for(const [j,col] of cols.entries()){
   const v=views[col];v.img=pictures[j];v.mask=mask;
   const r=col==='truth'?null:w.arms[col].frames[idx];
   const count=w.boxes[idx].length;
   v.el.querySelector('small').textContent=r?(count?'匹配 '+Object.keys(r.match).length+' / '+count+' 框':'检出 '+r.boxes.length+' 框'):'实拍 '+count+' 框';
   const details=r?['LPIPS <b>'+fmt(r.lpips)+'</b>','SSIM <b>'+fmt(r.ssim)+'</b>','PSNR <b>'+fmt(r.psnr,2)+' dB</b>','画面转角 <b>'+yaw(r.tracked)+'</b>']:
    ['实拍原帧 <b>'+w.targets[idx]+'</b>','截止车速 <b>'+fmt(w.speed,1)+' 米/秒</b>','记录朝向 <b>'+yaw(w.recorded[idx])+'</b>','参考画面'];
   v.el.querySelector('.per').innerHTML=details.map(t=>'<span>'+t+'</span>').join('');
  }
  paint();curves();gates(w.control);
  $('views').dataset.ready='yes';
  $('state').dataset.state='ready';$('state').textContent=key+'　·　'+w.route.split('|').pop()+'　·　间隔 '+fmt(w.ms[idx],3)+' 毫秒';
  $('clock').textContent=fnum(idx)+' 秒';
  $('meta').textContent='截止原帧 '+w.cut+'　→　目标原帧 '+w.targets[idx]+'　·　驾驶请求 '+yaw(w.request[idx])+'　·　越界 '+fmt(100*w.outside[idx],1)+'%　·　无来源 '+fmt(100*w.void[idx],1)+'%';
  $('guide').textContent=({'curve-05':'看桥下白车是否还在。比较白车与蓝灰车的间距。','curve-07':'看右边白车的位置和左侧车辆的遮挡。','curve-03':'观察夜间白车和道路两旁的光源。','x02349b157c70d92e-007':'看前车的车灯和左侧货车的轮廓。'})[key]||'先比较同一位置的道路边缘和车身轮廓。再检查镜头有没有按驾驶请求转动。';
  $('mode-note').textContent=captions[mode];
  [...$('times').children].forEach((b,i)=>b.setAttribute('aria-pressed',String(i===idx)));
 }catch(error){
  if(job!==seq)return;
  stop();$('state').dataset.state='failed';$('state').textContent='当前帧缺失或无法解码。请检查页面旁的 frames 目录。';console.error(error);
 }
}
function stop(){clearTimeout(timer);timer=null;$('play').textContent='▶ 慢放'}
function change(offset){stop();idx=(idx+offset+8)%8;show()}
function loop(){
 if(timer===null)return;
 idx=(idx+1)%8;show().then(()=>{if(timer!==null)timer=setTimeout(loop,500)});
}
function segment(k){
 stop();key=k;$('segment').value=key;
 centre=[cases[key].centre,126];show();
}
function pick(group,preferred){
 $('group').value=group;
 const select=$('segment'),g=groups[group];select.replaceChildren();
 for(const k of g.keys){
  opt(select,k,k+'   ·   '+yaw(cases[k].request[7]));
 }
 segment(g.keys.includes(preferred)?preferred:g.keys[0]);
 $('scope').value=group;summary();
}
function summary(){
 const group=$('scope').value,g=groups[group];
 $('results').innerHTML=arms.map(a=>{
  const x=g.arms[a];
  return '<tr><th>'+keymark(a)+'</th>'+[fmt(x.images.lpips,5),fmt(x.images.ssim,5),fmt(x.images.psnr_db,2),fmt(x.angle,5),x.valid+' / '+g.keys.length,fmt(x.late_outside,3),fmt(x.latency_s.median,3),fmt(x.latency_s.p95,3),x.latency_s.within_horizon+' / '+g.keys.length].map(s=>'<td>'+s+'</td>').join('')+'</tr>';
 }).join('');
 $('aggregate').textContent=g.label+'　'+g.keys.length+' 窗　·　'+g.routes+' 趟　·　'+g.keys.length*8+' 个目标时刻　·　三组都能测角度的有 '+g.common+' 窗，来自 '+g.common_routes+' 趟。';
 $('scope-note').textContent='越界色差采用 V3 固定区域，+0.5 至 +0.8 秒有 '+g.outside_windows+' 窗可测。数值为 RGB 三通道平均绝对差，范围 0～255。';
}
function updateStep(){
 const field=$('loss').value,k=Number($('step').value),s=train.steps[k];
 const values=train.steps.map(r=>r[field]),label=train.labels[field];
 chart('trend',[{values,color:colors.v4,name:label}],i=>[0,7,15,23,31].includes(i)?String(i+1):'',k,4);
 $('train-info').innerHTML='<h3>第 '+s.step+' 步　·　'+s.key+'</h3><p>'+label+'　<strong>'+fmt(s[field],6)+'</strong>　·　等权平均 '+fmt(values.reduce((a,b)=>a+b,0)/values.length,6)+'</p><p>横轴为训练步。纵轴为选中的原始记录值。共 '+train.steps.length+' 个训练窗口，来自 '+train.routes+' 趟行程、'+train.days+' 个日期。</p><p>总损失综合颜色、相邻像素差、压缩特征、几何、车身与车辆边缘。梯度范数衡量更新前的梯度大小。</p>';
}
for(const [n,g] of Object.entries(groups))for(const id of ['group','scope'])opt($(id),n,g.label+' · '+g.keys.length+' 窗');
for(const [n,label] of Object.entries(train.labels))opt($('loss'),n,label);
for(const r of train.steps)opt($('step'),String(r.step-1),'第 '+r.step+' 步');
$('loss').onchange=$('step').onchange=updateStep;
$('group').onchange=()=>pick($('group').value,key);
$('scope').onchange=summary;
$('segment').onchange=()=>segment($('segment').value);
$('play').onclick=()=>{if(timer!==null)stop();else{$('play').textContent='Ⅱ 暂停';timer=setTimeout(loop,0)}};
$('prev').onclick=()=>change(-1);$('next').onclick=()=>change(1);
document.addEventListener('keydown',e=>{
 if(['INPUT','SELECT'].includes(e.target.tagName))return;
 if(['ArrowRight','ArrowLeft'].includes(e.key)){e.preventDefault();change(e.key==='ArrowRight'?1:-1)}
});
for(let i=0;i<8;i++){
 const b=document.createElement('button');b.textContent=fnum(i);b.onclick=()=>{stop();idx=i;show()};$('times').append(b);
}
for(const b of $('modes').children)b.onclick=()=>{
 mode=b.dataset.mode;for(const el of $('modes').children)el.setAttribute('aria-pressed',String(b===el));show();
};
$('left').onclick=()=>setZoom(true,112,126);$('middle').onclick=()=>setZoom(true,224,126);
$('right').onclick=()=>setZoom(true,336,126);$('zoom').onclick=()=>setZoom(!zoom);
$('junction').onclick=()=>{idx=7;pick('large_right','curve-05')};
$('regular').onclick=()=>{idx=7;pick('original','x02349b157c70d92e-007')};
$('show-right').onclick=()=>{idx=7;pick('large_right','curve-05');$('top').scrollIntoView()};
for(const [id,amount] of [['worst',0],['changed',1]])$(id).onclick=()=>{
 const g=groups[$('group').value],loss=k=>cases[k].arms.v4.images.lpips-amount*cases[k].arms.anchor.images.lpips;
 const ranking=[...g.keys].sort((a,b)=>loss(b)-loss(a));
 idx=7;segment(ranking[0]);
};
$('legend').innerHTML=arms.map(a=>keymark(a)).join('');
$('cars').innerHTML=arms.map(a=>{
 const q=groups.large_right.arms[a];
 return '<tr><th>'+keymark(a)+'</th>'+[q.late.matched+' / '+q.late.real,q.end.matched+' / '+q.end.real,q.end.strict+' / '+q.end.real,q.end.predicted,q.end.predicted-q.end.matched].map(v=>'<td>'+v+'</td>').join('')+'</tr>';
}).join('');
const overall=groups.all.arms;
$('lead').textContent='比较右两列，单独检查新模块的作用。47 窗平均感知误差从 '+fmt(overall.zero.images.lpips,5)+' 变为 '+fmt(overall.v4.images.lpips,5)+'，V3 为 '+fmt(overall.anchor.images.lpips,5)+'。误差越低越好。';
if(data.preview){$('lead').dataset.test='true';$('lead').textContent='开发测试页，使用历史结果检验显示。'}
updateStep();pick('all',key);
</script>
</body>
</html>
