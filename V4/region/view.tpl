<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>V4 · 分区域控制与车辆跟踪</title>
<style>
*{box-sizing:border-box}
:root{color-scheme:dark;background:#0a1217;color:#eff7fb;font:15px/1.65 "Noto Sans CJK SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
body{margin:auto;padding:20px clamp(12px,2.4vw,48px);max-width:2450px}
h1,h2,h3,p{margin:0}h1{font-size:clamp(21px,2vw,33px)}h2{font-size:21px}h3{font-size:15px}
h1 span{color:#a8e6cf;margin-right:12px}small,p,footer{color:#acbfcc}small{font-size:13px}a{color:#a8e6cf;text-decoration:none}a:hover{text-decoration:underline}
header,nav,.row,#rail,.flex{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
header,.row{justify-content:space-between}nav{gap:18px;font-size:14px}#lead{color:#e7eff4;margin:8px 0 12px}
button,select{background:#162831;color:#eaf4fa;border:1px solid #304550;border-radius:7px;font:inherit;font-size:14px;cursor:pointer;padding:6px 11px;max-width:100%}
button:hover,select:hover{background:#224450}button[aria-pressed=true],#play{background:#a8e6cf;color:#10241e;border-color:#a8e6cf;font-weight:650}
section,footer{border-top:1px solid #2d414d;padding:17px 0 9px;margin-top:16px}
#play{min-width:84px}#rail{flex:1;gap:5px}#rail button{flex:1;padding-inline:2px}
#clock{font-size:19px;color:#a8e6cf;font-weight:bold;width:86px;text-align:right}
#shots{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px;margin:13px 0}
article{background:#13232d;border-radius:11px;overflow:hidden}
article h3,article .metrics{padding:8px 11px}article h3{color:var(--color);font-size:clamp(14px,1.1vw,20px)}
.metrics span{display:block;color:#c8d6df;font-size:13px}
canvas{display:block;width:100%;height:auto}canvas:first-of-type{cursor:crosshair}canvas+canvas{margin-top:6px;image-rendering:pixelated}
#shots:not([data-ready=yes]) canvas{visibility:hidden}
#details{font-size:13px;margin-top:6px}#status{color:#ffca92}
.scroller{overflow:auto;border:1px solid #2c414c;border-radius:10px;margin:14px 0 8px}
table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap}
th,td{padding:10px 13px;text-align:right;border-bottom:1px solid #283b47}th{font-weight:500;background:#12232c;color:#adc4d1}
th:first-child{position:sticky;left:0;text-align:left}tbody tr:last-child{background:#132d28}tbody tr:last-child>*{border-bottom:0}
.note,footer{font-size:14px}.note p,footer p{margin:6px 0}
@media(max-width:1120px){#shots{grid-template-columns:repeat(3,minmax(0,1fr))}#rail{min-width:480px}}
@media(max-width:760px){#shots{grid-template-columns:repeat(2,minmax(0,1fr));gap:6px}#rail{min-width:100%;order:2}#clock{margin-left:auto}
#rail button{font-size:12px}article h3,article .metrics{padding:7px}button,select,nav{font-size:13px;padding:5px 8px}
.metrics span{font-size:12px}.row{gap:10px}#rail{gap:3px}h2{font-size:18px}}
:root{--mint:#a8e6cf;--amber:#ffca92}
section{margin-top:14px}
#shots{margin:10px 0}
#right button{font-size:13px;padding:5px 8px}
#shots article:last-child{background:#132e2b;box-shadow:inset 0 0 0 1px #46746a}
#shots article:first-child{background:#1a2a33}
#shots .metrics{min-height:76px}
#shots article canvas:first-of-type{cursor:crosshair}
#shots:not([data-ready=yes]) .metrics,
body:has(#shots:not([data-ready=yes])) .signal{visibility:hidden}
#stamp,#clock,#details{font-variant-numeric:tabular-nums}
#stamp{font-size:14px}
#lead{font-size:16px}
#decision{border-radius:5px;border:1px solid #70563e;padding:2px 8px;color:var(--amber);font-size:14px}
.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:16px;align-items:start}
.signal h3{margin-bottom:5px}
.signal p,.sub{font-size:13px}
.signal canvas{image-rendering:pixelated;cursor:default;outline:1px solid #31404b}
.signal .active canvas{outline:2px solid var(--mint)}
.signal div.active h3{color:var(--mint)}
.signal p{padding:8px 0}
.signal .readout{font-variant-numeric:tabular-nums}
#probe{min-height:24px;color:#ffdbab}#bar{height:10px;border-radius:2px;width:120px;background:linear-gradient(90deg,#172733,#ffce71)}
#columns{margin-top:18px}
.scale{font-size:13px;color:#bbcad3}
#stages{padding-top:8px;display:flex;gap:17px}
#stages span{border-left:2px solid #47665d;padding-left:10px}
#stages b{color:#dfedf2}
#stages small{display:block}
figure{margin:0}
#chart{display:block;width:100%;height:208px;cursor:pointer}
#series{display:grid;grid-template-columns:minmax(0,1fr) minmax(260px,.43fr);gap:24px;align-items:center;margin-top:16px}
#chart-readout{display:grid;gap:5px}
#chart-readout div{display:flex;justify-content:space-between;gap:15px}
#chart-readout b{font-weight:500}
#zone-body tr:last-child{background:#14212a}
#zone-body td:last-child{color:var(--mint)}
#summary th:first-child,#zone-body th:first-child{background:#12232c}
#summary tr:last-child th:first-child{background:#132d28}
#summary,#zone{font-size:13px}
th,td{padding:8px 10px}
#zone{font-variant-numeric:tabular-nums}
#progress{color:#c2d4dd}
nav a{white-space:nowrap}
#right>.selected{font-weight:600;background:#235144;color:var(--mint);border-color:#4b9587}
@media(max-width:1300px){#shots .metrics span{font-size:12px}}
@media(max-width:1120px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}#shots{grid-template-columns:repeat(6,minmax(0,1fr))}article{grid-column:span 2}article:nth-child(n+4){grid-column:span 3}}
@media(max-width:760px){#series{grid-template-columns:1fr}#shots{grid-template-columns:repeat(2,minmax(0,1fr))}article,article:nth-child(n+4){grid-column:span 1}article:first-child{grid-column:span 2}#stages{flex-wrap:wrap;gap:8px}#lead{font-size:14px}#right{gap:4px}#right button{font-size:12px;padding:5px}h2{font-size:18px}.grid h3{font-size:13px}}
</style>
</head><body>
<header><h1><span>V4</span>分区域修正去噪速度</h1><nav>
<span id="decision"></span><a href="comparison.png">5 个大右转同帧图 ↗</a>
<a href="../../v4-control-20261214/late-view/index.html">上轮每步与末步对照 ↗</a></nav></header>
<p id="lead"></p>
<p class="note">驾驶分支冻结。每列用同一截止帧和预测机位。分区域版只在最后两步调整生成画面的更新量。原末步版只改最后一步的相机条件。</p>
<section>
<div class="row"><div class="flex"><select id="group" aria-label="窗口组"></select><select id="win" aria-label="录像窗口"></select></div>
<div id="right" class="flex"></div></div>
<div class="flex" style="margin-top:12px"><button id="play">▶ 慢放</button><button id="prev" aria-label="前一帧">←</button><button id="next" aria-label="后一帧">→</button><div id="rail"></div><span id="clock"></span></div>
<div class="row" id="details"><p id="stamp"></p><span id="status" role="status"></span></div>
<div id="shots"></div>
<div class="row"><p class="note">重点看车灯和车身轮廓。点击任一原图，可同步放大同一位置。各列下方是局部放大 2 倍。</p>
<div class="flex"><button id="boxes" aria-pressed="false">车辆框</button><button id="reset">复位放大区</button></div></div>
<p id="hint" class="note"></p>
<p class="sub">LPIPS 用视觉网络衡量与实拍的感知差异，越低越好。SSIM 衡量结构相似度，越高越好。两者均无单位。画面转角来自背景跟踪，跟踪不可靠时显示“未测”。</p>
</section>
<section>
<div class="row">
<h2>控制器改了哪些位置</h2>
<div class="scale flex">
<select id="stage" aria-label="去噪阶段"><option value="1">末步系数</option><option value="0">倒数第二步系数</option></select>　0 <span id="bar"></span>1　·　固定色阶</div>
</div>
<p class="note">系数越大，模型越倾向保留历史草稿的特征。系数为零时，控制器不在该处直接加修正。这个数不能表示预测正确率。</p>
<div class="grid signal" id="columns">
<div><h3>宽图越界区</h3><canvas id="zonepic" width="448" height="256" aria-label="宽图越界与缺失来源区"></canvas><p id="coverage"></p></div>
<div id="b0"><h3>前四帧　+0.1 至 +0.4 秒</h3><canvas id="map0" width="28" height="16" aria-label="前四帧末步门控系数"></canvas><p id="map-text0"></p></div>
<div id="b1"><h3>后四帧　+0.5 至 +0.8 秒</h3><canvas id="map1" width="28" height="16" aria-label="后四帧末步门控系数"></canvas><p id="map-text1"></p></div>
<div><h3>相对关控制版的像素变化</h3><canvas id="diff" width="448" height="256" aria-label="分区域版本和关闭修正的差异"></canvas><p id="shift"></p></div>
</div>
<div class="note">
<p>左图把投影落在 832 × 256 宽图外的范围标色，包含上下边缘。蓝色表示找回了来源，橙色表示仍无来源。范围由深度与预测机位推导，尚无独立遮挡标签。</p>
<p>中间两图各代表四帧，绿色边线标出当前时刻所在组。每格把四个 8 × 8 像素区域的系数取平均。指向色块可看数值。右图比较解码结果，每个像素的 RGB 平均绝对差从 0 到 32 由黑变白，超过 32 仍为白色。邻近特征会影响最终像素。</p>
<div id="probe" role="status"></div><div id="stages"></div>
</div>
</section>
<section>
<div class="row"><h2 id="title"></h2><small id="progress"></small></div>
<div class="scroller"><table>
<thead><tr><th>版本</th><th>LPIPS ↓</th><th>SSIM ↑</th><th>后四帧越界色差 ↓<br>码值</th><th>可测转角<br>窗</th><th>共同转角误差 ↓<br>度</th><th>后四帧<br>匹配 / 实拍</th><th>末帧<br>匹配 / 实拍</th><th>末帧严格<br>匹配 / 实拍</th><th>后四帧<br>连续匹配 / 参考对</th><th>推理中位数<br>秒</th><th>第 95 百分位<br>秒</th></tr></thead>
<tbody id="summary"></tbody></table></div>
<div class="note">
<p id="angle"></p>
<p>画质与转角按帧、窗口、行程逐级等权。推理按窗口计时，含已记录的检测和关联耗时，未计浏览器显示。后四帧指 +0.5 至 +0.8 秒。</p>
<p>车辆框按帧相加。预测与实拍框重合面积占并集至少 50% 才算匹配。严格匹配要求至少 60%。连续匹配检查相邻帧的同车配对。检测器与关联算法可能出错。</p>
</div>
<div id="series"><figure><canvas id="chart" aria-label="按预测时长查看指标"></canvas></figure>
<div><div class="row"><select id="metric" aria-label="曲线指标"><option value="matched">车辆匹配率 ↑</option><option value="lpips">感知差异 LPIPS ↓</option><option value="outside">越界色差 ↓</option></select><b id="chart-time"></b></div><div id="chart-readout"></div><p id="chart-note" class="sub"></p></div></div>
<p class="note">图中各点采用本组同一预测时长的全部有效样本。看后四帧是否持续匹配车辆。点击曲线可同步切换上方画面。</p>
</section>
<section>
<h2>后四帧的分区误差</h2>
<div class="scroller"><table id="zone"><thead><tr><th>区域</th><th>有效窗</th><th>像素数</th><th>相对关控制版的变化</th><th>V3 色差</th><th>关控制色差</th><th>原末步色差</th><th>分区域色差</th></tr></thead><tbody id="zone-body"></tbody></table></div>
<p class="note">本表按像素汇总。色差是与未来实拍的 RGB 平均绝对差，范围 0 到 255，越低越好。变化量比较分区域版和关控制版。无来源区使用同一份推导范围。</p>
</section>
<section>
<div class="row"><h2>训练与内部验证</h2><nav><a href="../fit/steps.json">26 步训练记录 ↗</a><a href="../dev.json">6 窗验证记录 ↗</a></nav></div>
<p class="note">下方三组都用本轮控制器。比较最后两步和仅末步时，注意车辆对应与地标对应的误差可能朝不同方向变化。</p>
<a href="training.png"><img src="training.png" alt="26 步实测曲线与 6 窗、3 趟行程的内部验证表" width="1580" height="826" style="display:block;width:100%;height:auto;max-width:1580px;margin:12px auto"></a>
</section>
<footer><p>来源　comma2k19 单前视开发回放，共 47 个窗口、24 趟行程。原图为 448 × 256 像素无损 RGB。未来实拍只用于监督与评分。缺少未见行程的独立测试。</p>
<nav><a href="../verdict.json">判定记录</a><a href="../region/score47.json">逐窗指标</a><a id="sample" href="../region/curve-05/result.json">当前控制记录</a><a href="../../v4-control-20261214/viewer/index.html#architecture">上轮结构图</a></nav></footer>
<script id="data" type="application/json">@@DATA@@</script>
<script>
'use strict';
const $=id=>document.getElementById(id),data=JSON.parse($('data').textContent),cols=Object.keys(data.names),arms=cols.slice(1),panels={};
let idx=7,key='curve-05',boxes=false,centre=[243,126],timer=null,seq=0,mask=null;
const fmt=(v,n=4)=>v==null?'未测':v.toFixed(n),time=i=>'+'+fmt(.1*(i+1),1),deg=v=>v==null?'未测':v===0?'0°':(v>0?'右 ':'左 ')+fmt(Math.abs(v),2)+'°';
const src=(k,a,i)=>a==='diff'?'frames/'+k+'-diff-'+(i+1)+'.png':a==='region'?'frames/'+k+'-'+(i+1)+'.png':old+(a==='late'?'late-view/frames/'+k+'-'+(i+1)+'.png':'viewer/frames/'+k+'/'+(a==='mask'?'region':a)+'-'+(i+1)+'.png');
const old='../../v4-control-20261214/';
const pct=(x,n=1)=>fmt(x*100,n)+'%';
function clip(x,y){centre=[Math.max(112,Math.min(336,x)),Math.max(40,Math.min(216,y))];if($('shots').dataset.ready==='yes')paint()}
function rect(c,p,color,dash=false){
 c.strokeStyle=color;c.lineWidth=1.7;c.setLineDash(dash?[4,3]:[]);
 c.strokeRect(p[0],p[1],p[2]-p[0],p[3]-p[1]);c.setLineDash([]);
}
for(const a of cols){
 const el=document.createElement('article');el.style.setProperty('--color',data.colors[a]);
 el.innerHTML='<h3>'+data.names[a]+'</h3><canvas width="448" height="256"></canvas><canvas width="448" height="160"></canvas><div class="metrics"></div>';
 const [wide,crop]=el.querySelectorAll('canvas');panels[a]={wide,crop,info:el.querySelector('.metrics')};
 wide.onclick=e=>{const b=wide.getBoundingClientRect();clip(Math.round((e.clientX-b.left)*448/b.width),Math.round((e.clientY-b.top)*256/b.height))};
 $('shots').append(el);
}
function paint(){
 const w=data.cases[key],real=w.boxes[idx];
 for(const a of cols){
  const p=panels[a],c=p.wide.getContext('2d'),z=p.crop.getContext('2d');
  c.drawImage(p.img,0,0);
  const r=a==='truth'?null:w.arms[a].frames[idx];
  if(boxes){
   real.forEach((box,i)=>{if(!r||!Object.values(r.match).includes(i))rect(c,box,'white',!!r)});
   if(r)r.boxes.forEach((b,i)=>rect(c,b,Object.hasOwn(r.match,i)?'#72ffbc':'#ffb963'));
  }
  const x=centre[0]-112,y=centre[1]-40;
  z.imageSmoothingEnabled=false;z.drawImage(p.wide,x,y,224,80,0,0,448,160);
  c.strokeStyle='#eaf9ffaa';c.lineWidth=1;c.strokeRect(x+.5,y+.5,223,79);
  const lines=r?['匹配 '+Object.keys(r.match).length+' / '+real.length+' 框　·　检出 '+r.boxes.length+' 框','LPIPS '+fmt(r.lpips)+'　·　SSIM '+fmt(r.ssim),'画面转角 '+deg(r.tracked)]:
   ['实拍检出 '+real.length+' 框','截止车速 '+fmt(w.speed,1)+' 米/秒','记录转角 '+deg(w.recorded[idx])];
  p.info.innerHTML=lines.map(t=>'<span>'+t+'</span>').join('');
 }
 $('hint').textContent=boxes?'绿色为匹配，橙色为未匹配预测。白色虚线是未配对的实拍框。':'指标按当前帧计算。画面转角从背景特征估算。追踪不可靠时显示“未测”。';
}
function signals(w,changes){
 const tile=$('zonepic').getContext('2d');
 tile.drawImage(panels.region.img,0,0);
 tile.globalCompositeOperation='screen';tile.drawImage(mask,0,0);
 tile.globalCompositeOperation='source-over';
 $('diff').getContext('2d').drawImage(changes,0,0);
 $('coverage').textContent='越界 '+pct(w.outside[idx],2)+'　·　其中无来源占全图 '+pct(w.void[idx],2);
 $('shift').textContent='整帧 RGB 平均绝对差 '+fmt(w.shifts[idx],2)+' 码值';
 maps();
 $('stages').innerHTML=w.stages.map((s,i)=>'<span><b>第 '+(w.steps-1+i)+' 步　·　系数均值 '+fmt(s.gate_mean)+'</b><small>允许修正 '+s.allowed+' / 3,584 位置　·　修正均方根 '+fmt(s.rms,5)+'</small></span>').join('')+
 '<span>每个去噪步骤包含两组时间位置。<small>每组有 32 × 56 个位置，每处对应 8 × 8 像素。均方根衡量实际修正的整体强度。</small></span>';
 $('sample').href='../region/'+key+'/result.json';
}
function maps(){
 $('probe').textContent='';
 const w=data.cases[key],stage=Number($('stage').value);
 w.gate[stage].forEach((m,j)=>{
  const c=$('map'+j).getContext('2d');
  m.grid.forEach((v,k)=>{
   c.fillStyle='rgb('+[23+232*v,39+167*v,51+62*v].map(Math.round).join(',')+')';
   c.fillRect(k%28,Math.floor(k/28),1,1);
  });
  $('b'+j).classList.toggle('active',j===Math.floor(idx/4));
  $('map-text'+j).textContent='均值 '+fmt(m.mean)+'　·　最大 '+fmt(m.maximum)+'　·　非零 '+m.nonzero+' / 448 格';
 });
}
$('stage').onchange=maps;
for(const i of [0,1]){
 const map=$('map'+i);
 map.onpointermove=e=>{
  const r=map.getBoundingClientRect(),x=Math.min(27,Math.max(0,Math.floor((e.clientX-r.left)/r.width*28)));
  const y=Math.min(15,Math.max(0,Math.floor((e.clientY-r.top)/r.height*16)));
  const w=data.cases[key],stage=Number($('stage').value);
  $('probe').textContent=(i?'后四帧':'前四帧')+'　·　第 '+(w.steps-1+stage)+' 步　·　第 '+(y+1)+' 行，第 '+(x+1)+' 列　·　平均系数 '+fmt(w.gate[stage][i].grid[y*28+x],6);
 };
 map.onpointerleave=()=>{$('probe').textContent=''};
}
async function show(){
 const job=++seq,w=data.cases[key];
 $('shots').dataset.ready='no';$('status').textContent='正在配对';
 try{
  const batch=await Promise.all([...cols,'mask','diff'].map(async a=>{
   const img=new Image();img.src=src(key,a,idx);await img.decode();
   if(img.naturalWidth!==448||img.naturalHeight!==256)throw Error('size mismatch');
   return img;
  }));
  if(job!==seq)return;
  cols.forEach((a,i)=>panels[a].img=batch[i]);mask=batch[5];
  paint();signals(w,batch[6]);chart();
  $('stamp').textContent=key+'　·　截止原帧 '+w.cut+' → 目标原帧 '+w.targets[idx]+'　·　实际间隔 '+fmt(w.ms[idx],2)+' 毫秒　·　驾驶请求 '+deg(w.request[idx]);
  $('clock').textContent=time(idx)+' 秒';
  $('status').textContent='已配对　·　去噪 '+w.steps+' 步　·　分区域版在第 '+(w.steps-1)+'、'+w.steps+' 步修正';
  [...$('rail').children].forEach((b,i)=>b.setAttribute('aria-pressed',String(i===idx)));
  [...$('right').children].forEach(b=>b.classList.toggle('selected',b.dataset.key===key));
  $('shots').dataset.ready='yes';
 }catch(error){
  if(job!==seq)return;
  stop();$('status').textContent='无法配对，请检查 V4 的图片目录。';$('shots').dataset.ready='error';console.error(error);
 }
}
function choose(k){stop();key=k;$('win').value=k;centre=[data.cases[key].centre,126];show()}
function group(g,k){
 $('group').value=g;const d=data.groups[g];$('win').replaceChildren();
 for(const n of d.keys)$('win').add(new Option(n+' · '+deg(data.cases[n].request[7]),n));
 $('title').textContent=d.label+'　'+d.keys.length+' 窗　·　'+d.routes+' 趟　·　'+d.keys.length*8+' 个目标时刻';
 $('progress').textContent='本组分区域版在 0.8 秒内完成 '+d.arms.region.latency_s.within_horizon+' / '+d.keys.length+' 窗';
 $('summary').innerHTML=arms.map(a=>{
  const x=d.arms[a],tim=x.latency_s,m=x.end,n=x.late;
  const vals=[fmt(x.images.lpips,5),fmt(x.images.ssim,5),fmt(x.late_outside,3),x.valid+' / '+d.keys.length,fmt(x.angle,5),n.matched+' / '+n.real,m.matched+' / '+m.real,m.strict+' / '+m.real,x.continuous+' / '+x.pairs,fmt(tim.median,3),fmt(tim.p95,3)];
  return '<tr><th style="color:'+data.colors[a]+'">'+data.names[a]+'</th>'+vals.map(t=>'<td>'+t+'</td>').join('')+'</tr>';
 }).join('');
 $('angle').textContent='转角误差比较画面转动与驾驶请求。四组共同可测 '+d.common+' 窗，来自 '+d.common_routes+' 趟。后四帧有越界区域的窗口共 '+d.outside_windows+' 个。';
 $('zone-body').innerHTML=[['inside','宽图内'],['recovered','越界后有来源'],['void','越界后无来源']].map(([k,n])=>{
  const z=d.zones[k],vals=[z.windows,z.pixels.toLocaleString('zh-CN'),fmt(z.rgb_delta_from_zero,3),...arms.map(a=>fmt(z.mae[a],3))];
  return '<tr><th>'+n+'</th>'+vals.map(t=>'<td>'+t+'</td>').join('')+'</tr>';
 }).join('');
 choose(d.keys.includes(k)?k:d.keys[0]);
}
function chart(){
 const d=data.groups[$('group').value],metric=$('metric').value;
 if(!d)return;
 const canvas=$('chart'),c=canvas.getContext('2d'),ratio=window.devicePixelRatio||1;
 const w=canvas.clientWidth,h=canvas.clientHeight;
 canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio);c.scale(ratio,ratio);
 const values={},num=s=>metric==='matched'?(s.real?s.matched/s.real:null):s[metric];
 for(const a of arms)values[a]=d.arms[a].series.map(num);
 const max=Math.max(.01,...Object.values(values).flat().filter(v=>v!=null));
 const top=metric==='matched'?1:Math.ceil(max*(metric==='lpips'?10:1))/(metric==='lpips'?10:1);
 const x=i=>50+(w-72)*i/7,y=v=>h-34-(h-50)*v/top;
 const label=v=>metric==='matched'?pct(v,0):fmt(v,metric==='lpips'?2:1);
 c.font='12px sans-serif';c.textBaseline='middle';
 c.textAlign='right';c.fillStyle='#adbecc';
 for(let j=0;j<=4;j++){
  const q=top*j/4;
  c.strokeStyle='#293e4a';c.beginPath();c.moveTo(x(0),y(q));c.lineTo(x(7),y(q));c.stroke();
  c.fillText(label(q),x(0)-9,y(q));
 }
 c.textAlign='center';
 for(let i=0;i<8;i++)c.fillText(time(i),x(i),h-15);
 c.strokeStyle='#b6d1cf';c.beginPath();c.moveTo(x(idx),y(0));c.lineTo(x(idx),y(top));c.stroke();
 for(const a of arms){
  c.strokeStyle=c.fillStyle=data.colors[a];c.lineWidth=a==='region'?2.5:1.5;
  let last=false;c.beginPath();
  values[a].forEach((v,i)=>{if(v==null){last=false;return}if(last)c.lineTo(x(i),y(v));else c.moveTo(x(i),y(v));last=true});c.stroke();
  values[a].forEach((v,i)=>{if(v==null)return;c.beginPath();c.arc(x(i),y(v),i===idx?4.2:2.5,0,2*Math.PI);c.fill()});
 }
 const s=d.arms.region.series[idx];
 $('chart-time').textContent=time(idx)+' 秒';
 $('chart-readout').innerHTML=arms.map(a=>{
  const v=values[a][idx],row=d.arms[a].series[idx];
  const value=v==null?'未测':metric==='matched'?row.matched+' / '+row.real+'　'+pct(v):fmt(v,metric==='lpips'?5:3);
  return '<div><span style="color:'+data.colors[a]+'">'+data.names[a]+'</span><b>'+value+'</b></div>';
 }).join('');
 $('chart-note').textContent=metric==='matched'?'横轴为秒。纵轴为实拍车辆框中成功匹配的比例。没有实拍框时留空。':metric==='outside'?'横轴为秒。纵轴为 RGB 平均绝对差，0 到 255 码值。此时刻有 '+s.windows+' 窗越界。':'横轴为秒。纵轴为 LPIPS，越低越好。';
}
$('chart').onclick=e=>{
 const b=$('chart').getBoundingClientRect();stop();
 idx=Math.min(7,Math.max(0,Math.round(7*(e.clientX-b.left-50)/(b.width-72))));show();
};
$('metric').onchange=chart;window.addEventListener('resize',chart);
function stop(){clearTimeout(timer);timer=null;$('play').textContent='▶ 慢放'}
function move(n){stop();idx=(idx+n+8)%8;show()}
function tick(){idx=(idx+1)%8;show().then(()=>{if(timer!==null)timer=setTimeout(tick,500)})}
$('play').onclick=()=>{if(timer!==null)stop();else{$('play').textContent='Ⅱ 暂停';timer=setTimeout(tick,0)}};
$('prev').onclick=()=>move(-1);$('next').onclick=()=>move(1);
$('boxes').onclick=()=>{boxes=!boxes;$('boxes').setAttribute('aria-pressed',String(boxes));if($('shots').dataset.ready==='yes')paint()};
$('reset').onclick=()=>clip(data.cases[key].centre,126);
$('win').onchange=()=>choose($('win').value);
$('group').onchange=()=>group($('group').value,key);
document.addEventListener('keydown',e=>{if(e.target.tagName!=='SELECT'&&['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();move(e.key==='ArrowLeft'?-1:1)}});
for(let i=0;i<8;i++){const b=document.createElement('button');b.textContent=time(i);b.onclick=()=>{stop();idx=i;show()};$('rail').append(b)}
for(const [g,w] of Object.entries(data.groups))$('group').add(new Option(w.label+' · '+w.keys.length+' 窗',g));
for(const k of data.groups.large_right.keys){
 const b=document.createElement('button');b.dataset.key=k;b.textContent='右转 '+k.slice(-2);b.onclick=()=>{idx=7;group('large_right',k)};$('right').append(b);
}
const r=data.groups.large_right.arms;
$('decision').textContent=data.passed?'本轮开发测量通过':'本轮开发测量未通过';
$('lead').textContent='5 个大右转在 +0.8 秒共有 '+r.region.end.real+' 个实拍车辆框。'+arms.map(a=>data.names[a]+'匹配 '+r[a].end.matched+' 个').join('，')+'。';
group('large_right',key);
</script></body></html>
