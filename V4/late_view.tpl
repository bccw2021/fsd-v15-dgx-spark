<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>V4 · 末步修正对照</title>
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
</style>
</head><body>
<header><h1><span>V4</span>只在最后一步修正相机条件</h1><nav><a href="../viewer/index.html">原始对照与训练图 ↗</a><a href="comparison.png">5 个大右转同帧大图 ↗</a></nav></header>
<p id="lead"></p>
<p class="note">追加诊断沿用同一份训练权重。右两列只改变修正时机。原相机适配器始终启用。所有组来自同一截止帧。</p>
<section>
<div class="row"><div class="flex"><select id="group" aria-label="窗口组"></select><select id="win" aria-label="录像窗口"></select></div>
<div id="right" class="flex"></div></div>
<div class="flex" style="margin-top:12px"><button id="play">▶ 慢放</button><button id="prev" aria-label="前一帧">←</button><button id="next" aria-label="后一帧">→</button><div id="rail"></div><span id="clock"></span></div>
<div class="row" id="details"><p id="stamp"></p><span id="status" role="status"></span></div>
<div id="shots"></div>
<div class="row"><p class="note">先看右两列是否保住了车辆轮廓。点原图可同步放大同一位置。下图放大 2 倍。</p>
<div class="flex"><button id="boxes" aria-pressed="false">车辆框</button><button id="reset">复位放大区</button></div></div>
<p id="hint" class="note"></p>
</section>
<section>
<div class="row"><h2 id="title"></h2><small>分组结果随上方窗口组切换</small></div>
<div class="scroller"><table>
<thead><tr><th>版本</th><th>LPIPS ↓</th><th>SSIM ↑</th><th>后四帧越界色差 ↓<br>码值</th><th>可测转角<br>窗</th><th>共同转角误差 ↓<br>度</th><th>后四帧<br>匹配 / 实拍</th><th>末帧<br>匹配 / 实拍</th><th>末帧严格<br>匹配 / 实拍</th><th>后四帧<br>连续匹配 / 参考对</th><th>推理中位数<br>秒</th><th>第 95 百分位<br>秒</th></tr></thead>
<tbody id="summary"></tbody></table></div>
<div class="note">
<p id="angle"></p><p id="partial"></p>
<p>LPIPS 用视觉网络衡量预测与实拍的差别，越低越好。SSIM 衡量结构相似度，越高越好。越界色差取前视范围外的 RGB 平均绝对差，范围 0～255。</p>
<p>画质与转角按帧、窗口、行程逐级等权。转角误差比较画面转动与驾驶请求。推理按窗口计时，不含浏览器显示。后四帧指 +0.5 至 +0.8 秒。</p>
<p>车辆计数直接相加。预测与实拍框交集占并集至少 50% 才算匹配。严格要求至少 60%。连续匹配检查相邻帧中的同车配对。检测器可能漏检。</p>
</div></section>
<footer><p>来源　comma2k19 单前视开发回放，共 47 个窗口、24 趟行程。画面为无损 RGB，448 × 256 像素。未来实拍只进入独立评分。未使用新的独立测试行程。</p>
<nav><a href="../late-compare.json">复核记录</a><a href="../late/score47.json">逐窗指标</a><a href="../viewer/index.html#architecture">V4 结构图</a></nav></footer>
<script id="data" type="application/json">@@DATA@@</script>
<script>
'use strict';
const $=id=>document.getElementById(id),data=JSON.parse($('data').textContent),cols=Object.keys(data.names),arms=cols.slice(1),panels={};
let idx=7,key='curve-05',boxes=false,centre=[243,126],timer=null,seq=0;
const fmt=(v,n=4)=>v==null?'未测':v.toFixed(n),time=i=>'+'+fmt(.1*(i+1),1),deg=v=>v==null?'未测':(v>0?'右 ':'左 ')+fmt(Math.abs(v),2)+'°';
const src=(k,a,i)=>a==='late'?'frames/'+k+'-'+(i+1)+'.png':'../viewer/frames/'+k+'/'+a+'-'+(i+1)+'.png';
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
async function show(){
 const job=++seq,w=data.cases[key];
 $('shots').dataset.ready='no';$('status').textContent='正在配对';
 try{
  const batch=await Promise.all(cols.map(async a=>{
   const img=new Image();img.src=src(key,a,idx);await img.decode();
   if(img.naturalWidth!==448||img.naturalHeight!==256)throw Error('size mismatch');
   return img;
  }));
  if(job!==seq)return;
  cols.forEach((a,i)=>panels[a].img=batch[i]);paint();
  $('stamp').textContent=key+'　·　截止原帧 '+w.cut+' → 目标原帧 '+w.targets[idx]+'　·　实际间隔 '+fmt(w.ms[idx],2)+' 毫秒　·　驾驶请求 '+deg(w.request[idx]);
  $('clock').textContent=time(idx)+' 秒';
  $('status').textContent='去噪 '+w.steps+' 步　·　末步版仅在第 '+w.steps+' 步修正';
  [...$('rail').children].forEach((b,i)=>b.setAttribute('aria-pressed',String(i===idx)));
  $('shots').dataset.ready='yes';
 }catch(error){
  if(job!==seq)return;
  stop();$('status').textContent='无法配对，请检查两个查看器的图片目录。';$('shots').dataset.ready='error';console.error(error);
 }
}
function choose(k){stop();key=k;$('win').value=k;centre=[data.cases[key].centre,126];show()}
function group(g,k){
 $('group').value=g;const d=data.groups[g];$('win').replaceChildren();
 for(const n of d.keys)$('win').add(new Option(n+' · '+deg(data.cases[n].request[7]),n));
 $('title').textContent=d.label+'　'+d.keys.length+' 窗　·　'+d.routes+' 趟　·　'+d.keys.length*8+' 个目标时刻';
 $('summary').innerHTML=arms.map(a=>{
  const x=d.arms[a],tim=x.latency_s,m=x.end,n=x.late;
  const vals=[fmt(x.images.lpips,5),fmt(x.images.ssim,5),fmt(x.late_outside,3),x.valid+' / '+d.keys.length,fmt(x.angle,5),n.matched+' / '+n.real,m.matched+' / '+m.real,m.strict+' / '+m.real,x.continuous+' / '+x.pairs,fmt(tim.median,3),fmt(tim.p95,3)];
  return '<tr><th style="color:'+data.colors[a]+'">'+data.names[a]+'</th>'+vals.map(t=>'<td>'+t+'</td>').join('')+'</tr>';
 }).join('');
 $('angle').textContent='表中转角误差只取四组都可测的 '+d.common+' 窗，来自 '+d.common_routes+' 趟。'+(d.common?'':'没有共同可测窗口，无法比较四组角度。');
 $('partial').textContent='单独比较 V3、关闭修正和末步修正。三组共同可测 '+d.selected_common+' 窗，来自 '+d.selected_routes+' 趟。'+(d.selected_common?Object.entries(d.selected).map(([a,v])=>data.names[a]+' '+fmt(v,4)+'°').join('　'):'');
 choose(d.keys.includes(k)?k:d.keys[0]);
}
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
 const b=document.createElement('button');b.textContent='右转 '+k.slice(-2);b.onclick=()=>{idx=7;group('large_right',k)};$('right').append(b);
}
const r=data.groups.large_right.arms;
$('lead').textContent='5 个大右转的 +0.8 秒实拍共检出 14 个车辆框。'+arms.map(a=>data.names[a]+'匹配 '+r[a].end.matched+' 个').join('，')+'。';
group('large_right',key);
</script></body></html>
