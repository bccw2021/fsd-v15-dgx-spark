<!doctype html><html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>车辆运动与遮挡 · V3 开发回放</title>
<style>
:root{--navy:#10283c;--ink:#142f42;--dim:#526a7b;--line:#d6e2e8;--teal:#006d61;--blue:#405d9e;--rust:#a54715;--mint:#e0f4ed}
*{box-sizing:border-box}
body{margin:0;background:#f0f4f6;color:var(--ink);font:14px/1.55 system-ui,"Noto Sans CJK SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main,.wrap{width:min(96%,1520px);margin:auto}
header{background:var(--navy);color:#fff;padding:17px 0}
header p{font-size:13px;color:#bfcedc;margin:3px 0 0}
h1,h2,p,figure{margin:0}h1{font-size:23px;letter-spacing:.03em}h2{font-size:17px}
a{color:var(--teal);text-underline-offset:4px}header a{color:#afeada}
.row,.bar,nav,label{display:flex;align-items:center;flex-wrap:wrap;gap:9px}.bar{justify-content:space-between}
nav{gap:18px}b,strong{font-weight:650}
button,select{min-height:35px;cursor:pointer;padding:4px 11px;border:1px solid #b6cad4;border-radius:6px;background:white;color:var(--ink);font:inherit}
button:hover,select:hover{border-color:var(--teal)}button:disabled{cursor:default;opacity:.44}
select{max-width:100%;min-width:0}input{accent-color:var(--teal)}label,input{cursor:pointer}
:focus-visible{outline:3px solid #46bfa9;outline-offset:2px}
#case{max-width:min(265px,100%)}#play{min-width:80px;background:var(--teal);color:white}
#status{color:var(--dim)}#status[data-state=error]{color:var(--rust)}
.note,small{font-weight:400;color:var(--dim);font-size:13px;overflow-wrap:anywhere}
.note{margin:6px 0}article,#stage,section{background:white;border:1px solid var(--line);border-radius:10px}
#stage,section{padding:15px 18px;margin:14px 0}
#kpi,#tiles,#plots,#events{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-top:14px}
#kpi>div{padding:11px 16px;background:#fff;border-radius:8px;border:1px solid var(--line)}
#kpi b{font-size:20px;margin-right:10px}#kpi .metric{color:var(--teal)}
#kpi small{display:block;margin-bottom:3px}
#transport{padding:11px 0 10px;gap:9px}
#timeline{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:6px;flex:1}
#timeline button{font-weight:600;padding:2px 1px;min-height:38px;border:none;background:#edf3f6;color:#425d70}
#timeline button.late{background:#d9f1eb;color:var(--teal)}
#timeline button.active{background:var(--navy);color:white}
#clock{color:var(--teal);font-size:18px;min-width:65px}
#place,#status,#summary{overflow-wrap:anywhere}
#tiles{margin-top:10px}
article{overflow:hidden;min-width:0}article>.bar{padding:7px 11px;background:#f5f8fa}
article:last-child>.bar{color:var(--teal);background:#e4f6f0}
article:last-child{border-color:#70bfae}
canvas{display:block;width:100%;height:auto;background:var(--navy)}
.full{cursor:crosshair}.detail{border-top:3px solid #fff;image-rendering:pixelated}
.detail[hidden]{display:none}.stats{padding:8px 11px;font-size:13px;overflow-wrap:anywhere}
.stats b{font-size:14px}.stats small{display:block;margin-top:2px}
.ok{color:var(--teal)}.bad{color:var(--rust)}
#events button{padding:10px;text-align:left}#events small{display:block}
#atFrame{display:flex;gap:7px;flex-wrap:wrap;margin:10px 0}
#atFrame button{font-size:13px;padding:4px 9px;background:#f5f8fa}
#atFrame .warn{border-color:#dfad7e;color:#9b4411;background:#fff6e8}
#atFrame .lost{border-color:#d9867d;color:#873a32;background:#fff2f1}
#atFrame .hit{border-color:#7ac9b8;color:#006957;background:#effbf8}
#atFrame button[aria-pressed=true]{border-color:#132e40;box-shadow:inset 0 -3px #132e40}
#atFrame small{align-self:center}
#result{margin-top:12px;font-weight:600;padding:7px 12px;border-radius:6px;background:#dff4ed}
#result.bad{background:#ffebdf}
summary{cursor:pointer;font-weight:650;color:var(--teal)}
details{border-top:1px solid var(--line);padding-top:12px;margin-top:12px}
#review td,#review th{padding:3px 8px;text-align:left}#review button{color:var(--teal)}
#review button:hover{text-decoration:underline}#reviewNote{color:#774392}
.scroll{overflow:auto;margin:10px 0}
table{border-collapse:collapse;min-width:100%;white-space:nowrap}
td,th{text-align:right;border-bottom:1px solid var(--line);padding:9px 11px;font-size:13px}
th:first-child,td:first-child{text-align:left;font-weight:600}
th{background:#eef4f7;color:#455d71}
td.late,th.late{background:#ebf8f4}tr.trial td{background:#edf8f6}
td.selected,th.selected{box-shadow:inset 0 -3px #008978}
td button{border:none;background:transparent;min-height:28px;padding:0 2px;font-size:13px}
#trackGrid td:not(:first-child),#trackGrid th:not(:first-child){text-align:center}
#trackGrid td{padding:5px 9px}
#trackGrid td a{color:inherit}
#plots{grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}
#plots svg{display:block;width:100%;height:auto}
figcaption{font-size:15px;font-weight:650}.legend{gap:18px;font-size:13px}
.legend span:first-child{color:var(--blue)}.legend span:last-child{color:var(--teal)}
footer{margin:16px 0 24px}.swatch{display:inline-block;width:10px;height:10px;border-radius:3px;margin:0 4px 0 8px}
@media(max-width:1000px){#kpi b{display:block}#plots{grid-template-columns:1fr}#events{grid-template-columns:1fr}#timeline{order:5;flex-basis:100%}#tiles{gap:6px}#kpi{gap:6px}}
@media(max-width:750px){#tiles{grid-template-columns:1fr}#kpi{grid-template-columns:1fr}#kpi>div{padding:7px 11px}#kpi b{display:inline;font-size:17px}
#stage,section{padding:11px}#timeline{gap:3px}#timeline button{font-size:12px}#case{max-width:200px}
button,select{padding:4px 8px}.row,.bar{gap:7px}header{padding:13px 0}h1{font-size:19px}nav{font-size:13px;gap:12px}
#tiles article{display:grid;grid-template-columns:1fr 1fr}#tiles article>.bar,#tiles article>.stats{grid-column:1/-1}
#tiles article:has(.detail[hidden]) .full{grid-column:1/-1}
.detail{height:100%;object-fit:contain;border:none;border-left:2px solid #fff}}
</style></head><body>
<header><div class="wrap bar"><div><h1>V3　转弯后，车辆还在吗？</h1>
<p>comma2k19 前视录像　·　47 个开发窗口　·　24 条行程 　 / 　 上轮 smooth → <span id="heroArm"></span></p></div>
<nav><a href="comparison.png">末帧对照图</a><a href="comparison.mp4">五倍慢放</a><a href="#tracks">车辆片段</a><a href="#scores">曲线与统计</a></nav>
</div></header>
<main>
<div id="result"></div>
<div id="kpi"></div>
<p id="focusStats" class="note"></p>
<div id="stage">
<div class="bar">
<div class="row"><select id="group" aria-label="回放分组"></select>
<button id="prev" aria-label="上一窗口">‹</button><select id="case" aria-label="回放窗口"></select><button id="next" aria-label="下一窗口">›</button></div>
<div class="row"><label><input type="checkbox" id="boxes" checked>自动车框</label><label><input type="checkbox" id="zoom">局部放大</label>
<select id="layer" aria-label="区域叠加"><option value="none">原图</option><option value="outside">越界区域</option>
<option value="void">无来源区域</option><option value="both">区分两类区域</option></select></div>
</div>
<div class="row" id="transport"><button id="play">▶ 慢放</button>
<select id="speed" aria-label="回放速度"><option value="2">每秒 2 帧</option><option value="5">每秒 5 帧</option><option value="10">每秒 10 帧</option></select>
<div id="timeline"></div><strong id="clock"></strong></div>
<div class="bar"><b id="place"></b><span id="status" role="status"></span></div>
<div id="reviewFocus" hidden><button id="clearReview">退出目视复核</button> <b id="reviewNote"></b></div>
<div id="tiles"></div>
<p class="note" id="summary"></p>
<div id="atFrame" aria-label="选实拍车框，核对两版的重合度"></div>
<p class="note">点上面的编号放大车框。数字是上轮和本轮的交并比，即重叠面积除以合并面积。低于 0.50 算未配对。0.50 至不足 0.60 的匹配需要重点复核。编号只在本帧有效。</p>
<p class="note">点击整图可同步放大同一位置。青框为实拍检测，绿框为匹配预测，橙框为未配对预测。浅紫虚线为选中片段的实拍位置。方向键逐帧查看，空格播放或暂停。</p>
<p class="note"><span class="swatch" style="background:#38bfe5"></span>越界区的投影超出截止宽图（832 × 256 像素）。它只能近似表示新露出区域。
<span class="swatch" style="background:#ff992e"></span>无来源区指其中原检索没有可用观测的部分。两版使用的区域相同。叠加颜色只供查看。</p>
</div>
<section id="tracks">
<div class="bar"><h2>同一窗口，车辆在哪一帧失配？</h2><select id="segment" aria-label="实拍车辆片段"></select></div>
<p class="note" id="trackNote"></p><div class="scroll"><table id="trackGrid"></table></div>
<p class="note">点击列内数据跳至对应画面。整帧行显示匹配数和实拍框数。片段仅取实拍端至少连续关联三帧的车辆。若两帧都匹配，生成端未能独立关联则标为断链。疑似换车表示两帧连到了不同的已匹配实拍车。检测框漂移也可能引起断链。</p>
<div class="bar"><h2>放大检查　·　大右转后四帧</h2><small>选择下方案例，可跳到对应时刻。</small></div><div id="events"></div>
<details><summary>手动查看两处拥挤右转　·　逐车检查遮挡与裁切</summary>
<p class="note">选择表中任一状态，查看该车在三列相同位置的放大图。按左右键逐帧跟随。紫框只表示对应时刻实拍中的大致位置。</p>
<p class="note">这些框来自 Codex 对未叠加检测结果的实拍网格的目视估计。复核时已知旧版案例和总体结果。目视框不参与生成与自动计分，也不能验证车辆身份。</p>
<div class="scroll"><table id="review"></table></div></details>
</section>
<section id="scores">
<div class="bar"><h2>分组对照　·　末帧与后四帧</h2>
<div class="row"><div class="row legend"><span>■ 上轮 smooth</span><span id="trialName"></span></div><select id="scope" aria-label="统计范围"></select></div></div>
<div id="plots"></div><p id="denom" class="note"></p>
<div class="scroll"><table id="metrics"></table></div>
<div class="bar"><h2>重合度要求提高后，还有多少对车框？</h2></div><div class="scroll"><table id="strict"></table></div>
<p class="note">表中列出匹配框数和实拍框数。主指标要求交并比至少为 0.50。大右转末帧还须通过 0.60 的严格检查。数值随要求提高而明显减少时，请放大检查位置和车身大小。</p>
<p class="note">淡绿色区域为 +0.5 至 +0.8 秒。按框召回是匹配框数除以实拍框数。行程召回先按窗计算，再按有效行程等权。多帧统计在各窗内先平均有效帧。没有实拍框或有效区域时不计对应指标。色差为 RGB 通道平均绝对误差，范围 0 至 255。边缘误差是相邻像素亮暗和颜色变化的平均偏差，单位为码值/像素。LPIPS 衡量图像感知差异，无单位。框数直接累加，查准率为合并匹配框数除以生成框数。</p>
<p class="note">小汽车、公交车和卡车合并。冻结 YOLOv5s 检测分数至少 0.35，交并比至少 0.50，逐帧一对一匹配。交并比是两个车框的重叠面积除以合并面积。漏检、模糊或位置偏差都会造成失配。连续片段是弱标签，没有车辆身份真值。</p>
</section>
<section><h2>全量回放与耗时</h2><p class="note" id="timing"></p>
<p class="note">同一批开发回放已反复用于排错，不能据此判断新行程表现。预测只用截止时已知数据，未来实拍仅供评分和展示。两组共用驾驶请求、种子 17 及相同采样步数。视频经过压缩，评分使用无损原始帧。</p>
<nav id="links"></nav></section>
<footer class="note">V3　/　离线研究回放　·　图像为 448 × 256 像素，原片每隔两帧取样。</footer>
</main>
<script id="payload" type="application/json">@@DATA@@</script>
<script>
'use strict';
const $=id=>document.getElementById(id), d=JSON.parse($('payload').textContent);
const sides=['truth','baseline','trial'], arms=sides.slice(1), names={truth:'未来实拍',baseline:'上轮 smooth',trial:'本轮 '+d.arm};
const n=(x,k=2)=>x==null?'未测':Number(x).toFixed(k), pct=x=>x==null?'未测':n(x*100)+'%';
const deg=v=>v==null?'缺测':(v<0?'左 ':'右 ')+n(Math.abs(v))+'°', sec=i=>'+0.'+(i+1);
const menu=(id,entries)=>$(id).replaceChildren(...entries.map(([k,s])=>new Option(s,k)));
const ranges=Object.entries(d.groups).map(([id,g])=>[id,g.label+' · '+g.keys.length+' 窗']);
let key='curve-07', t=7, pin=null, seq=0, current=null, timer=null, playing=false, chosen=null, look=null;
const positions={V:'轮廓可辨',P:'疑似局部遮挡',C:'边缘裁切',U:'过小或模糊'};
const active=()=>d.cases[key], segment=()=>$('segment').value===''?null:active().segments[+$('segment').value];
function pause(){clearTimeout(timer);playing=false;$('play').textContent='▶ 慢放'}
function box(ctx,rect,color,dashed=false){
 const [x,y,r,b]=rect;ctx.setLineDash(dashed?[5,3]:[]);ctx.strokeStyle='#0f2237bc';ctx.lineWidth=3;ctx.strokeRect(x,y,r-x,b-y);
 ctx.strokeStyle=color;ctx.lineWidth=1.7;ctx.strokeRect(x,y,r-x,b-y)
}
function card(side,f){
 const real=f.truth.length,row=f[side];
 let stat='检测到 '+real+' 个实拍车框',detail='仅供评分与查看，不输入生成模型';
 if(side!=='truth'){
  stat='匹配 '+row.pairs.length+' / '+real+'　未匹配实拍 '+(real-row.pairs.length)+'　额外预测 '+(row.boxes.length-row.pairs.length);
  detail='越界色差 '+n(row.mae)+'　边缘误差 '+n(row.edge)+' 码值/像素'+(row.iou!=null?'　银车目视框 IoU '+n(row.iou,3):'')
 }
 return '<article><div class="bar"><b>'+names[side]+'</b><small>'+(side==='truth'?'原帧 '+f.target:'LPIPS '+n(row.lpips,4))+'</small></div>'+
  '<canvas width="448" height="256" id="full-'+side+'" class="full" aria-label="'+names[side]+'整图"></canvas>'+
  '<canvas width="448" height="144" id="zoom-'+side+'" class="detail" aria-label="'+names[side]+'放大图"></canvas>'+
  '<div class="stats"><b>'+stat+'</b><small>'+detail+'</small></div></article>'
}
function frameButtons(f){
 const host=$('atFrame');host.replaceChildren();
 const label=document.createElement('small');
 label.textContent=f.truth.length?'本帧实拍车框　·　从左到右':'本帧没有检测到实拍车框。';
 host.append(label);
 const ids=f.truth.map((box,i)=>i).sort((a,b)=>f.truth[a][0]-f.truth[b][0]);
 for(const [j,id] of ids.entries()){
  const button=document.createElement('button');
  const values=arms.map(a=>f[a].pairs.find(p=>p[0]===id)?.[2]);
  const value=values[1];
  button.className=value==null?'lost':value<.60?'warn':'hit';
  button.textContent='#'+(j+1)+'　'+values.map(x=>x==null?'未配对':n(x,4)).join(' → ');
  button.setAttribute('aria-pressed',String(chosen===id));
  button.onclick=()=>{
   pause();chosen=chosen===id?null:id;pin=null;look=null;
   $('segment').value='';$('zoom').checked=chosen!==null;
   draw();tracks()
  };
  host.append(button)
 }
}
function draw(){
 if(!current)return;
 const f=active().frames[t],s=segment(),idx=chosen??s?.real[t-s.start+1];
 const ref=look?look.boxes[t-4]:f.truth[idx];
 $('reviewFocus').hidden=!look;
 if(look)$('reviewNote').textContent='实拍估计　·　'+look.code+' '+look.title+'　'+
   (ref?positions[look.states[t-4]]+'。紫框标出实拍位置。':'此时刻无目视标记。');
 frameButtons(f);
 const focus=pin||(ref?[(ref[0]+ref[2])/2,(ref[1]+ref[3])/2]:[f.request>0?336:112,128]);
 const x=Math.round(Math.max(0,Math.min(224,focus[0]-112))),y=Math.round(Math.max(0,Math.min(184,focus[1]-36)));
 for(const a of sides){
  const full=$('full-'+a).getContext('2d'),detail=$('zoom-'+a),layer=$('layer').value;
  full.drawImage(current[a],0,0);
  for(const l of ['outside','void'])if(layer===l||layer==='both')full.drawImage(current[l],0,0);
  if($('boxes').checked){
   if(a==='truth')f.truth.forEach(rect=>box(full,rect,'#65e8ff'));
   else f[a].boxes.forEach((rect,i)=>box(full,rect,f[a].pairs.some(p=>p[1]===i)?'#63ffac':'#ffa956'));
  }
  if(ref&&($('boxes').checked||look))box(full,ref,'#f0adff',true);
  detail.hidden=!$('zoom').checked||!!(look&&!ref);
  if(!detail.hidden){
   const ctx=detail.getContext('2d');ctx.imageSmoothingEnabled=false;
   ctx.drawImage(current[a],x,y,224,72,0,0,448,144);box(full,[x+1,y+1,x+223,y+71],'#ffffff',true)
  }
 }
 const change=i=>f[i].pairs.map(p=>p[0]),a=change('baseline'),b=change('trial');
 $('summary').textContent='本帧相对上轮新增匹配 '+b.filter(j=>!a.includes(j)).length+' 框，失去匹配 '+a.filter(j=>!b.includes(j)).length+
  ' 框。越界 '+f.outside.toLocaleString('zh-CN')+' 像素，其中无来源 '+f.void.toLocaleString('zh-CN')+' 像素。'+
  (f.trial.iou!=null?'另列银车和目视框的重合度。':'')+(!$('zoom-truth').hidden?'白虚线内为放大区域，下方放大 2 倍，保留原图像素。':'')
}
function tracks(){
 const s=segment(),frames=active().frames;
 $('trackNote').textContent=s?'片段持续 '+s.real.length+' 帧。上轮匹配 '+s.baseline.filter(x=>x!=null).length+' 帧，本轮匹配 '+s.trial.filter(x=>x!=null).length+' 帧。':active().segments.length?'选择实拍片段，逐帧核对同一辆车。':'本窗没有持续至少三帧的实拍关联片段。';
 const cell=(i,label,c='')=>'<td class="'+(i>=4?'late ':'')+(i===t?'selected':'')+'"><button data-t="'+i+'" class="'+c+'">'+label+'</button></td>';
 let table='<thead><tr><th>预测时长</th>'+frames.map((_,i)=>'<th class="'+(i>=4?'late ':'')+(i===t?'selected':'')+'">'+sec(i)+' 秒</th>').join('')+'</tr></thead><tbody>';
 for(const a of arms)table+='<tr><td>'+names[a]+' · 整帧</td>'+frames.map((f,i)=>cell(i,f[a].pairs.length+' / '+f.truth.length)).join('')+'</tr>';
 if(s)for(const [j,a] of arms.entries())table+='<tr><td>'+names[a]+' · 片段</td>'+frames.map((f,i)=>{
  const k=i-s.start+1,e=s.edges[j][k-1];
  if(k<0||k>=s.real.length)return cell(i,'段外');
  if(s[a][k]==null)return cell(i,'未匹配','bad');
  if(e==='switch_risk'||e==='unlinked')return cell(i,e==='unlinked'?'断链':'疑似换车','bad');
  return cell(i,e==='continuous'?'连续':'匹配','ok')
 }).join('')+'</tr>';
 $('trackGrid').innerHTML=table+'</tbody>'
}
async function show(){
 const token=++seq,start=performance.now(),w=active(),f=w.frames[t];
 chosen=null;$('atFrame').replaceChildren();
 clearTimeout(timer);current=null;$('status').dataset.state='busy';$('status').textContent='正在同步';
 try{
  const images=await Promise.all([...sides,'outside','void'].map(async a=>{
   const im=new Image();im.src='frames/'+key+'/'+a+'-'+(t+1)+'.png';await im.decode();return [a,im]
  }));
  if(token!==seq)return;
  current=Object.fromEntries(images);
  $('tiles').innerHTML=sides.map(a=>card(a,f)).join('');
  $('clock').textContent=sec(t)+' 秒';
  $('place').textContent=key+'　·　截止原帧 '+w.cutoff+' → '+f.target+'　·　实际间隔 '+n(f.elapsed,3)+' 秒　·　请求 '+deg(f.request)+'　·　记录 '+deg(f.recorded);
  [...$('timeline').children].forEach((b,i)=>{b.classList.toggle('active',i===t);b.setAttribute('aria-current',String(i===t))});
  draw();tracks();
  $('status').textContent=(t>=4?'后四帧':'前四帧')+'　·　已同步 '+(t+1)+' / 8';$('status').dataset.state='ready';
  if(playing)timer=setTimeout(step,Math.max(0,1000/+$('speed').value-performance.now()+start));
 }catch(err){
  if(token!==seq)return;
  pause();$('tiles').replaceChildren();$('trackGrid').replaceChildren();$('place').textContent=$('clock').textContent=$('summary').textContent='';
  $('status').textContent='无法加载，请检查 frames/'+key+' 中第 '+(t+1)+' 帧。';$('status').dataset.state='error';console.error(err)
 }
}
function step(){t=(t+1)%8;show()}
function seek(i){pause();t=Math.max(0,Math.min(7,i));show()}
function select(k,focus=null){
 pause();pin=focus;look=null;
 const keys=d.groups[$('group').value].keys;
 key=keys.includes(k)?k:keys[0];
 menu('case',keys.map(k=>[k,k+' · '+deg(d.cases[k].frames[7].request)]));$('case').value=key;
 const seg=active().segments;
 menu('segment',seg.length?[['','查看整帧'],...seg.map((s,i)=>[i,'实拍片段 '+(i+1)+'　'+sec(s.start-1)+' 至 '+sec(s.start+s.real.length-2)+' 秒'])]:[['','无连续片段']]);
 $('segment').disabled=!seg.length;show()
}
function move(q){
 const keys=d.groups[$('group').value].keys;select(keys[(keys.indexOf(key)+keys.length+q)%keys.length])
}
function review(){
 const table=$('review');
 table.innerHTML='<thead><tr><th>窗口</th><th>实拍估计</th>'+[4,5,6,7].map(i=>'<th>'+sec(i)+' 秒</th>').join('')+'</tr></thead><tbody></tbody>';
 for(const id of d.groups.large_right.keys)for(const item of d.cases[id].review){
  const row=table.tBodies[0].insertRow();
  row.insertCell().textContent=id;row.insertCell().textContent=item.code+'　'+item.title;
  for(const [i,state] of [...item.states].entries()){
   const cell=row.insertCell();
   if(state==='-'){cell.textContent='无标记';continue}
   const link=document.createElement('button');link.textContent=positions[state];
   link.onclick=()=>{
    $('group').value='large_right';$('boxes').checked=false;$('zoom').checked=true;
    $('layer').value='none';t=i+4;select(id);look=item;$('stage').scrollIntoView()
   };
   cell.append(link)
  }
 }
 $('clearReview').onclick=()=>{look=null;$('boxes').checked=true;$('zoom').checked=false;draw()};
}
function highlights(){
 const late=[];
 for(const id of d.groups.large_right.keys)d.cases[id].frames.forEach((f,i)=>{
  if(i<4)return;
  const before=f.baseline.pairs.map(p=>p[0]),after=f.trial.pairs.map(p=>p[0]);
  late.push({id,i,f,extra:f.trial.boxes.length-after.length,miss:f.truth.length-after.length,
    gained:after.filter(v=>!before.includes(v)),lost:before.filter(v=>!after.includes(v))})
 });
 function add(title,r,which,sub){
  const b=document.createElement('button');
  b.innerHTML='<b>'+title+'</b><small>'+r.id+'　'+sec(r.i)+' 秒　·　'+sub+'</small>';
  b.onclick=()=>{
   $('group').value='large_right';$('boxes').checked=true;
   const box=r.f.truth[which],point=box?[(box[0]+box[2])/2,(box[1]+box[3])/2]:null;
   $('zoom').checked=!!point;t=r.i;select(r.id,point);
   const idx=active().segments.findIndex(s=>s.real[t-s.start+1]===which);
   $('layer').value=title.includes('越界')?'both':'none';
   if(idx>=0)$('segment').value=idx;
   else $('segment').value='';
   $('stage').scrollIntoView()
  };
  $('events').append(b)
 }
 for(const [k,label] of [['gained','新找回的匹配'],['lost','相对上轮丢失的匹配']]){
  const r=late.filter(v=>v[k].length).sort((a,b)=>b.i-a.i||b[k].length-a[k].length)[0];
  if(r)add(label,r,r[k][0],r[k].length+' 框')
 }
 for(const [k,label] of [['miss','未匹配实拍框最多'],['extra','额外预测框最多']]){
  const r=late.slice().sort((a,b)=>b[k]-a[k]||b.i-a.i)[0];
  if(!r[k])continue;
  const box=k==='miss'?r.f.truth.findIndex((_,j)=>!r.f.trial.pairs.some(p=>p[0]===j)):null;
  add(label,r,box,r[k]+' 框')
 }
 const fragile=late.flatMap(r=>r.f.trial.pairs.map(pair=>({r,pair}))).sort((a,b)=>a.pair[2]-b.pair[2])[0];
 if(fragile)add('重合度最低的已配对车辆',fragile.r,fragile.pair[0],'交并比 '+n(fragile.pair[2],4));
 for(const [field,label] of [['mae','越界色差'],['edge','越界边缘误差']]){
  const rows=late.filter(v=>v.f.trial[field]!=null);
  const delta=v=>v.f.trial[field]-v.f.baseline[field];
  const worst=rows.sort((a,b)=>delta(b)-delta(a))[0];
  if(worst&&delta(worst)>0)add(label+'上升最多',worst,null,'上升 '+n(delta(worst),3))
 }
 const r=late.find(r=>r.id==='curve-01'&&r.i===7);if(r.f.trial.iou!=null)add('银车末帧目视框',r,null,'交并比 '+n(r.f.trial.iou,3))
}
function plot(g,field,label){
 const values=arms.map(a=>g[a].time.map(v=>v[field])), isRate=field==='recall';
 const max=isRate?1:Math.max(4,4*Math.ceil(Math.max(...values.flat())/4));
 const x=i=>74+i*78, y=v=>189-155*v/max, marks=v=>isRate?pct(v).replace('.00%','%'):n(v,0);
 let svg='<svg viewBox="0 0 660 255" role="img" aria-label="'+label+'"><rect x="347" y="25" width="308" height="205" fill="#e8f7f2"/>';
 for(let k=0;k<=4;k++){
  const v=k*max/4;
  svg+='<path d="M60 '+y(v)+'H645" stroke="#d6e2e8"/><text x="50" y="'+(y(v)+5)+'" fill="#536a7b" font-size="14" text-anchor="end">'+marks(v)+'</text>'
 }
 for(let i=0;i<8;i++){
  svg+='<text x="'+x(i)+'" y="216" text-anchor="middle" fill="#375467" font-size="14">'+sec(i)+'</text>';
  svg+='<text x="'+x(i)+'" y="243" text-anchor="middle" fill="#597182" font-size="13">'+g.trial.time[i][field+'Trips']+'</text>'
 }
 svg+='<text x="50" y="216" text-anchor="end" font-size="13">秒</text><text x="50" y="243" text-anchor="end" font-size="13">行程</text>';
 values.forEach((vals,j)=>{
  const color=j?'#007568':'#405d9e';
  vals.forEach((v,i)=>{
   if(v==null)return;
   if(i&&vals[i-1]!=null)svg+='<path d="M'+x(i-1)+' '+y(vals[i-1])+'L'+x(i)+' '+y(v)+'" stroke="'+color+'" stroke-width="3" stroke-dasharray="'+(j?'none':'6 4')+'"/>';
   const title=names[arms[j]]+' '+sec(i)+' 秒 '+(isRate?pct(v):n(v));
   svg+='<g fill="'+color+'"><title>'+title+'</title>'+(j?'<circle cx="'+x(i)+'" cy="'+y(v)+'" r="4.1"/>':'<rect x="'+(x(i)-5)+'" y="'+(y(v)-5)+'" width="10" height="10" fill="white" stroke="'+color+'" stroke-width="2"/>')+'</g>'
  })
 });
 return '<figure><figcaption>'+label+'</figcaption>'+svg+'</svg></figure>'
}
function stats(){
 const g=d.groups[$('scope').value];
 $('plots').innerHTML=plot(g,'recall','按有效行程平均的召回率 ↑')+plot(g,'mae','越界色差 ↓（RGB 码值）');
 $('denom').textContent=g.label+'，共 '+g.keys.length+' 窗、'+g.routes+' 个行程。横轴下方列出各时刻参与统计的行程数。';
 const cols=['版本','时段','匹配 / 实拍框','按框召回 ↑','行程召回 ↑','额外预测','查准率 ↑','越界色差 ↓','越界边缘误差 ↓','无来源色差 ↓','LPIPS ↓'];
 let strict='<thead><tr><th>版本</th><th>时段</th><th>交并比 ≥ 0.50</th><th>≥ 0.55</th><th>≥ 0.60</th><th>≥ 0.70</th></tr></thead><tbody>';
 let out='<thead><tr>'+cols.map(c=>'<th>'+c+'</th>').join('')+'</tr></thead><tbody>';
 for(const [k,name] of [['last','末帧'],['late','后四帧'],['all','全八帧']])for(const a of arms){
  const r=k==='last'?g[a].time[7]:g[a][k];
  const cells=[names[a],name,r.hits+' / '+r.total,pct(r.pooled),pct(r.recall),r.extra,pct(r.precision),n(r.mae,4),n(r.edge,4),n(r.voidMae,4),n(r.lpips,5)];
  if(k!=='all')strict+='<tr class="'+a+'"><td>'+names[a]+'</td><td>'+name+'</td>'+r.strict.map(count=>'<td>'+count+' / '+r.total+'</td>').join('')+'</tr>';
  out+='<tr class="'+a+'">'+cells.map(x=>'<td>'+x+'</td>').join('')+'</tr>'
 }
 $('metrics').innerHTML=out+'</tbody>';$('strict').innerHTML=strict+'</tbody>'
}
function setup(){
 const right=d.groups.large_right,c=d.groups.curves;
 const receipt=d.evidence.trial;
 $('result').className=receipt.failed.length?'bad':'ok';
 $('result').textContent='47 窗离线验收　·　'+d.arm+' 通过 '+(receipt.checks-receipt.failed.length)+' / '+receipt.checks+
  ' 项。'+(receipt.failed.length?'仍未通过 '+receipt.failed.join('、')+'。':'')+'本页仅展示开发回放，线上版本保持不变。';
 function tile(label,format,extra){
  return '<div><small>'+label+'</small><b>'+format('baseline')+' → <span class="metric">'+format('trial')+'</span></b>'+extra+'</div>'
 }
 const hits=r=>'本轮 '+r.hits+' / '+r.total+' 框';$('heroArm').textContent=d.arm;
 $('kpi').innerHTML=tile('5 个大右转　·　末帧按框召回 ↑',a=>pct(right[a].time[7].pooled),hits(right.trial.time[7]))+
  tile('5 个大右转　·　后四帧按框召回 ↑',a=>pct(right[a].late.pooled),hits(right.trial.late))+
  tile('24 个弯道窗　·　后四帧越界色差 ↓',a=>n(c[a].late.mae,4),c.trial.late.maeTrips+' 个有效行程');
 const compare=fn=>arms.map(fn).join(' → ');
 $('focusStats').textContent='5 个大右转　·　末帧按严格标准匹配 '+compare(a=>right[a].time[7].strict[2]+' / '+right[a].time[7].total)+
 ' 框（重合度 ≥ 0.60）　·　后四帧相邻连续匹配 '+compare(a=>d.evidence[a].linked+' / '+d.evidence[a].opportunities)+
 ' 对　·　越界边缘误差 '+compare(a=>n(right[a].late.edge,4))+' 码值/像素。';
 $('trialName').textContent='● 本轮 '+d.arm;
 $('timing').textContent='GB10 离线单窗耗时包含检测和跟踪。P95 为约 95% 窗口不超过的耗时。'+arms.map(a=>{
  const v=d.times[a];return names[a]+' 中位 '+n(v.median,3)+' 秒，P95 '+n(v.p95,3)+' 秒，0.8 秒内完成 '+v.within_horizon+' / 47 窗。'
 }).join(' ');
 for(const a of arms)[...d.links[a],d.evidence[a].path].forEach((path,i)=>{
  const link=document.createElement('a');link.href=path;link.textContent=names[a]+[' 画面评分',' 车辆评分',' 完整判定'][i];$('links').append(link)
 });
 for(let i=0;i<8;i++){
  const b=document.createElement('button');b.className=i>=4?'late':'';b.textContent=sec(i);b.onclick=()=>seek(i);$('timeline').append(b)
 }
 menu('group',ranges);$('group').value='all';menu('scope',ranges);$('scope').onchange=stats;
 $('group').onchange=()=>select(key);$('case').onchange=e=>select(e.target.value);
 $('prev').onclick=()=>move(-1);$('next').onclick=()=>move(1);
 $('play').onclick=()=>{if(playing)pause();else{playing=true;$('play').textContent='Ⅱ 暂停';step()}};
 $('boxes').onchange=draw;$('layer').onchange=draw;$('zoom').onchange=()=>{pin=null;chosen=null;draw()};
 $('segment').onchange=()=>{if(current){look=null;chosen=null;pin=null;$('boxes').checked=true;$('zoom').checked=!!segment();tracks();draw()}};
 $('trackGrid').onclick=e=>{if(e.target.dataset.t!=null){look=null;$('boxes').checked=true;pin=null;seek(+e.target.dataset.t);$('stage').scrollIntoView()}};
 $('tiles').onclick=e=>{
  if(!current||!e.target.classList.contains('full'))return;
  const r=e.target.getBoundingClientRect();
  chosen=null;look=null;pin=[448*(e.clientX-r.left)/r.width,256*(e.clientY-r.top)/r.height];$('zoom').checked=true;draw()
 };
 document.addEventListener('keydown',e=>{
  if(e.ctrlKey||e.altKey||e.metaKey||['INPUT','SELECT','A'].includes(e.target.tagName))return;
  if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();seek(t+(e.key==='ArrowRight'?1:-1))}
  if(e.code==='Space'&&e.target.tagName!=='BUTTON'){e.preventDefault();$('play').click()}
 });
 document.addEventListener('visibilitychange',()=>{if(document.hidden)pause()});
 review();highlights();stats();select(key)
}
setup();
</script></body></html>
