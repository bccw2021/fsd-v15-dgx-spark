<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FlashRender · 同帧对照</title>
<style>
:root {
  color-scheme:dark; --bg:#101419; --panel:#191f27; --edge:#303944; --text:#f2f5f8;
  --muted:#abb9c9; --teal:#70e4cb; --yellow:#ffda79; --blue:#99beff;
  font:14px/1.5 system-ui,"Noto Sans CJK SC","Microsoft YaHei",sans-serif;
  font-variant-numeric:tabular-nums;
}
* { box-sizing:border-box }
body,h1,h2,p,figure { margin:0 }
body { background:var(--bg); color:var(--text) }
main { width:min(95%,1880px); margin:22px auto 30px }
h1 { font-size:clamp(20px,2vw,28px); letter-spacing:-.025em }
h2 { font-size:16px }
button,select { color:inherit; font:inherit; cursor:pointer; background:#202731; border:1px solid #414c5a;
  border-radius:6px; line-height:1.2; padding:8px 10px; max-width:100%; min-height:36px }
select { padding-right:5px }
button:hover,select:hover { border-color:var(--muted) }
button:disabled { opacity:.38; cursor:default }
:focus-visible { outline:2px solid var(--yellow); outline-offset:3px }
[hidden] { display:none !important }
.line,.group { display:flex; align-items:center; gap:8px; flex-wrap:wrap; min-width:0 }
.line { justify-content:space-between }
.soft { color:var(--muted) }
#logo { width:38px; height:38px; color:var(--teal); margin-right:4px }
#scope { font-size:15px }
#warning { color:var(--yellow); font-weight:700; margin-bottom:12px }
#switcher { margin-top:16px; border-top:1px solid var(--edge); padding-top:16px }
#clip { width:302px; font-weight:600 }
#route { gap:2px 15px; overflow-wrap:anywhere; font-size:13px }
#transport { display:grid; grid-template-columns:auto 1fr; align-items:center; gap:18px;
  padding:14px 0; border-bottom:1px solid var(--edge) }
#playback { display:grid; gap:7px }
#play { background:var(--teal); color:#0b2a28; font-weight:750; border-color:transparent; min-width:68px }
#play:hover { background:#9ef7e1 }
#playback .group { gap:5px }
#rate { width:100%; text-align:center; min-height:31px; padding:4px; font-size:13px }
#strip { display:grid; grid-template-columns:repeat(8,minmax(0,1fr)); gap:8px }
#strip button { padding:0; overflow:hidden; background:#171e26; color:#bac5d4; border-color:var(--edge); font-size:13px }
#strip button:hover { color:var(--text); border-color:var(--muted) }
#strip button[aria-pressed=true] { background:#173735; color:var(--teal); border-color:var(--teal); font-weight:700 }
#strip img { display:block; width:100%; height:clamp(46px,4.1vw,74px); object-fit:cover; opacity:.73 }
#strip button[aria-pressed=true] img,#strip button:hover img { opacity:1 }
#strip span { display:block; margin:5px 0 }
#toolbar { margin:14px 0 }
#stamp { display:flex; flex-wrap:wrap; gap:2px 15px; align-items:baseline }
#stamp strong { font-size:20px; color:var(--teal); min-width:70px }
#toolbar .group { gap:6px }
#toolbar button,#toolbar select { min-height:32px; padding:5px 8px; font-size:13px }
#toolbar label { cursor:pointer; color:var(--muted); font-size:13px }
input { cursor:pointer; accent-color:var(--teal); vertical-align:-1px }
#status[data-state=error] { color:#ffa580; overflow-wrap:anywhere }
#cards { display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:12px }
#cards[data-view="3"] { grid-template-columns:repeat(3,minmax(0,1fr)) }
#cards[data-view="2"] { grid-template-columns:repeat(2,minmax(0,1fr)) }
article { --accent:var(--muted); background:var(--panel); border:1px solid var(--edge); border-radius:8px;
  padding:0 9px 6px; min-width:0; overflow:hidden }
article[data-arm="real"] { --accent:var(--text) }
article[data-arm="I"] { --accent:var(--blue) }
article[data-arm="V3"] { --accent:var(--teal); border-color:#438f85; background:#152827 }
article[data-arm="heat"] { --accent:var(--yellow) }
article h2 { color:var(--accent); padding:10px 1px; line-height:1.45 }
.full { display:block; width:100%; min-height:0; padding:0; background:none; border:0; border-radius:0;
  cursor:crosshair; position:relative }
.full i { position:absolute; pointer-events:none; outline:2px solid var(--yellow); outline-offset:-1px;
  box-shadow:0 0 0 1px #000b, inset 0 0 0 2px #000b }
.no-box .full i { display:none }
canvas { display:block; width:100%; height:auto }
.cut { image-rendering:pixelated }
.detail { display:block; font-size:12px; padding:5px 0; color:var(--muted) }
.stats { margin-top:5px }
.stats div { display:flex; justify-content:space-between; align-items:center; gap:3px; flex-wrap:wrap;
  min-height:32px; color:var(--muted); font-size:13px }
.stats div+div { border-top:1px solid #8899ab30 }
.stats b { color:var(--text); font-weight:600; font-size:14px }
[data-arm="V3"] .stats div:first-child b { color:var(--teal) }
.scale { display:inline-block; flex:1; min-width:24px; height:9px; margin:0 4px; border-radius:3px;
  background:linear-gradient(to right,#0d1728,#38317c,#983687,#ed5b4e,#ffdd72) }
#guide { margin:11px 0 17px; font-size:13px }
#focus { color:var(--yellow) }
footer { display:grid; gap:25px; grid-template-columns:1fr 1fr; padding:14px 0;
  border-top:1px solid var(--edge); font-size:13px; line-height:1.8; color:var(--muted) }
footer b { color:var(--text); padding-right:6px }
@media(max-width:1150px) {
  #cards { gap:8px }
  article { padding:0 6px 5px }
  article h2 { font-size:14px }
  .stats div,.stats b { font-size:12px }
}
@media(max-width:960px) {
  #cards { grid-template-columns:repeat(3,minmax(0,1fr)) }
  #strip { gap:4px }
  #transport { gap:9px }
}
@media(max-width:720px) {
  main { margin-top:12px }
  #cards,#cards[data-view="3"] { grid-template-columns:repeat(2,minmax(0,1fr)) }
  #transport { display:flex; flex-direction:column-reverse; align-items:stretch }
  #playback { display:flex; flex-wrap:wrap; justify-content:space-between }
  #rate { width:auto }
  #strip { grid-template-columns:repeat(4,minmax(0,1fr)) }
  #strip img { height:36px }
  #strip span { margin:3px 0 }
  #switcher .group { display:grid; grid-template-columns:auto 1fr auto; gap:4px; width:100% }
  #clip { min-width:0; width:100% }
  #scope,#route { font-size:12px }
  footer { grid-template-columns:1fr; gap:9px }
}
@media(max-width:390px) {
  #logo { width:26px; height:30px }
  button,select { padding:6px; font-size:12px }
  .stats div,.stats b { font-size:11px }
  article h2 { font-size:13px }
}
</style>
</head>
<body>
<main>
<noscript>请启用本地 JavaScript 查看无损回放。</noscript>
<div id="warning" hidden>界面测试副本 · V3 栏复用 V2 I 画面，未测 FlashRender。热图也来自 V2 I。</div>
<header class="line">
  <div class="group">
    <svg id="logo" viewBox="0 0 40 40" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linejoin="round">
      <path d="M3 13 20 4l17 9-17 9z"/><path d="m3 20 17 9 17-9m-34 7 17 9 17-9"/>
    </svg>
    <h1>FlashRender <span class="soft">·</span> 同帧对照</h1>
  </div>
  <div class="soft" id="scope"></div>
</header>
<div id="switcher" class="line">
  <div class="group">
    <button id="before" aria-label="上一窗口">‹ 上一窗</button>
    <select id="clip" aria-label="选择回放窗口"></select>
    <button id="after" aria-label="下一窗口">下一窗 ›</button>
  </div>
  <span class="group soft" id="route"><span id="trip"></span><span id="speed"></span></span>
</div>
<div id="transport">
  <div id="playback">
    <div class="group">
      <button id="prev" title="上一帧" aria-label="上一帧">←</button>
      <button id="play">播放</button>
      <button id="next" title="下一帧" aria-label="下一帧">→</button>
    </div>
    <select id="rate" aria-label="回放速度">
      <option value="500">每秒 2 帧</option><option value="200">每秒 5 帧</option><option value="100">每秒 10 帧</option>
    </select>
  </div>
  <div id="strip" role="group" aria-label="按实拍缩略图跳转到未来帧"></div>
</div>
<div id="toolbar" class="line">
  <div id="stamp"><strong id="time"></strong><span id="status" role="status"></span><span class="soft" id="timing"></span></div>
  <div class="group">
    <select id="view" aria-label="显示画面">
      <option value="5">全部五图</option><option value="3">实拍、V3、V2</option><option value="2">实拍、V3</option>
    </select>
    <select id="zoom" aria-label="联动放大倍率">
      <option value="2">放大 2 倍</option><option value="4" selected>放大 4 倍</option><option value="8">放大 8 倍</option>
    </select>
    <button id="center">回到中心</button>
    <label><input id="box" type="checkbox" checked> 显示框</label>
  </div>
</div>
<section id="cards" aria-label="同步画面和局部放大"></section>
<div id="guide" class="line soft">
  <span>点击任意上图，联动放大同一区域。方向键切帧，空格播放或暂停。</span>
  <span id="focus"></span>
</div>
<footer>
  <p><b>怎样读图</b>全图色差为该帧相对实拍的 RGB 平均绝对误差，范围 0 至 255，越小越好。热图按像素取三通道绝对误差均值，达到 64 色阶后统一显示亮黄。放大框只改变显示，单帧结果不能代表整段行程。</p>
  <p><b>离线核验</b>comma2k19 单前视历史回放，<span id="groups"></span>。448 × 256 像素，种子 17。只看未来 8 帧，排除当前重建。重复基线使用截止实拍。实车转角来自融合定位，模型请求为相机目标转角，均以截止帧为起点。播放速度与推理耗时无关。</p>
</footer>
</main>
<script>
"use strict";
const cases = @@DATA;
const $ = id => document.getElementById(id);
const clip = $("clip"), cards = $("cards"), statusLine = $("status"), fixture = cases[0].fixture;
const arms = ["real", "V3", "I", "repeat", "heat"];
const titles = ["实拍参考", fixture ? "V2 I 副本" : "V3 · FlashRender", "V2 · I", "重复截止帧", fixture ? "副本误差热图" : "V3 · 误差热图"];
const panels = {}, ticks = [];
let frame = 8, pending = 0, pin = [224,128], playing = false, timer;
const stamp = i => "+" + (i / 10).toFixed(1) + " 秒";
const source = (key, arm, i) => "viewer-images/" + key + "/" + arm + "-" + i + ".png";
const degrees = a => (a < 0 ? "左转 " : a > 0 ? "右转 " : "") + Math.abs(a).toFixed(2) + "°";

$("warning").hidden = !fixture;
if (fixture) document.title = "测试副本 · " + document.title;
$("scope").textContent = "V3 单前视　·　" + cases.length + " 个窗口　·　" +
  new Set(cases.map(c => c.route)).size + " 条行程　·　" + (cases.length * 8) + " 个时刻";
const curves = cases.filter(c => c.key.startsWith("curve-")).length;
$("groups").textContent = "弯道 " + curves + " 窗，常规 " + (cases.length - curves) + " 窗";
for (const c of cases) {
  const group = c.key.startsWith("curve-") ? "弯道" : "常规";
  clip.add(new Option(group + "　" + c.key + "　·　截止 " + c.cutoff, c.key));
}
for (let i = 1; i <= 8; i++) {
  const button = document.createElement("button");
  button.innerHTML = '<img alt=""><span>' + stamp(i) + '</span>';
  button.onclick = () => seek(i);
  ticks.push(button);
  $("strip").append(button);
}
for (const [j,arm] of arms.entries()) {
  const article = document.createElement("article");
  article.dataset.arm = arm;
  article.innerHTML = '<h2>' + titles[j] + '</h2><button class="full" aria-label="在' + titles[j] +
    '中选择放大区域"><canvas width="448" height="256"></canvas><i></i></button>' +
    '<span class="detail"></span><canvas width="448" height="256" class="cut" aria-label="' +
    titles[j] + '局部放大"></canvas><div class="stats"></div>';
  cards.append(article);
  const find = selector => article.querySelector(selector);
  panels[arm] = {article, full:find(".full canvas"), box:find("i"), cut:find(".cut"),
                 detail:find(".detail"), stats:find(".stats")};
  find(".full").onclick = event => {
    const b = event.currentTarget.getBoundingClientRect();
    pin = event.detail ? [448 * (event.clientX - b.left) / b.width,
                          256 * (event.clientY - b.top) / b.height] : [224,128];
    zoom();
  };
}

function zoom() {
  const z = +$("zoom").value, w = 448 / z, h = 256 / z;
  const x = Math.max(0, Math.min(448-w, Math.round(pin[0]-w/2)));
  const y = Math.max(0, Math.min(256-h, Math.round(pin[1]-h/2)));
  for (const p of Object.values(panels)) {
    p.box.style.cssText = "left:" + (100*x/448) + "%;top:" + (100*y/256) +
                          "%;width:" + (100/z) + "%;height:" + (100/z) + "%";
    const ctx = p.cut.getContext("2d");
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(p.full, x,y,w,h, 0,0,448,256);
    p.detail.textContent = "局部放大　" + z + "×";
  }
  $("focus").textContent = "选区左上角 (" + x + ", " + y + ")　·　" + w + " × " + h + " 像素";
}

function metrics(arm, c, f) {
  const row = (label,value) => "<div>" + label + "<b>" + value + "</b></div>";
  if (arm === "real") return row("实拍原帧",f.id) + row("实车转角",degrees(f.yaw.real));
  if (arm === "heat") return row("单像素色差","色阶") + '<div>0<i class="scale"></i>64+</div>';
  return row("全图色差",f.mae[arm].toFixed(2)) +
    (arm === "repeat" ? row("固定原帧",c.cutoff) : row("请求转角",degrees(f.yaw[arm])));
}

async function readImage(path) {
  const img = new Image();
  img.src = path;
  try { await img.decode(); } catch { throw Error("无法读取 " + path); }
  if (img.naturalWidth !== 448 || img.naturalHeight !== 256) throw Error("尺寸错误 " + path);
  return img;
}

async function load(index, i) {
  // Commit an entire matching set in one repaint. Discard late decodes from earlier seeks.
  const token = ++pending, c = cases[index], f = c.frames[i-1];
  if ($("strip").dataset.key !== c.key) {
    pin = [224,128];
    ticks.forEach((b,n) => b.firstChild.src = source(c.key,"real",n+1));
    $("strip").dataset.key = c.key;
  }
  clip.selectedIndex = index;
  frame = i;
  ticks.forEach((b,n) => b.setAttribute("aria-pressed", n === i-1));
  $("time").textContent = stamp(i);
  $("prev").disabled = i === 1;
  $("next").disabled = i === 8;
  $("trip").textContent = c.route;
  $("speed").textContent = "截止车速 " + c.speed.toFixed(2) + " m/s";
  $("timing").textContent = "";
  $("focus").textContent = "";
  cards.style.visibility = "hidden";
  statusLine.dataset.state = "pending";
  statusLine.textContent = "读取五张画面…";
  try {
    const images = await Promise.all(arms.map(arm => readImage(source(c.key,arm,i))));
    if (token !== pending) return;
    arms.forEach((arm,j) => {
      const p = panels[arm];
      p.full.getContext("2d").drawImage(images[j],0,0);
      p.full.dataset.frame = c.key + "-" + i;
      p.stats.innerHTML = metrics(arm,c,f);
    });
    zoom();
    cards.style.visibility = "visible";
    statusLine.dataset.state = "ready";
    statusLine.textContent = "原帧 " + c.cutoff + " → " + f.id + "　·　间隔 " + f.ms.toFixed(2) + " ms";
    $("timing").textContent = fixture ? "V3 未测" : "V3 本窗总耗时 " + c.seconds.toFixed(3) + " 秒";
    try { history.replaceState(null, "", "#case=" + c.key + "&t=" + i); } catch {}
    if (playing) timer = setTimeout(advance, +$("rate").value);
  } catch (error) {
    if (token !== pending) return;
    stop();
    statusLine.dataset.state = "error";
    statusLine.textContent = error.message + "，请检查本地图片。";
  }
}

function stop() { playing = false; clearTimeout(timer); $("play").textContent = "播放"; }
function seek(i) { stop(); load(clip.selectedIndex, Math.min(8,Math.max(1,i))); }
function change(delta) { stop(); load((clip.selectedIndex + delta + cases.length) % cases.length, frame); }
function advance() { load(clip.selectedIndex, frame % 8 + 1); }
function toggle() {
  if (playing) return stop();
  playing = true;
  $("play").textContent = "暂停";
  advance();
}
$("before").onclick = () => change(-1);
$("after").onclick = () => change(1);
clip.onchange = () => change(0);
$("prev").onclick = () => seek(frame-1);
$("next").onclick = () => seek(frame+1);
$("play").onclick = toggle;
$("zoom").onchange = zoom;
$("center").onclick = () => { pin = [224,128]; zoom(); };
$("box").onchange = () => cards.classList.toggle("no-box", !$("box").checked);
$("view").onchange = () => {
  cards.dataset.view = $("view").value;
  arms.forEach((arm,j) => panels[arm].article.hidden = j >= +$("view").value);
};
document.addEventListener("keydown", e => {
  if (e.altKey || e.metaKey || e.ctrlKey || e.target.matches("select,input")) return;
  if (["ArrowLeft","ArrowRight"].includes(e.key)) {
    e.preventDefault();
    seek(frame + (e.key === "ArrowLeft" ? -1 : 1));
  }
  if (e.code === "Space" && !e.target.matches("button")) { e.preventDefault(); toggle(); }
});
document.addEventListener("visibilitychange", () => { if (document.hidden) stop(); });
function restore() {
  stop();
  const query = new URLSearchParams(location.hash.slice(1)), t = +query.get("t");
  const index = cases.findIndex(c => c.key === query.get("case"));
  load(Math.max(0,index), Number.isInteger(t) && t >= 1 && t <= 8 ? t : 8);
}
window.addEventListener("hashchange",restore);
restore();
</script>
</body>
</html>
