"""Render a self-contained local trajectory inspection page with lossless contact images."""
import argparse
import json
import re
from pathlib import Path
from PIL import Image
import numpy as np
from .motion import OUT, ROOT, GROUPS, read, sha, verify

NAMES={'train':'训练','validation':'验证','dev':'开发'}


def make(check):
    manifest=read(OUT/'manifest.json');audit=read(OUT/'audit.json')
    verify(audit['manifest_sha']==sha(OUT/'manifest.json'),'audit manifest changed')
    data=[]
    for r in manifest['rows']:
        file=OUT/r['target_file']
        verify(sha(file)==r['target_sha256'] and sha(ROOT/r['input_file'])==r['input_sha256'],'sample changed')
        with np.load(file) as z,np.load(ROOT/r['input_file']) as obs:
            rgb=z['target_rgb'];frames=[obs['rgb'][-1],*rgb[[19,39,59]]]
            sample=np.vstack([np.hstack(frames[:2]),np.hstack(frames[2:])])
            path=OUT/(r['key']+'.png')
            if not check:Image.fromarray(sample).save(path)
            with Image.open(path) as im:
                verify(np.array_equal(np.asarray(im),sample),'different sample')
            data.append(dict(key=r['key'],day=r['day'],split=NAMES[r['split']],file=r['target_file'],a=r['cutoff_id'],
                             dt=[0,*z['delta_s'].tolist()],xy=[[0,0],*z['center_flu_m'][:,:2].tolist()],
                             yaw=[0,*z['yaw_right_deg'].tolist()],d=r['end_displacement_m'],n=r['translated_pairs'],
                             dist={k:v['distance_m'] for k,v in r['orbit'].items()},
                             err={k:v['angle_deg'] for k,v in r['orbit'].items()}))
    page=HTML.replace('__DATA__',json.dumps(dict(rows=data,summary=manifest['summary'],audit=audit,
        version=f"Python {manifest['python']} · NumPy {manifest['numpy']} · OpenCV {manifest['opencv']} · PyAV {manifest['av']}"),
        ensure_ascii=False,allow_nan=False,separators=(',',':')))
    target=OUT/'index.html'
    if not check:target.write_text(page)
    verify(target.read_text()==page,'report changed')
    for link in re.findall(r'href="([^"]+)"',page.split('<script>')[0]):
        if not link.startswith('#'):verify((OUT/link).is_file(),link)
    print('12 exact contact sheets from 48 original views. HTML and static links verified.')


def browser():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        b=pw.chromium.launch(headless=True)
        p=b.new_page(viewport=dict(width=1440,height=960))
        errors=[]
        p.on('pageerror',lambda x:errors.append(str(x)))
        p.on('requestfailed',lambda r:errors.append(r.url))
        p.goto((OUT/'index.html').as_uri())
        assert p.locator('#routes tr').count()==12
        for i in range(12):
            p.locator('#routes button').nth(i).click()
            key=p.locator('#picker').input_value()
            p.wait_for_function('(k)=>{let x=document.querySelector("#photo");return x.complete&&x.naturalWidth===896&&x.src.endsWith(k+".png")}',arg=key)
            assert p.locator('#traj polyline').count()==3 and p.locator('#yaw polyline').count()==3
            assert (OUT/p.locator('#download').get_attribute('href')).is_file()
        for w in [1440,390]:
            p.set_viewport_size({'width':w,'height':900})
            assert p.evaluate('document.documentElement.scrollWidth<=innerWidth')
        assert not errors,errors
        p.close();b.close()
        print('Browser passed. All 12 selections, images, plots, data links and desktop/mobile layouts.')


HTML="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>真实相机位移和 60° 环绕｜单前视</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eef4f3;color:#173640;font:16px/1.65 system-ui,"Noto Sans CJK SC",sans-serif}main{max-width:1160px;margin:auto;padding:22px}
header,section{background:white;border:1px solid #d9e4e4;border-radius:16px;padding:22px 25px;margin-bottom:16px}
header{background:#12303d;color:white}h1,h2,h3{line-height:1.35;margin:.25em 0 .5em}h1{font-size:clamp(26px,3vw,34px)}h2{font-size:22px}h3{font-size:17px}
p{margin:10px 0}a,button{color:#006c60;text-underline-offset:4px}button{cursor:pointer;background:none;border:none;font:inherit;text-decoration:underline}select{font:inherit;border-radius:8px;padding:6px;border:1px solid #aac1c3;background:white}
.label{font-weight:650;font-size:14px;letter-spacing:1px;color:#076e63}header .label{color:#9edbc8}header p{color:#d1e4e7}
.metrics{display:flex;flex-wrap:wrap;gap:22px}.metrics div{border-left:2px solid #80cbb8;padding-left:12px;font-size:14px}.metrics b{display:block;font-size:24px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}.grid>*{min-width:0}.row{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
img,svg{width:100%;display:block}img{border-radius:8px}figure{margin:8px 0}figcaption,.minor{color:#526d75;font-size:14px}
.scroll{overflow:auto}table{font-size:14px;width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:8px 12px;border-bottom:1px solid #e4ebeb}th{background:#edf4f4}td:first-child,th:first-child{text-align:left}tr.selected{background:#e8f6ec}
legend{padding:4px;color:#344d59}svg{font:12px system-ui}.key{font-size:14px;font-weight:650;margin:4px 0 10px}.key span{margin-right:12px}
#detail{scroll-margin-top:10px}.fact{padding:11px 14px;border-radius:8px;background:#eaf5f2}.pill{font-size:14px;color:#14736a}
code{overflow-wrap:anywhere}.file{color:#14736a;font-size:14px}details{margin:10px 0}summary{cursor:pointer;font-weight:640}
@media(max-width:760px){main{padding:9px}section,header{padding:14px}.grid{grid-template-columns:1fr}.metrics{gap:12px}.metrics b{font-size:20px}select{max-width:100%}body{font-size:15px}}
</style><main>
<header><div class="label">V2 / 单前视真实位移　·　2026-12-09</div>
<h1>真实行程有位移，但没有匹配 60° 环绕的镜头</h1>
<p id="lead"></p><div class="metrics" id="metrics"></div></header>
<section id="detail"><div class="row"><div><div class="label">01　同一台相机，四个真实时刻</div><h2 id="title"></h2></div><select id="picker" aria-label="选择行程"></select></div>
<p id="detailtext"></p><div class="grid">
<figure><img id="photo" alt="实拍截止帧和 2、4、6 秒后的三张前视图"><figcaption id="photocap"></figcaption></figure>
<figure><div class="key"><span style="color:#00796b">● 实车位移</span><span style="color:#aa5b16">● 请求左环绕</span><span style="color:#6350a4">● 请求右环绕</span></div>
<div id="traj"></div><figcaption>图 2　轨迹按相同比例绘制。起点为截止相机中心。图顶为前方，图左为实车左侧。观察实车轨迹是否沿环绕曲线移动。两条请求曲线使用旧项目的暂定换算。</figcaption></figure>
</div>
<div class="grid"><figure><h3>镜头朝向随时间变化</h3><div id="yaw"></div><figcaption>图 3　纵轴是相对截止时刻的水平转角，向右为正。左环绕向左移动，镜头向右看。此图不依赖模型的距离单位。</figcaption></figure>
<figure><h3>实拍与请求的相机中心距离差</h3><div id="dist"></div><figcaption>图 4　橙色对应左环绕，紫色对应右环绕。误差要在整个 6 秒内保持在 1 米以内，才可能满足位置要求。</figcaption></figure></div>
<div class="row"><span id="end" class="fact"></span><a id="download">下载本窗的无损实拍和位姿标签</a></div>
</section>
<section><div class="label">02　按上轮日期和行程隔离</div><h2>可用的真实位移有多少</h2>
<div class="scroll"><table><thead><tr><th>划分</th><th>行程与窗口数</th><th>实拍目标帧</th><th>位移 ≥ 1 米</th><th>最大配对偏差 · 毫秒</th></tr></thead><tbody id="group"></tbody></table></div>
<p class="minor">表 1　每行程选一个片段、一个截止时刻。每窗共享 16 帧窄幅历史，后续 60 张为单路前视实拍。按三维距离逐对计数。小于 1 米的标签仍保留并单列标记。</p>
<div class="scroll"><table><thead><tr><th>样本</th><th>划分</th><th>日期</th><th>截止原帧</th><th>位移 ≥ 1 米</th><th>前方 · 米</th><th>左方 · 米</th><th>末帧朝向 · 度</th><th>标签</th></tr></thead><tbody id="routes"></tbody></table></div>
<p class="minor">表 2　单击样本名可回看照片。末帧为 +6 秒。位置来自融合定位估计，存在漂移。单个窗口内的 60 对共用同一输入，不能视为 60 次独立试验。</p>
</section>
<section><div class="label">03　放宽截止帧位置后再查一遍</div><h2>这 12 个源片里有没有更合适的实拍</h2>
<p id="search"></p>
<div class="scroll"><table><thead><tr><th>请求</th><th>最小末端姿态差</th><th>最小末端位置差</th><th>姿态合格</th><th>位置合格</th><th>全段合格</th></tr></thead><tbody id="orbits"></tbody></table></div>
<p class="minor">表 3　每个方向均筛查所有有效起点。两个最小值分别计算，可能来自不同起点。先对末端做必要条件检查，通过后才比较整条曲线。无平移的旋转投影不能替代这个检验。</p>
<p>相机中心全程相差须不超过 1 米，三维姿态相差须不超过 3°。三维姿态差同时包含上下、左右和滚转。旧版每米 0.01 模型单位未经独立标定。由此推得的环绕半径 100 米只用于本轮筛查。角度筛查单独成立。</p>
<p>以上记录能用于真实路径下的相机运动监督。真实道路同时存在物体运动和时间变化。该数据不能单独证明虚拟环绕的内容正确，也未验证深度精度。</p>
</section>
<section><div class="label">04　复核和数据边界</div><h2>输入与标签分开保存</h2>
<p>历史输入沿用上一轮封存的 16 帧。只使用截止时刻之前及当时的图像和车速。目标图像、目标位姿和实际时间戳只放在监督目录。实际未来位姿不能作为在线预测的已知条件。</p>
<p>来源为本地 comma2k19。每个样本按原视频帧号 a + 2j 配对，j 从 1 到 60。使用记录的帧时刻核对 0.1 秒间隔。单对偏差上限 25 毫秒。原始相邻间隔须在 25 到 75 毫秒内。原图按名义内参映射到 448 × 256 像素，焦距约 650.54 像素。没有使用未来姿态修正图像。</p>
<p id="audit"></p>
<details><summary>读取标签和坐标</summary><p>每个 NPZ 文件只含该窗的未来标签和配对元数据。<code>target_rgb</code> 的形状为 60 × 256 × 448 × 3，颜色范围为 0 到 255。<code>target_ids</code> 是原始帧号。<code>time_s</code>、<code>delta_s</code> 是曝光记录时刻和相对秒数。<code>timing_error_ms</code> 记录偏差。<code>translated</code> 表示位移至少 1 米。<code>K</code> 是图像内参。</p>
<p>融合定位的四元数按 w、x、y、z 排列。<code>c2w_m</code> 将目标相机的右、下、前坐标变换到截止时刻的相机坐标，平移以米计。<code>center_flu_m</code> 按前、左、上给出同一中心。<code>yaw_right_deg</code> 向右为正。换算以实际相机中心为原点。</p></details>
<p class="file"><a href="PLAN.md">预先约定</a>　<a href="manifest.json">原始文件、哈希和每帧误差</a>　<a href="audit.json">独立复核</a>　<a href="commands.txt">执行命令</a></p><p class="minor" id="version"></p>
</section></main><script>
const m=__DATA__,s=m.summary,all=s.all,$=x=>document.getElementById(x),fmt=(x,n=2)=>x.toFixed(n),color=['#00796b','#aa5b16','#6350a4'];
const row=a=>'<tr>'+a.map(x=>'<td>'+x+'</td>').join('')+'</tr>';
$('lead').textContent='这 '+all.windows+' 条行程都能提供有位移的前视实拍。对每个指定源片再搜索全部 6 秒起点，左右环绕各有 '+all.left.matches+' 条匹配。仅凭镜头朝向就能排除这些窗口。';
$('metrics').innerHTML=[['前视目标帧',all.pairs+' 张'],['位移至少 1 米',all.translated_pairs+' 对'],['筛查滑窗',all.valid_starts.toLocaleString('en-US')+' 个'],['最大配对偏差',fmt(all.max_time_error_ms,3)+' 毫秒']].map(([k,v])=>'<div>'+k+'<b>'+v+'</b></div>').join('');
$('group').innerHTML=['train','validation','dev','all'].map((k,i)=>row([['训练','验证','开发','合计'][i],s[k].windows,s[k].pairs,s[k].translated_pairs,fmt(s[k].max_time_error_ms,3)])).join('');
$('routes').innerHTML=m.rows.map(r=>row(['<button data-key="'+r.key+'">'+r.key+'</button>',r.split,r.day,r.a,r.n,fmt(r.xy[60][0]),fmt(r.xy[60][1]),fmt(r.yaw[60]),'<a href="'+r.file+'">NPZ</a>'])).join('');
$('picker').innerHTML=m.rows.map(r=>'<option value="'+r.key+'">'+r.key+' · '+r.day+' · '+r.split+'</option>').join('');
$('search').textContent='搜索了 '+all.valid_starts.toLocaleString('en-US')+' 个有效起点。因时刻问题排除 '+all.excluded_starts+' 个。相邻窗口重叠。这项检查没有新增训练窗口，也没有遍历整套数据。';
$('orbits').innerHTML=['left','right'].map((k,i)=>row([i?'右环绕':'左环绕',fmt(all[k].best_end_angle_deg)+'°',fmt(all[k].best_end_distance_m)+' 米',all[k].angle_candidates,all[k].centre_candidates,all[k].matches])).join('');
$('audit').textContent='用另一种旋转公式复算了 '+m.audit.checked_poses+' 个相机位姿。用 FFmpeg 命令行及逐像素逆映射抽查 '+m.audit.checked_images+' 张原片，像素最大差为 '+Math.max(...m.audit.rows.map(r=>r.rgb_max))+' 色阶。两种方法仍共享传感器、标定和同源编解码库，不能证明绝对定位精度。旧模型可能接触过部分行程。';
$('version').textContent=m.version+' · 仅 CPU 处理';
function draw(id,lines,range,xt,yt,cx,cy){
 const [x0,x1,y0,y1]=range,X=x=>52+414*(x-x0)/(x1-x0),Y=y=>16+(id==='traj'?414:185)*(1-(y-y0)/(y1-y0)),h=Y(y0);
 let txt='<svg viewBox="0 0 490 '+(h+43)+'" role="img" aria-label="'+cx+'与'+cy+'"><g fill="#425d68">';
 for(const x of xt)txt+='<path d="M'+X(x)+' 16V'+h+'" stroke="#dae6e6"/><text x="'+X(x)+'" y="'+(h+17)+'" text-anchor="middle">'+x+'</text>';
 for(const y of yt)txt+='<path d="M52 '+Y(y)+'H466" stroke="#dae6e6"/><text x="45" y="'+(Y(y)+4)+'" text-anchor="end">'+y+'</text>';
 txt+='<text x="260" y="'+(h+36)+'" text-anchor="middle">'+cx+'</text><text x="53" y="11">'+cy+'</text></g>';
 for(const [i,points] of lines){const p=points.at(-1);txt+='<polyline fill="none" stroke="'+color[i]+'" stroke-width="2.7" points="'+points.map(v=>X(v[0])+','+Y(v[1])).join(' ')+'"/><circle r="4" cx="'+X(p[0])+'" cy="'+Y(p[1])+'" fill="'+color[i]+'"/>'}
 $(id).innerHTML=txt+'</svg>'
}
function select(k){
 const r=m.rows.find(x=>x.key===k);$('picker').value=k;$('title').textContent=k+' · '+r.day+' · '+r.split;
 $('photo').src=k+'.png';$('download').href=r.file;
 $('detailtext').textContent='截止原帧 '+r.a+'。6 秒后，实拍中心距起点 '+fmt(r.d)+' 米。相机朝向变化为 '+fmt(r.yaw[60])+'°。';
 $('photocap').textContent='图 1　从左上到右下依次为截止帧、+2、+4 和 +6 秒。原帧号为 '+[0,40,80,120].map(v=>r.a+v).join('、')+'。看路旁景物的变化。';
 const t=Array.from({length:61},(_,i)=>i),ticks=[0,1,2,3,4,5,6];
 const orbit=sign=>t.map(i=>[sign*100*Math.sin(i*Math.PI/180),100*(1-Math.cos(i*Math.PI/180))]);
 draw('traj',[[1,orbit(1)],[2,orbit(-1)],[0,r.xy.map(([x,y])=>[y,x])]], [105,-105,-8,202],[100,50,0,-50,-100],[0,50,100,150,200],'左向（米）','前向（米）');
 draw('yaw',[[1,t.map(i=>[i/10,i])],[2,t.map(i=>[i/10,-i])],[0,t.map(i=>[r.dt[i],r.yaw[i]])]], [0,6.01,-65,65],ticks,[-60,-30,0,30,60],'时间（秒）','朝向（度）');
 draw('dist',[[1,t.map(i=>[r.dt[i],r.dist.left[i]])],[2,t.map(i=>[r.dt[i],r.dist.right[i]])]],[0,6.01,0,200],ticks,[0,50,100,150,200],'时间（秒）','距离（米）');
 $('end').textContent='末帧姿态差　左环绕 '+fmt(r.err.left[60])+'°　右环绕 '+fmt(r.err.right[60])+'°';
 document.querySelectorAll('#routes button').forEach(b=>b.closest('tr').classList.toggle('selected',b.dataset.key===k));
}
$('picker').onchange=e=>select(e.target.value);
document.querySelectorAll('#routes button').forEach(b=>b.onclick=()=>{select(b.dataset.key);$('detail').scrollIntoView()});select('night');
</script></html>"""

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--browser',action='store_true')
    args=p.parse_args()
    make(args.check)
    if args.browser:browser()
