"""Standalone viewer for the diagnostic branch. Do not present a reshoot as a forecast."""
from .paths import RUN,KEYS
from V3.common import read
from html import escape

CSS="""
:root{color-scheme:dark;--a:#64e3c8;--c:#a9bfcd}
*{box-sizing:border-box}body{background:#0c131b;color:#edf3f7;margin:0;font:16px/1.7 system-ui,sans-serif}
main{max-width:1360px;margin:auto;padding:2.4vw}a,h4{color:var(--a)}h1{font-size:clamp(24px,3vw,38px);margin:14px 0 4px}
h2{font-size:21px}h4{margin:0 0 8px}h4,p,figcaption,small{font-weight:400}small,p,figcaption{color:var(--c)}
small{display:block}p{margin:7px 0 16px}.warn{color:#f8c56e}section{border:1px solid #293e4d;border-radius:12px;padding:18px;margin:18px 0;background:#14202b}
.cards{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}
.cards div{border-top:1px solid #344b5c;padding-top:9px}strong{display:block;font-size:30px;color:#eaf4ff}
.shots{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
figure{margin:0}img{display:block;width:100%;aspect-ratio:7 / 4;border-radius:6px}
button,select{background:#203441;color:#e5f3fa;padding:7px 12px;border:1px solid #426072;border-radius:6px;font:inherit}
button:hover{border-color:var(--a);cursor:pointer}.row{display:flex;flex-wrap:wrap;gap:10px;align-items:center}
.row h2{margin:0 auto 0 0}.scroll{overflow:auto}table{width:100%;font-size:14px;white-space:nowrap;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:8px 13px;border-bottom:1px solid #293e4d}th{color:var(--c)}td:first-child,th:first-child{text-align:left}
tr.active{background:#233841}td button{font-size:14px;background:transparent;padding:1px 8px;color:var(--a)}
@media(max-width:760px){.cards{grid-template-columns:repeat(2,1fr)}.shots{grid-template-columns:1fr}section{padding:11px}}
"""

def display(a):
    return '未测' if a is None else f'{a:+.2f}°'


def build():
    data=read(RUN/'diagnostic.json')
    sift=read(RUN/'landmarks.json')
    observations={(r['key'],r['delta']):r for r in data['rows']}
    diffs=[abs(r['ref']['deg']-r['delta']) for r in sift if r['ref']['deg'] is not None]
    available=sum(r['out']['deg'] is not None for r in sift)
    cards=[('共同可测',f"{data['valid']} / {data['expected']}"),('原片投影的转角幅度',f"{data['truth_delta']['abs_angle_deg']:.2f}°"),
           ('生成画面的转角幅度',f"{data['output_delta']['abs_angle_deg']:.2f}°"),
           ('生成转角绝对误差',f"{data['output_delta']['final_error_deg']:.2f}°")]
    table=[]
    for r in sift:
        row=observations[r['key'],r['delta']]
        def endpoint(k):
            a=row[k+'_delta']
            return display(a[-1] if a else None)
        values=[display(r['delta']),endpoint('truth'),endpoint('output'),display(r['ref']['deg']),
                display(r['out']['deg']),str(r['out']['inliers']),f"{row['quality']['lpips']:.4f}"]
        key=escape(row['key'])
        table.append(f'<tr data-key="{key}"><td><button>{key}</button></td>'+''.join(f'<td>{v}</td>' for v in values)+'</tr>')
    html=f"""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>相机控制诊断 · 已知源视频</title><style>{CSS}</style><main>
<a href="report.html">← 返回未来预测对比</a>
<h1>给定真实源视频，画面能转足 10° 吗？</h1>
<div class="warn">仅用于重拍诊断。本页使用了截止后的实拍，全部排除在预测评分之外。</div>
<p>FlashRender 第三阶段 · 4 步 · 种子 17 · 448 × 256 · comma2k19 单前视 · 8 个片段 · 24 次重拍</p>
<section><div class="cards">{''.join(f'<div><small>{name}</small><strong>{value}</strong></div>' for name,value in cards)}</div>
<p>取末帧相对同一片段零附加转角的变化量。以每次附加转头为单位，按共同有效的 {data['valid']} 次等权，涉及 {data['n_clips']} 个片段。其余跟踪中断，无法判断角度。可测样本中有些画面几乎没转。不能将可测均值推广到全部请求。</p></section>
<section>
<div class="row"><h2>同一时刻，三种朝向</h2><button id="prev">上一段</button><select id="sel" aria-label="片段">{''.join(f'<option>{k}</option>' for k in KEYS)}</select><button id="next">下一段</button></div>
<p>三列均为末帧。看相同房屋、灯杆、标线在左右两列移动了多远。中间列保持实车的记录朝向。</p>
<div class="shots">{''.join(f'<figure><h4>{name}</h4><img alt="原片投影 · {name}" id="ref{i}"><figcaption>原片投影</figcaption><img alt="生成重拍 · {name}" id="out{i}"><figcaption>FlashRender 重拍</figcaption></figure>' for i,name in enumerate(('额外左转 10°','不加转角','额外右转 10°')))}</div></section>
<section><h2>逐段测量</h2><p>负号向左，正号向右。光流跟踪画面中的角点，累计 8 次变化再减去零附加转角组。地标匹配只用末帧，直接找两幅画面共有的纹理。选择片段名可切换上图。</p>
<div class="scroll"><table><thead><tr>{''.join(f'<th>{v}</th>' for v in ('片段','请求','原片光流','重拍光流','原片地标','重拍地标','重拍有效点','重拍 LPIPS ↓'))}</tr></thead>
<tbody>{''.join(table)}</tbody></table></div>
<p>地标匹配使用 SIFT。它用稳定的局部纹理找同一物体。有效点至少 8 个，水平跨度至少 90 像素。原片投影有 {len(diffs)} 次可测，最大误差 {max(diffs):.4f}°。生成画面只有 {available} 次可测。跟踪中断也可能源于运动、遮挡、暗光和缺少纹理。未测值不填零。LPIPS 越低代表与投影参考越接近，按未来 8 帧平均，无单位。</p>
</section>
<h2>参考图怎么来</h2>
<p>使用实拍原片 1164 × 874 像素。按标定焦距 910 像素，在相同相机中心左右旋转视线。附加角度从 0° 线性增至 10°，所有目标像素都能在原片内采样。零附加转角逐像素匹配实拍中心裁剪。生成器接收真实源视频、记录平移和水平转角，忽略俯仰与侧倾。这里没有独立虚拟相机。实验无法单独区分时长、分辨率、提示词和模型训练的影响。</p>
<a href="diagnostic.json">光流与图像指标</a>　<a href="landmarks.json">地标复核</a></main>
<script>
const sel=document.querySelector('#sel');
function show(k){{ if(![...sel.options].some(o=>o.value===k))k='curve-04';sel.value=k;
  [-10,0,10].forEach((a,i)=>['ref','out'].forEach(kind=>document.getElementById(kind+i).src='reshoot/'+k+'/'+a+'/'+kind+'.png'));
  document.querySelectorAll('tbody tr').forEach(t=>t.classList.toggle('active',t.dataset.key===k));history.replaceState(null,'','#'+k);}}
function step(s){{sel.selectedIndex=(sel.selectedIndex+s+sel.length)%sel.length;show(sel.value)}}
sel.onchange=()=>show(sel.value);document.querySelector('#prev').onclick=()=>step(-1);document.querySelector('#next').onclick=()=>step(1);
document.querySelectorAll('td button').forEach(b=>b.onclick=()=>{{show(b.innerText);document.querySelector('.row').scrollIntoView()}});show(location.hash.slice(1));</script></html>"""
    return html

if __name__=='__main__':
    (RUN/'diagnostics.html').write_text(build(),encoding='utf-8')
