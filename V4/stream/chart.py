"""Draw the paired replay timing chart from the sealed 47-window results.

python3 -B -m V4.stream.chart [--check]
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from xml.etree import ElementTree as ET

RUN = Path(__file__).resolve().parents[2]/'runs/v4-stream-20261221'
ARMS = ('base','fast')
COLORS = ('#506988','#007865')
INK, DIM, GRID, TARGET = '#132E40','#495F6F','#DBE5EB','#BA4B15'
STAGES = (
    ('observation_uve_drive','观测、视觉与驾驶'),
    ('source','草稿、检索与编码'),
    ('camera_clip_noise','相机、图像与噪声'),
    ('flashrender','FlashRender'),
    ('wan_decode','Wan 解码'),
    ('detector_cpu','检测与关联'),
)
OUTPUT = (('first1','首帧',.1), ('first4','前四帧',.4), ('total','完整八帧',.8))


def records(folder, arm):
    """Reject incomplete, altered, or incorrectly attributed result records."""
    manifest = json.loads((folder/f'{arm}-47.json').read_text())
    keys = manifest['keys']
    if (manifest['arm']!=arm or len(keys)!=47 or len(set(keys))!=47 or
            set(keys)!=set(manifest['records'])):
        raise ValueError('expected 47 distinct records for '+arm)
    result = {}
    for key in keys:
        if Path(key).name!=key or key in ('.','..'):
            raise ValueError('invalid window')
        raw = (folder/arm/key/'result.json').read_bytes()
        m = json.loads(raw)
        if (hashlib.sha256(raw).hexdigest()!=manifest['records'][key] or
                m['arm']!=arm or m['key']!=key or m['noncausal'] is not False or m['seed']!=17):
            raise ValueError('inconsistent result '+key)
        s = m['seconds'].copy()
        if (not all(math.isfinite(s[k]) and s[k]>=0 for k,_ in STAGES) or
                not 0<s['total']-s['wan_decode']-1e-6<=s['first1']<=s['first4']<=s['total']+1e-6 or
                abs(sum(s[k] for k,_ in STAGES)-s['total'])>1e-6):
            raise ValueError('timing fields disagree for '+key)
        result[key] = (tuple(m[k] for k in ('route','cutoff','steps','input_sha256')),s)
    return result


def aggregate(rows):
    seconds = [s for _,s in rows.values()]
    med = {k:median(s[k] for s in seconds) for k,*_ in (*STAGES,*OUTPUT)}
    elapsed = sorted(s['total'] for s in seconds)
    q = .95*(len(elapsed)-1)
    p95 = elapsed[int(q)]+(q-int(q))*(elapsed[math.ceil(q)]-elapsed[int(q)])
    early = [sum(s[k]<t for s in seconds) for k,_,t in OUTPUT]
    delays = []
    for i in range(1,9):
        k = 'first1' if i==1 else 'first4' if i<=4 else 'total'
        delays.append(median(max(0.,s[k]-i/10) for s in seconds))
    return med,p95,early,delays


def render(base, fast):
    if (set(base)!=set(fast) or len(base)!=47 or any(base[k][0]!=fast[k][0] for k in base) or
            sum(v[0][2]==2 for v in base.values())!=40 or sum(v[0][2]==4 for v in base.values())!=7):
        raise ValueError('unpaired timing samples')
    routes = len({v[0][0] for v in base.values()})
    packs = (aggregate(base),aggregate(fast))
    med = [p[0] for p in packs]
    p95 = [p[1] for p in packs]
    pct = 100*(med[1]['total']/med[0]['total']-1)
    doc = ET.Element('svg',xmlns='http://www.w3.org/2000/svg',width='1240',height='920',
                     viewBox='0 0 1240 920',role='img')
    ET.SubElement(doc,'title').text = 'V4 Cruise 同窗推理时间对比'
    ET.SubElement(doc,'desc').text = '比较各阶段耗时、三组可用时间和逐帧迟到量。数值均为秒。'
    ET.SubElement(doc,'style').text = ('text{font-family:"Noto Sans CJK SC","Microsoft YaHei",sans-serif;'
                                      'font-variant-numeric:tabular-nums}')
    def node(tag,**kw):
        return ET.SubElement(doc,tag,{k.replace('_','-'):str(v) for k,v in kw.items()})
    def label(x,y,value,size=16,color=INK,weight=400,align='start'):
        node('text',x=x,y=y,font_size=size,fill=color,font_weight=weight,text_anchor=align).text=str(value)
    def rect(x,y,w,h,color,r=0):
        node('rect',x=x,y=y,width=f'{w:.3f}',height=h,fill=color,rx=r)
    def line(x,y,x2,y2,color=GRID,width=1):
        node('line',x1=x,y1=y,x2=x2,y2=y2,stroke=color,stroke_width=width)
    def bar(x,y,w,values,scale):
        for j,val in enumerate(values):
            py = y-12+14*j
            rect(x,py,w,9,'#EDF2F6',4)
            rect(x,py,w*val/scale,9,COLORS[j],4)
    rect(0,0,1240,920,'#F2F6F8')
    label(35,47,'V4 Cruise  ·  画面何时可用？',29,INK,700)
    for j,arm in enumerate(('本轮原版','优化版')):
        rect(902+j*145,31,29,10,COLORS[j],5)
        label(940+j*145,44,arm,17,COLORS[j],600)
    label(35,85,f"完整八帧的中位耗时从 {med[0]['total']:.3f} 秒变为 {med[1]['total']:.3f} 秒（{pct:+.1f}%）。"
                f"第 95 百分位耗时从 {p95[0]:.3f} 秒变为 {p95[1]:.3f} 秒。",19,INK,500)
    rect(28,110,598,397,'white',12)
    rect(640,110,572,397,'white',12)
    label(50,149,'各阶段耗时中位数',21,INK,700)
    label(50,177,'单位为秒。各阶段的中位数不能直接相加。',15,DIM)
    for j,h in enumerate(('原版','优化')):
        label(511+86*j,208,h,15,COLORS[j],600,'end')
    peak = max(m[k] for m in med for k,_ in STAGES)
    for i,(k,n) in enumerate(STAGES):
        y = 235+i*46
        label(50,y+6,n,16)
        bar(208,y,223,[m[k] for m in med],peak)
        for j,m in enumerate(med):
            label(511+j*86,y+6,f'{m[k]:.3f}',17,COLORS[j],600,'end')
    label(662,149,'从截止时刻到画面可用',21,INK,700)
    label(662,177,'竖线标出时限。看每组前后两条是否越过竖线。',15,DIM)
    for j,h in enumerate(('原版','优化')):
        label(1105+85*j,208,h,15,COLORS[j],600,'end')
    scale=max(1.,*(m['total'] for m in med))
    for i,(k,n,budget) in enumerate(OUTPUT):
        y=237+88*i
        label(662,y+6,n,16,INK,600)
        bar(757,y,266,[m[k] for m in med],scale)
        x=757+266*budget/scale
        line(x,y-18,x,y+18,TARGET,3)
        label(662,y+39,f'时限 {budget:.1f} 秒',15,TARGET,600)
        label(815,y+39,'提前完成的窗口数',15,DIM)
        for j,m in enumerate(med):
            label(1105+j*85,y+6,f'{m[k]:.3f}',17,COLORS[j],600,'end')
            label(1105+j*85,y+39,f'{packs[j][2][i]}/47',15,COLORS[j],500,'end')
    label(662,486,'上方数字为中位数，单位为秒。提前完成要求严格早于时限。',15,DIM)
    rect(28,521,1184,296,'white',12)
    label(50,558,'各目标帧的迟到量中位数',21,INK,700)
    label(360,558,'单位为秒。迟到量等于可用时间减去目标时间。提前完成时记为零。',15,DIM)
    peak=max(max(p[3]) for p in packs)
    span=max(1.,math.ceil(peak*2)/2)
    px=[203+135*i for i in range(8)]
    for frac in (0,.5,1):
        y=698-105*frac
        line(166,y,1180,y)
        label(137,y+5,f'{frac*span:g}',15,DIM,400,'end')
    label(50,728,'目标时间',15,DIM)
    for i,x in enumerate(px):
        label(x,728,f'+{(i+1)/10:.1f}',16,INK,500,'middle')
    for j,p in enumerate(packs):
        ys=[698-105*val/span for val in p[3]]
        line(50,754+j*28,73,754+j*28,COLORS[j],3)
        label(80,760+j*28,('原版','优化')[j],16,COLORS[j],600)
        node('polyline',points=' '.join(f'{x},{y:.2f}' for x,y in zip(px,ys)),
             fill='none',stroke=COLORS[j],stroke_width=3)
        for x,y,val in zip(px,ys,p[3]):
            node('circle',cx=x,cy=f'{y:.2f}',r=5,fill=COLORS[j],stroke='white',stroke_width=1)
            label(x,760+j*28,f'{val:.3f}',16,COLORS[j],500,'middle')
    label(35,852,f'数据来自 comma2k19 单前视回放，47 个窗口，{routes} 趟行程。按窗口等权，包含检测和关联时间。'
                 '画面可用指无损像素已回到 CPU。',16,DIM)
    label(35,884,'来源为本轮 base 和 fast 的逐窗 result.json。第 2～4 帧按前四帧计，第 5～8 帧按整段计。未计首次加载、评分、网络和浏览器。',15,DIM)
    return ET.tostring(doc,encoding='utf-8',xml_declaration=True)+b'\n'


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check',action='store_true')
    args=cli.parse_args()
    body=render(*(records(RUN,arm) for arm in ARMS))
    path=RUN/'timing.svg'
    if args.check or path.exists():
        if path.read_bytes()!=body:
            raise ValueError('timing.svg differs from measured durations')
    else:
        with path.open('xb') as f:
            f.write(body)
    print(path,hashlib.sha256(body).hexdigest())


if __name__=='__main__':
    main()
