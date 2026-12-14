"""Plot the measured changes from ground-truth-paired results and the CPU training log."""
from pathlib import Path
from argparse import ArgumentParser
from xml.etree import ElementTree
import math
from V3.evaluate import ROOT,read

RUN=ROOT/'runs/v3-visibility-20261214'


def figure(data):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1390" height="870" viewBox="0 0 1390 870">',
         '<rect width="1390" height="870" rx="20" fill="#f6f8fb"/><g font-family="Noto Sans CJK SC,sans-serif">']
    def text(x,y,label,size=16,fill='#172d40',anchor='start',weight=450):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{label}</text>')
    def line(x,y,u,v,color='#d8e0e7',thick=1):
        svg.append(f'<path d="M{x} {y} L{u} {v}" stroke="{color}" stroke-width="{thick}"/>')
    def plot(x,y,title,series,ticks,legend,precision,threshold=None):
        text(x-24,y,title,21,weight=650)
        draw=[n for a in series for n in a if n is not None]
        scale=10**precision
        low=math.floor(min(draw)*scale)/scale
        high=math.ceil(max(draw)*scale)/scale
        if threshold:low,high=0,1
        def px(i):return x+28+550*i/(len(series[0])-1)
        def py(v):return y+254-(v-low)*192/(high-low)
        for j in range(5):
            val=low+(high-low)*j/4
            yy=py(val)
            line(px(0),yy,px(len(series[0])-1),yy)
            text(x+17,yy+5,f'{val:.{precision}f}',14,'#475e75','end')
        if threshold:
            line(px(0),py(threshold),px(len(series[0])-1),py(threshold),'#a98b1c',2)
            text(x+300,py(threshold)-6,'匹配门槛 0.50',13,'#98740e','middle')
        for i,label in ticks:text(px(i),y+278,label,15,'#475e75','middle')
        for results,c in zip(series,legend,strict=True):
            pts=[]
            for i,v in enumerate(results):
                if v is None:continue
                xx,yy=px(i),py(v)
                pts.append(f'{xx:.1f},{yy:.1f}')
                if len(results)<10:svg.append(f'<circle cx="{xx}" cy="{yy}" r="4" fill="{c}"/>')
            svg.append('<polyline points="'+' '.join(pts)+f'" fill="none" stroke="{c}" stroke-width="3" stroke-linejoin="round"/>')
    colors=['#9b5e30','#495eb0','#008375']
    text(37,49,'V3  /  大右转画质和车辆位置',30,weight=700)
    for i,title in enumerate(['扩幅基线','上一版','车辆记忆']):
        line(760+195*i,40,800+195*i,40,colors[i],4)
        text(810+195*i,46,title,18,colors[i])
    keys=['sensor','guard','object']
    right=data['groups']['large_right']['by_time']
    ticks=[(i,f'{(i+1)/10:.1f}') for i in range(8)]
    for n,(metric,name) in enumerate([('lpips','感知差异 ↓   ·   无单位'),('outside','越界色差 ↓   ·   RGB 色阶')]):
        plot(60+n*680,111,name,[[r['arms'][k][metric] for r in right] for k in keys],ticks,colors,3 if not n else 1)
    text(697,425,'预测时长（秒）   ·   5 窗、4 个行程等权。越界色差只计当时有越界像素的窗口。',16,anchor='middle')
    plot(60,485,'右侧银色车的车框重叠度 ↑   ·   无单位',
         [[data['hard'][k][str(i)]['generated_best_iou'] for i in range(5,9)] for k in keys],
         [(i,f'{(i+5)/10:.1f}') for i in range(4)],colors,2,.5)
    values=[r['objective'] for r in read(RUN/'trackfit/steps.json')]
    plot(740,485,'车辆保留模型的训练损失 ↓   ·   无单位',[values],
         [(i-1,str(i)) for i in [1,20,40,60,80,100]],['#008375'],2)
    text(355,797,'预测时长（秒）   ·   curve-01，未检出时记 0',16,anchor='middle')
    text(1045,797,'更新次数（步）   ·   58 条车辆轨迹，15 个训练行程',16,anchor='middle')
    text(697,844,'来源为 comma2k19 单前视回放、固定检测器、目视框和训练日志。损失下降不能证明新行程表现改善。',16,'#475e75','middle')
    svg.append('</g></svg>')
    result=''.join(svg)
    ElementTree.fromstring(result)
    return result


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    dest=RUN/'curves.svg'
    s=figure(read(RUN/'primary.json'))
    if args.check or dest.exists():assert s==dest.read_text()
    else:dest.write_text(s)
