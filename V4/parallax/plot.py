"""Render a small Git-readable comparison using only the checked aggregate record."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def svg(data):
    blue='#2265a5'
    green='#087760'
    ink='#132b40'
    muted='#50677c'
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1170" height="408" viewBox="0 0 1170 408">',
         '<rect width="1170" height="408" rx="18" fill="#f6f9fc"/>',
         '<g font-family="Noto Sans CJK SC,Microsoft YaHei,sans-serif">']
    def text(x,y,s,size=15,c=ink,a='start',weight=400):
        out.append(f'<text x="{x}" y="{y}" fill="{c}" font-weight="{weight}" font-size="{size}" text-anchor="{a}">{s}</text>')
    def line(x,y,u,v,c='#d8e1e8',w=1):
        out.append(f'<path d="M{x} {y} L{u} {v}" stroke="{c}" stroke-width="{w}"/>')
    text(32,42,'车辆召回率随预测时间变化',20,weight=700)
    text(616,42,'同机交替推理耗时中位数',20,weight=700)
    for x,n,c in [(944,'V4.1-B',blue),(1044,'V4.1-C',green)]:
        line(x,36,x+21,36,c,5)
        text(x+27,42,n,15,c)
    line(589,25,589,360)
    tx=lambda i:85+i*64
    ty=lambda n:298-(n-50)*5.7
    for p in [50,60,70,80,90]:
        y=ty(p)
        text(65,y+5,str(p)+'%',14,muted,'end')
        line(76,y,550,y)
    clips=data['windows']
    for i in range(8):
        text(tx(i),327,f'+0.{i+1}',14,muted,'middle')
    text(305,354,'预测时长（秒）',15,muted,'middle')
    for name,c in [('B',blue),('C',green)]:
        prev=None
        for i in range(8):
            count=sum(w[name]['matched'][i] for w in clips)
            r=100*count/sum(w['real'][i] for w in clips)
            x,y=tx(i),ty(r)
            if prev: line(*prev,x,y,c,3)
            out.append(f'<circle cx="{x}" cy="{y}" r="{5 if name=="B" else 3.5}" fill="{c}"/>')
            text(x,y+(23 if name=='B' else -12),str(count),14,c,'middle',600)
            prev=(x,y)
    for j,(k,label) in enumerate([('flashrender','FlashRender'),('wan_decode','Wan 解码'),('first4','前四帧'),('total','完整八帧')]):
        y=93+67*j
        text(618,y+12,label,15)
        for i,(n,c) in enumerate([('base',blue),(data['candidate'],green)]):
            key='module_median_p95_s' if j<2 else 'median_p95_s'
            m=data['timing'][key][n][k][0]
            a=736+204*m
            line(736,y+19*i,a,y+19*i,c,12)
            text(a+7,y+19*i+5,f'{m:.3f}',14,c)
    text(885,354,'推理时间（秒）',15,muted,'middle')
    text(32,389,'来源  comma2k19 · 47 个开发窗口 · 左图数字是各帧匹配框数 · 右图计入观测辅助耗时，终点为 CPU 收到图像',14,muted)
    return '\n'.join([*out,'</g></svg>',''])


if __name__=='__main__':
    dest=HERE/'figures/summary.svg'
    body=svg(json.loads((HERE/'results.json').read_bytes()))
    if dest.exists():
        assert body==dest.read_text()
    else:
        dest.write_text(body)
