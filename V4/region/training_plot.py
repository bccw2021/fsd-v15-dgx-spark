"""Plot only the log of the trained two-stage model and its six-window ablation."""
from __future__ import annotations

import argparse
from math import ceil
from statistics import mean

import numpy as np
from PIL import Image, ImageDraw

from V4.viewer import ROOT, read, require, sha, png, write, WHITE, BLUE, BASE, MINT, AMBER, DIM

RUN=ROOT/'runs/v4-region-20261214'


def diagram(check=False):
    fit=RUN/'fit'
    rows=read(fit/'steps.json')
    cfg=read(fit/'config.json')
    fixed=read(fit/'summary.json')
    dev=read(RUN/'dev.json')
    require(sha(fit/'control.pt')==fixed['sha256']==dev['fit'] and
            len(rows)==fixed['steps']==cfg['steps']==26 and
            [r['key'] for r in rows]==cfg['order'] and dev['validation']==cfg['dev']
            and len(set(cfg['dev']))==6,'unexpected training selection')
    for field in ('identity_pairs','landmark_pairs'):
        require(sum(r[field] for r in rows)==fixed[field],'changed label counts')
    modes={'zero':'关闭速度修正','last':'仅末步修正速度','dual':'最后两步修正速度'}
    metrics=['loss','mae','identity','landmark']
    trips=set()
    for a in modes:
        v=dev['arms'][a]
        batch=v['windows']
        routes={r['route'] for r in batch}
        require([r['key'] for r in batch]==cfg['dev'] and (not trips or trips==routes)
                and not routes.intersection(r['route'] for r in rows),'validation trip mismatch')
        trips=routes
        for m in metrics:
            avg=mean(mean(r[m] for r in batch if r['route']==t) for t in sorted(trips))
            require(abs(avg-v['means'][m])<1e-8,'changed summary')
    c=Image.new('RGB',(1580,826),BASE)
    pen=ImageDraw.Draw(c)
    write(c,34,42,'V4 分区域版    /    训练与内部验证',31,WHITE,bold=True)
    write(c,1546,42,f"训练 {len(rows)} 窗    ·    {fixed['routes']} 趟    ·    新增 {fixed['parameters']:,} 个参数",21,MINT,right=True)
    write(c,34,101,'总损失　·　无单位',22,WHITE,bold=True)
    write(c,819,101,'每步的修正系数均值　·　无单位',22,WHITE,bold=True)
    write(c,1395,101,'倒数第二步',19,BLUE,right=True)
    write(c,1534,101,'最后一步',19,AMBER,right=True)

    def series(offset,lines):
        high=ceil(max(max(seq) for seq,_ in lines)*10)/10
        def x(i):return offset+60+636*i/(len(rows)-1)
        def y(v):return 336-194*v/high
        for i in range(5):
            v=i*high/4
            pen.line((x(0),y(v),x(len(rows)-1),y(v)),fill='#364955')
            write(c,x(0)-9,y(v),f'{v:.3f}',16,DIM,right=True)
        for n in range(1,27,5):
            write(c,x(n-1)-5,360,str(n),16,DIM)
        write(c,x(25)+21,360,'步',16,DIM)
        for seq,color in lines:
            points=[(x(i),y(v)) for i,v in enumerate(seq)]
            pen.line(points,fill=color,width=3)
            for cx,cy in points:pen.ellipse((cx-4,cy-4,cx+4,cy+4),fill=color)
    series(34,[([r['loss'] for r in rows],MINT)])
    series(819,[([r['stages'][i]['gate_mean'] for r in rows],col) for i,col in enumerate((BLUE,AMBER))])
    write(c,34,406,f"每步只看一个新窗口。场景不同，曲线不能证明收敛。训练用到 {fixed['identity_pairs']:,} 对车辆和 {fixed['landmark_pairs']:,} 对地标。配对可能重复观察同一目标。",20,DIM)
    pen.line((34,441,1546,441),fill='#364955',width=2)
    write(c,34,480,f"同一分区域控制器的三个设置    ·    内部验证 6 窗，{len(trips)} 趟",24,WHITE,bold=True)
    write(c,1546,480,'冻结驾驶分支    ·    按行程等权    ·    各项越低越好',18,DIM,right=True)
    xs=[552,895,1215,1510]
    for x,label in zip(xs,['总损失','RGB 平均差（0～255）','车辆对应损失','地标对应损失'],strict=True):
        write(c,x,532,label,20,DIM,right=True)
    for i,(a,label) in enumerate(modes.items()):
        y=580+i*48
        color=MINT if a=='dual' else WHITE
        if a=='dual':pen.rectangle((32,y-22,1546,y+22),fill='#132d28')
        write(c,48,y,label,20,color)
        for x,m in zip(xs,metrics,strict=True):
            val=dev['arms'][a]['means'][m]
            write(c,x,y,f'{val:.5f}',21,color,right=True)
    write(c,34,740,'表中仅末步修正的是去噪速度。上轮末步版调整的是相机条件。内部验证窗口未用于本轮参数更新，上游权重曾用过这些行程。',20,WHITE)
    write(c,34,789,'来源　comma2k19　·　fit/steps.json、fit/summary.json、dev.json　·　损失无单位。对应损失衡量相邻帧中同一对象的局部差异。',18,DIM)
    folder=RUN/'viewer'
    require(not folder.is_symlink(),'linked viewer')
    if not check:folder.mkdir(exist_ok=True)
    png(folder/'training.png',np.asarray(c),check)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    diagram(p.parse_args().check)
