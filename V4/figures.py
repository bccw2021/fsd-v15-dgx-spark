"""Offline diagrams. No weights, model launch or network access are needed."""
from __future__ import annotations

from math import ceil, log10, isfinite
from statistics import mean

import numpy as np
from PIL import Image, ImageDraw

from V3.evaluate import ROOT, read, require, sha
from V3.occlusion.media import write
from V3.viewer import png

BASE, BOX, LINE = '#0c151c','#14242e','#30414d'
WHITE, DIM, MUTED = '#eef6fa','#afc4d1','#86a4b5'
MINT, AMBER, BLUE = '#a8e6cf','#ffca92','#a2cafa'
INK='#102630'
RUN = ROOT/'runs/v4-control-20261214'
DEST = RUN/'viewer'
INDEX = ROOT/'runs/v3-memory-20261213/data/index.json'
LABELS = dict(loss='总损失',color='颜色',spatial='相邻像素差',latent='压缩特征',geometry='几何一致性',
              vehicle='车身颜色',vehicle_edge='车辆边缘',grad_norm='梯度范数')


def architecture():
    """Native control and image paths, before any experimental results are known."""
    c=Image.new('RGB',(1600,1270),BASE)
    pen=ImageDraw.Draw(c)
    def center(x,y,s,n=24,col=WHITE,bold=False):
        from V3.visibility.visual import font
        pen.text((x,y),s,anchor='mm',font=font(n,bold),fill=col)
    def box(x,y,w,title,sub='',fill=BOX):
        h=92 if sub else 66
        pen.rounded_rectangle((x-w//2,y-h//2,x+w//2,y+h//2),radius=13,fill=fill,
                              outline=LINE if fill==BOX else fill,width=2)
        center(x,y-(17 if sub else 0),title,27,WHITE if fill==BOX else INK,True)
        if sub:center(x,y+18,sub,20,DIM if fill==BOX else INK)
    def arrow(points,color=MUTED):
        pen.line(points,fill=color,width=4,joint='curve')
        (x,y)=points[-1]
        assert points[-2][0]==x and points[-2][1]<y
        pen.polygon([(x-9,y-14),(x+9,y-14),(x,y+1)],fill=color)
    write(c,50,50,'V4   /   外观与相机控制分开输入',36,WHITE,bold=True)
    write(c,1548,50,'单前视相机     ·     FlashRender     ·     离线研究',23,DIM,right=True)
    pen.line((50,92,1550,92),fill=LINE,width=2)
    box(800,160,470,'前视历史画面')
    left,right=430,1170
    for x,accent in ((left,AMBER),(right,MINT)):
        arrow([(800,194),(800,220),(x,220),(x,258)],accent)
    box(left,294,460,'Depth Pro 2')
    box(right,294,460,'历史视频草稿')
    arrow([(left,327),(left,369)],AMBER)
    box(left,405,460,'深度与视觉特征')
    arrow([(right,327),(right,460)],MINT)
    box(right,508,460,'Wan 原始视频编码','把预测草稿压缩成视频特征')
    # Both the driver and geometry module consume the shared visual encoding.
    arrow([(left,439),(left,464),(250,464),(250,499)],AMBER)
    arrow([(left,439),(left,464),(610,464),(610,614)],AMBER)
    box(250,536,345,'驾驶分支  ·  冻结')
    arrow([(250,569),(250,614)],AMBER)
    center(315,589,'相机请求',19,DIM)
    box(left,662,670,'几何与遮挡条件','特征对齐、深度、驾驶请求、可见性与遮挡')
    arrow([(left,708),(left,753)],AMBER)
    arrow([(right,555),(right,753)],MINT)
    box(left,801,670,'可学习的条件控制模块','按位置修正相机条件，原相机适配器冻结',AMBER)
    box(right,801,640,'保留原始外观特征','直接输入去噪器，保留草稿原始编码',MINT)
    for x,dx,accent in ((left,655,AMBER),(right,945,MINT)):
        arrow([(x,848),(x,893),(dx,893),(dx,938)],accent)
    box(800,974,600,'FlashRender  ·  生成未来视频特征')
    arrow([(800,1007),(800,1040)])
    box(800,1076,470,'Wan 解码器')
    arrow([(800,1109),(800,1140)])
    box(800,1176,470,'未来 8 帧')
    center(800,1241,'橙色是几何控制，绿色是原始外观。草稿由历史画面按深度与预测轨迹投影。未来实拍只用于监督与评估。',21,DIM)
    return c


def training(root=RUN):
    rows=read(root/'fit/steps.json')
    cohort=read(INDEX)
    index={w['key']:w for w in cohort if w['split']=='train'}
    require(len(rows)==len(index)==32 and [r['step'] for r in rows]==list(range(1,33))
            and {r['key'] for r in rows}==index.keys(),'training cohort changed')
    for row in rows:
        require(all(isfinite(row[k]) and row[k]>=0 for k in LABELS),'invalid measured step')
    return dict(steps=[{k:r[k] for k in ('step','key',*LABELS)} for r in rows],
                labels=LABELS,routes=len({r['route'] for r in index.values()}),
                days=len({r['day'] for r in index.values()}),sha=sha(root/'fit/steps.json'),index=sha(INDEX))


def chart(t):
    c=Image.new('RGB',(1600,830),BASE)
    pen=ImageDraw.Draw(c)
    series=t['steps']
    count=len(series)
    write(c,48,50,'V4   /   条件控制模块的训练记录',34,WHITE,bold=True)
    write(c,1548,50,f"1 轮    ·    {count} 步    ·    {t['routes']} 趟行程    ·    {t['days']} 个录制日期",23,DIM,right=True)
    pen.line((48,96,1552,96),fill=LINE,width=2)
    items=[('loss','总损失',MINT),('geometry','几何一致性损失',AMBER),
           ('vehicle','车身颜色损失',BLUE),('vehicle_edge','车辆边缘损失','#c7aff7')]
    for i,(field,title,color) in enumerate(items):
        left=48+775*(i%2)
        top=130+287*(i//2)
        values=[r[field] for r in series]
        peak=max(values)
        step=10**(int(np.floor(log10(peak)))-1) if peak else 1.0
        high=ceil(peak/(step*4))*step*4 if peak else 1.0
        write(c,left,top,title,23,WHITE,bold=True)
        write(c,left+710,top,f"平均 {mean(values):.5f}    ·    最高 {peak:.5f}",19,DIM,right=True)
        def xy(k,v):
            return (left+89+620*k/(count-1),top+213-165*v/high)
        for j in range(5):
            tick=high*j/4
            x,y=xy(0,tick)
            pen.line((x,y,left+710,y),fill=LINE,width=1)
            write(c,left+77,y,f'{tick:.4g}',17,DIM,right=True)
        for k in [1,8,16,24,32]:
            x=xy(k-1,0)[0]
            write(c,x+6,top+236,str(k),18,DIM,right=True)
        pts=[xy(k,v) for k,v in enumerate(values)]
        pen.line(pts,fill=color,width=3,joint='curve')
        for x,y in pts:pen.ellipse((x-4,y-4,x+4,y+4),fill=color)
    pen.line((48,706,1552,706),fill=LINE,width=2)
    write(c,48,744,'横轴为训练步，纵轴为损失值，无单位。每一步对应一个不同的窗口。请读原始波动，不能把首尾差当作同一样本的改善。',22,WHITE)
    write(c,48,790,f'来源   comma2k19 单前视训练窗口    /    fit/steps.json    /    全部 {count} 步等权平均。车辆项使用实拍检测区域。',20,DIM)
    return c


def export(root,folder,check):
    logs=training(root)
    png(folder/'architecture.png',np.asarray(architecture()),check)
    png(folder/'training.png',np.asarray(chart(logs)),check)
    return logs
