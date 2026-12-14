"""Two aspects of the same curve. Label the output, never change the source samples."""
import argparse
from PIL import Image, ImageDraw
import numpy as np
from .visual import font
from .identity_eval import RUN, PREV, read, require
from V3.viewer import png

def draw(arm,check):
    key='curve-07'
    folder=RUN/arm/'viewer'
    image=Image.new('RGB',(1392,780),'#0d1c29')
    pen=ImageDraw.Draw(image)
    def text(x,y,s,size=20,fill='#e5eef6',bold=False):
        pen.text((x,y),s,fill,font(size,bold),anchor='lm')
    windows={}
    for a,p in [('object',PREV),(arm,RUN)]:
        data=read(p/'vehicles'/f'{a}-scores.json')
        windows[a]=next(w for w in data['windows'] if w['key']==key)
    m=read(RUN/arm/'metrics.json')
    w=next(x for x in m['windows'] if x['key']==key)
    text(16,30,'同一个右转，前半段和末帧的差别',28,bold=True)
    text(854,30,f"comma2k19   /   {key}   /   截止原帧 {w['cutoff']}   /   448 × 256 像素",18,'#a7bfd1')
    for col,(a,title) in enumerate([('truth','未来实拍'),('object','上一版  object'),(arm,'连续跟踪  '+arm)]):
        x=16+456*col
        text(x,78,title,24,'#92e7ca' if col==2 else '#f2f5fa',True)
        for i,t in enumerate((4,8)):
            y=103+i*316
            with Image.open(folder/'frames'/key/f'{a}-{t}.png') as src:
                require(src.size==(448,256),'unexpected frame size')
                image.paste(src,(x,y))
            d=windows[arm if a=='truth' else a]['frames'][t-1]
            if a=='truth':
                line=f"+0.{t} 秒   ·   原帧 {w['cutoff']+2*t}   ·   实拍检出 {d['real']} 框"
            else:
                line=f"匹配 {d['matched']} / {d['real']}   ·   生成画面共检出 {d['predicted']} 框"
            text(x,y+282,line,21,'#ffc08d' if i==1 and col else '#c9dae6')
    text(16,751,'同一目标帧。用 YOLOv5s 逐框核对。重叠比例至少 50% 才算匹配。漏配可能来自位置偏差、模糊或检测器漏检。',20,'#a7bfd1')
    png(folder/'early-late.png',np.asarray(image),check)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('arm')
    cli.add_argument('--check',action='store_true')
    args=cli.parse_args()
    draw(args.arm,args.check)
