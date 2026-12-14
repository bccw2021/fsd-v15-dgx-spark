"""Aligned views, for the report. Draw only captions outside the observation arrays."""
import argparse
import numpy as np
from PIL import Image,ImageDraw
from .identity import OLD,RUN
from V3.evaluate import read,JOINT
from V3.visibility.visual import font
from V3.viewer import png

def main(arm,check):
    sides=['实拍','上一版  stable','本轮  '+arm]
    sheet=Image.new('RGB',(1400,818),'#0e2230')
    draw=ImageDraw.Draw(sheet)
    def label(x,y,s,sz=21,colour='#eaf5ff',bold=False):
        draw.text((x,y),s,fill=colour,font=font(sz,bold),anchor='lm')
    label(20,36,'大右转末帧    /    +0.8 秒',30,bold=True)
    label(640,36,'原始 448 × 256 像素，画面按相同坐标截取，未放大或锐化',21,'#b0cbdc')
    for i,z in enumerate(sides):label(20+i*456,88,z,24,'#83ead0' if i==2 else '#f2f5fa',True)
    scores=[]
    for root,a in ((OLD,'stable'),(RUN,arm)):
        d=read(root/'vehicles'/(a+'-scores.json'))
        scores.append({t['key']:t['frames'][-1] for t in d['windows']})
    for j,(key,title) in enumerate([('curve-05','看左侧红车与右侧桥下'),('curve-03','看夜间白车的高度'),('curve-07','看左侧灰车与右边缘的缺失')]):
        y=128+j*217
        row=[np.load(p,allow_pickle=False)[8,37:201] for p in (JOINT/'truth'/(key+'.npy'),OLD/'stable'/key/'rgb.npy',RUN/arm/key/'rgb.npy')]
        for i,rgb in enumerate(row):
            x=20+456*i
            s=scores[i-1][key]
            msg=key+'    '+title if i==0 else f"实拍 {s['real']} 框    匹配 {s['matched']} 框    未配对 {s['predicted']-s['matched']} 框"
            label(x,y,msg,19,'#bed0de' if i<2 else '#83ead0')
            sheet.paste(Image.fromarray(rgb),(x,y+20))
    label(20,789,'来源为 comma2k19 开发回放。按整图计数。YOLOv5s 置信度至少 0.35，交并比至少 0.50，一对一匹配。',19,'#b0cbdc')
    png(RUN/arm/'comparison.png',np.asarray(sheet),check)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('arm')
    cli.add_argument('--check',action='store_true')
    a=cli.parse_args()
    main(a.arm,a.check)
