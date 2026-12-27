"""Plot time-matched, trip-balanced LPIPS from the original CPU reports."""
import argparse, io, math, json
from pathlib import Path
from statistics import mean
from PIL import Image,ImageDraw
from V3.occlusion.media import WHITE,DIM,MINT,AMBER,write

U=Path(__file__).resolve().parents[2]/'runs/v3-official-20261214'
ARMS={'anchor':('V3 原版',MINT),'matched':('官方读草稿，同步数',AMBER),'bypass':('V3 只取消去噪前的视觉修正','#acbcff')}
def build():
    data={k:json.loads((U/k/'score47.json').read_text()) for k in ARMS}
    c=Image.new('RGB',(1480,700),'#091921')
    draw=ImageDraw.Draw(c)
    write(c,42,49,'同样的采样步数，误差如何随时间变化？',34,WHITE,bold=True)
    write(c,1432,51,'LPIPS  感知差别  ·  无单位  ·  越低越好',22,right=True)
    for (label,col),left in zip(ARMS.values(),(46,383,833)):
        draw.line((left,111,left+47,111),fill=col,width=5)
        write(c,left+66,111,label,23,col)
    series={}
    top=0
    for group in ['original','large']:
        for arm in ARMS:
            g=data[arm]['groups'][group]
            assert g['keys']==data['anchor']['groups'][group]['keys']
            values=[r['images']['lpips'] for r in g['series']]
            assert len(values)==8 and abs(mean(values)-g['images']['lpips'])<1.e-6
            series[group,arm]=values
            top=max(top,max(values))
    limit=max(.4,.1*math.ceil(top*10))
    for j,(group,label) in enumerate([('original','常规 23 窗  ·  8 趟  ·  2 步'),('large','大转角 7 窗  ·  5 趟  ·  4 步')]):
        x=44+724*j
        write(c,x,178,label,25,WHITE,bold=True)
        def pos(i,v):
            return (x+70+i*81,552-310*v/limit)
        for tick in range(5):
            v=limit*tick/4
            _,y=pos(0,v)
            draw.line((x+68,y,x+642,y),fill='#29404c',width=2)
            write(c,x+52,y,f'{v:.2f}',18,right=True)
        for i in range(8):
            write(c,pos(i,0)[0]-16,581,f'{(i+1)/10:.1f}',19)
        for name,(_,color) in ARMS.items():
            xy=[pos(i,v) for i,v in enumerate(series[group,name])]
            draw.line(xy,width=4,fill=color)
            for k,(cx,cy) in enumerate(xy):
                if name=='anchor':
                    draw.rectangle((cx-6,cy-6,cx+6,cy+6),fill=color)
                else:
                    draw.ellipse((cx-5,cy-5,cx+5,cy+5),fill=color)
        write(c,x+356,622,'截止后时间（秒）',19,right=True)
    write(c,42,666,'来源  comma2k19 固定开发回放  ·  448 × 256 像素  ·  每个时刻先平均同一行程的窗口，再对行程等权平均。',20)
    buf=io.BytesIO()
    c.save(buf,format='PNG')
    return buf.getvalue()
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    data=build()
    p=U/'lpips.png'
    if args.check or p.exists():assert data==p.read_bytes()
    else:p.write_bytes(data)
