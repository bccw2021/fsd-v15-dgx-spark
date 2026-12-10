"""All figures are generated from the measured pixel arrays and the saved audit."""
from pathlib import Path
import json,argparse
from PIL import Image,ImageDraw,ImageFont
import numpy as np
from .evidence import SOURCE,OUT,VAL,KEYS,sha,read,NEW_K,M
from .evidence_review import publish

def panel(data,check):
    sheet=Image.new('RGB',(1140,678),'#f0f4f1')
    g=ImageDraw.Draw(sheet)
    font=lambda n:ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',n,index=2)
    a,b,c=font(21),font(16),font(14)
    g.text((22,13),'历史窄图中的对应点',font=a,fill='#183e42')
    g.text((402,15),'较早的观测',font=b,fill='#183e42')
    g.text((643,15),'较近的观测',font=b,fill='#183e42')
    g.text((884,15),'截止实拍 · 前视裁剪以外',font=b,fill='#183e42')
    for j,k in enumerate(('f0','f1','p110')):
        row=data['sources'][k];y=48+j*190
        best=max(row['points'],key=lambda x:len(x['matches']))
        with np.load(SOURCE/'inputs'/(k+'.npz')) as z:hist=z['rgb']
        with Image.open(SOURCE/'wide'/(k+'.png')) as im:wide=np.asarray(im)
        e,l=best['matches'][0],best['matches'][-1]
        g.rectangle((14,y,1125,y+178),fill='white')
        g.text((25,y+5),k+'  /  '+('左摇' if VAL[k]=='left' else '右摇')+f"　锚点 {best['id']}",font=b,fill='#183e42')
        def frame(pic,x,y,width,height,left,top,hot):
            x0=max(0,min(pic.shape[1]-width,round(x-width/2)))
            y0=max(0,min(pic.shape[0]-height,round(y-height/2)))
            src=Image.fromarray(pic[y0:y0+height,x0:x0+width])
            sw=224;sh=138
            sheet.paste(src.resize((sw,sh),Image.Resampling.NEAREST),(left,top))
            u=left+round((x-x0+.5)*sw/width);v=top+round((y-y0+.5)*sh/height)
            g.ellipse((u-8,v-8,u+8,v+8),outline='#142031',width=3)
            g.ellipse((u-7,v-7,u+7,v+7),outline=hot,width=2)
        # Context is the contacted region of the original wide camera.
        thumb=Image.fromarray(wide[260:710]).resize((343,132),Image.Resampling.BILINEAR)
        sheet.paste(thumb,(25,y+35))
        for col in [268.7,895.3]:
            u=25+round(col/1164*343)
            g.line((u,y+35,u,y+166),fill='#a9f3da',width=2)
        u=25+round(best['u']/1164*343);v=y+35+round((best['v']-260)/450*132)
        g.ellipse((u-5,v-5,u+5,v+5),outline='#ffcb56',width=2)
        for i,w in enumerate((e,l)):
            xx=402+i*241
            frame(hist[w['h']],w['x'],w['y'],83,51,xx,y+7,'#80ffce')
            g.text((xx,y+148),f"原帧 {w['raw']}   ·   提前 {w['age']:.1f} 秒",font=c,fill='#174943')
        frame(wide,best['u'],best['v'],116,72,884,y+7,'#ffcb56')
        g.text((884,y+148),f"原帧 {row['anchor']}   ·   {len(best['matches'])} 次历史匹配",font=c,fill='#835323')
    g.text((20,625),'左列竖线标出前视裁剪边界。彩色圆圈标出同一局部特征。每行选取历史匹配次数最多的一个点。',font=c,fill='#355860')
    g.text((20,648),'来源为 comma2k19 单前视原片。p244 左摇没有达到筛选条件的位置。图像仅用于检查，不进入模型。',font=c,fill='#355860')
    file=OUT/'validation.png'
    if check:
        with Image.open(file) as old:assert np.array_equal(old,sheet)
    else:sheet.save(file)

def build(check):
    publish(check)
    data=read(OUT/'review.json')
    panel(data,check)
    target=OUT/'index.html'
    page=Path(__file__).with_name('evidence_page.html').read_text().replace('__PAYLOAD__',json.dumps(data,allow_nan=False,ensure_ascii=False))
    if check:assert page==target.read_text()
    else:target.write_text(page)
    print('passed',target)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--check',action='store_true')
    build(p.parse_args().check)
