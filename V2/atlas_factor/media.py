"""Make synchronized comparisons from untouched RGB. Raw arrays alone are scored."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image,ImageFont,ImageDraw
import numpy as np
from V2.atlas_views.make_video import CJK,encode,probe
from .assessment import OUT, NAMES, TEST, PATHS, read, sha
from .wide_eval import checked_source, reference, LINES


def render(case):
    src=case.split('-')[0]
    _,K,wide,_=checked_source(OUT,src)
    dest=OUT/'clips'
    dest.mkdir(exist_ok=True)
    mp4=dest/(case+'.mp4')
    poses=np.load(OUT/case/'both/poses.npy')
    sources=[OUT/case/a/'rgb.npy' for a in NAMES]
    source_sha=[sha(p) for p in sources]+[sha(OUT/'wide'/(src+'.png')),sha(OUT/case/'both/poses.npy'),sha(Path(__file__))]
    receipt=mp4.with_suffix('.json')
    if receipt.exists():
        old=read(receipt)
        if mp4.exists() and old['sources']==source_sha and sha(mp4)==old['sha'] and probe(mp4)==old['info']:
            return old
    rgb=[np.load(p,mmap_mode='r') for p in sources]
    ff=lambda n:ImageFont.truetype(CJK,n,index=2)
    body,small=ff(18),ff(15)
    bg=Image.new('RGB',(932,668),'#101d2b')
    g=ImageDraw.Draw(bg)
    g.text((14,7),PATHS[case]+'     /     30° 摇镜     ·     10 帧/秒',font=body,fill='#e6f8ff')
    spans=[]
    for j,title in enumerate(['同刻宽图参照  ·  斜线区未测',*NAMES.values()]):
        x,y=12+460*(j%2),43+298*(j//2)
        g.rectangle((x,y,x+447,y+29),fill=['#36536a','#475565','#295a85','#056653'][j])
        g.text((x+9,y+2),title,font=body,fill='#fff')
        spans.append((x,y+30))
    g.text((13,641),'核对车灯和道路边缘。左上为同一曝光下的旋转参照。其它三格均为模型完整输出。',font=small,fill='#d0e6f0')
    def frame(i):
        pic=bg.copy()
        ImageDraw.Draw(pic).text((915,7),f'第 {i:02d} / 60 帧      {i/10:.1f} 秒     {i*.5:.1f}°',font=body,anchor='ra',fill='#a6e4ce')
        fig,region=reference(wide,K,poses[i])
        arrays=[np.where(region['unknown'][...,None],LINES,fig),*[x[i] for x in rgb]]
        data=np.array(pic)
        for (x,y),raw in zip(spans,arrays):data[y:y+256,x:x+448]=raw
        return data
    frames=np.stack([frame(i) for i in range(61)])
    for i in (8,24,60):Image.fromarray(frames[i]).save(dest/f'{case}-{i}.png')
    info=encode(mp4,frames)
    meta=dict(sources=source_sha,sha=sha(mp4),info=info)
    receipt.write_text(json.dumps(meta,indent=2)+'\n')
    print(case,info['nb_read_frames'],info['duration'],flush=True)
    return meta

if __name__=='__main__':
    with ThreadPoolExecutor(2) as workers:
        clips=dict(zip(TEST,workers.map(render,TEST)))
    (OUT/'clips/manifest.json').write_text(json.dumps(clips,indent=2)+'\n')
