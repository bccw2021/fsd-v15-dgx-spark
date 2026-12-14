"""Encode a four-window comparison movie. Only lossless arrays enter scoring."""
from .paths import OLD, RUN
import subprocess

import numpy as np

from V3.evaluate import JOINT, checked_rgb, pixels, read, require


def build(root):
    cases = [('tr2','白天'),('ts1','夜间'),('curve-04','左转'),('curve-01','右转')]
    script = """[Script Info]
ScriptType: v4.00+
PlayResX: 1792
PlayResY: 396
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Main,Noto Sans CJK SC,28,&H00FFFFFF,&H00FFFFFF,&H0,&H0,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    def clock(i):
        return f'0:00:{i*.4:05.2f}'
    def label(text,x,y,color='FFFFFF',size=26,start=0,end=32):
        nonlocal script
        bgr=color[4:6]+color[2:4]+color[:2]
        style=r'{\pos(%d,%d)\fs%d\c&H%s&}'%(x,y,size,bgr)
        script+=f'Dialogue: 0,{clock(start)},{clock(end)},Main,,0,0,0,,{style}{text}\n'
    label('单前视回放     ·     预测与同一时刻实拍',18,5,'C5D4DE',28)
    label('预测 10 Hz   /   四分之一速   /   仅未来 8 帧',1340,9,'A9BCCC',23)
    label('实拍参考',18,46,'94D6EA',32)
    label('二阶段   /   MeanFlow',466,46,'6CE4BB',32)
    label('三阶段   /   On-policy',914,46,'F3C572',32)
    label('三阶段   /   朝向对齐',1362,46,'A4B8FF',32)
    label('comma2k19    ·    448 × 256    ·    历史回归，非在线画面',750,359,'B5C5CE',23)
    parts=[]
    for j,(key,title) in enumerate(cases):
        folder=OLD/key
        meta=read(folder/'result.json')
        require(not meta.get('viewer_test_copy') and meta['key']==key,'not a real render')
        anchor,_=checked_rgb(folder,meta)
        truth=pixels(JOINT/'truth'/(key+'.npy'))
        require(np.array_equal(anchor,truth[0]),'wrong cutoff')
        cols=[truth[1:]]
        for experiment in ('meanflow', 'V3', 'aligned'):
            path = folder if experiment=='V3' else root/experiment/key
            row = read(path/'result.json')
            first,video=checked_rgb(path,row)
            require(np.array_equal(first,anchor) and row['history']==meta['history'] and
                    row['trace']['target_c2w_m']==meta['trace']['target_c2w_m'] and
                    row['trace']['noise_sha256']==meta['trace']['noise_sha256'], 'unpaired forecast')
            cols.append(video[1:])
        parts.append(np.concatenate(cols,axis=2))
        label(f'{title}   /   {key}   /   截止原帧 {meta["history"][-1]}',18,356,start=8*j,end=8*j+8)
        for i in range(8):
            label(f'+{(i+1)/10:.1f} 秒',487,356,'6CE4BB',26,8*j+i,8*j+i+1)
    captions = root/'comparison.ass'
    captions.write_text(script)
    filters=['pad=1792:396:0:94:color=0x0b1821','fps=20','ass='+str(captions)]
    dest=root/'comparison.mp4'
    subprocess.run(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1792x256',
        '-framerate','5/2','-i','pipe:0','-vf',','.join(filters),'-an','-c:v','libx264','-threads','2',
        '-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)],
        input=np.concatenate(parts).tobytes(),check=True)
    subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
        'stream=width,height,duration,nb_frames',str(dest)],check=True)


if __name__=='__main__':
    build(RUN)
