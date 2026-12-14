"""Encode the primary comparison and optional two-window sensor diagnostic. Only lossless arrays enter scoring."""
from .report import PREV, RUN, completed_arms
import subprocess

import numpy as np

from V3.evaluate import JOINT, checked_rgb, pixels, read, require


def build(root):
    cases = [('curve-01','右转'),('curve-04','左转'),('curve-07','右转'),('ts1','夜间')]
    primary_count = len(cases)
    extra = "sensor" in completed_arms(root)
    if extra:
        cases += [('curve-01','右转'),('curve-04','左转')]
    split,total = primary_count*8, len(cases)*8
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
    def label(text,x,y,color='FFFFFF',size=26,start=0,end=total):
        nonlocal script
        bgr=color[4:6]+color[2:4]+color[:2]
        style=r'{\pos(%d,%d)\fs%d\c&H%s&}'%(x,y,size,bgr)
        script+=f'Dialogue: 0,{clock(start)},{clock(end)},Main,,0,0,0,,{style}{text}\n'
    label('单前视回放     ·     相同转角请求与同步实拍',18,5,'C5D4DE',28,end=split)
    label('预测 10 Hz   /   四分之一速   /   仅未来 8 帧',1340,9,'A9BCCC',23)
    label('实拍参考',18,46,'94D6EA',32)
    label('上轮   /   单帧对齐',466,46,'6CE4BB',32)
    label('本轮   /   历史检索',914,46,'F3C572',32,end=split)
    label('本轮   /   相机微调',1362,46,'A4B8FF',32,end=split)
    if extra:
        label('补充诊断     ·     保持权重，增加竖向视野并平滑剩余缺口',18,5,'F3C572',28,start=split)
        label('本轮   /   相机微调',914,46,'A4B8FF',32,start=split)
        label('补充   /   竖向扩幅',1362,46,'F3C572',32,start=split)
    label('comma2k19    ·    448 × 256    ·    离线回放',750,359,'B5C5CE',23)
    parts=[]
    for j,(key,title) in enumerate(cases):
        folder=PREV/'aligned'/key
        meta=read(folder/'result.json')
        require(not meta.get('viewer_test_copy') and meta['key']==key,'not a real render')
        anchor,_=checked_rgb(folder,meta)
        truth=pixels(JOINT/'truth'/(key+'.npy'))
        require(np.array_equal(anchor,truth[0]),'wrong cutoff')
        cols=[truth[1:]]
        versions = ('aligned','search','tuned') if j<primary_count else ('aligned','tuned','sensor')
        for experiment in versions:
            path = folder if experiment=='aligned' else root/experiment/key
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
    probe = subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
        'stream=width,height,duration,nb_frames','-of','default=nw=1',str(dest)],text=True)
    stream = dict(line.split('=',1) for line in probe.splitlines())
    require(int(stream['width'])==1792 and int(stream['height'])==396 and int(stream['nb_frames'])==total*8 and
            abs(float(stream['duration'])-total*.4)<.001,'unexpected output length')
    print(dest,stream, 'supplement starts at 12.8 s' if extra else 'primary comparison only')


if __name__=='__main__':
    build(RUN)
