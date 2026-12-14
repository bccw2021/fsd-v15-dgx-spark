"""No lossless input used for metrics is touched by visualization or the movie encoder."""
import subprocess,argparse
from PIL import Image,ImageFont,ImageDraw
from functools import lru_cache
import numpy as np
from V3.common import read,save,digest
from V3.evaluate import JOINT
from .paths import RUN,BASE
from .vehicle_score import patch,EXAMPLE
from .vehicle_detector import Detector,iou

@lru_cache(None)
def font(n):return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',n,index=2)
def write(canvas,x,y,s,n=20,color='#e3ecf4',anchor='lm'):
    ImageDraw.Draw(canvas).text((x,y),s,font=font(n),fill=color,anchor=anchor)
def images(key):
    yield '未来实拍',np.load(JOINT/'truth'/(key+'.npy'))
    for a,t in [('sensor','上轮扩幅'),('long','三秒记忆'),('track','运动补偿'),('focus','新增监督'),('guard','特征保留 · 补充实验')]:
        yield t,np.load((BASE if a=='sensor' else RUN)/a/key/'rgb.npy')
def movie():
    dest=RUN/'comparison.mp4'
    if dest.exists():raise FileExistsError(dest)
    cases=[r for r in read(RUN/'focus/metrics.json')['windows'] if r['request_deg'][-1]>13.61 or r['key']=='curve-04']
    assert len(cases)==6
    process=subprocess.Popen(['ffmpeg','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','1424x776',
        '-framerate','2','-i','-','-vf','fps=24','-pix_fmt','yuv420p','-c:v','libx264','-threads','3',
        '-crf','16','-movflags','+faststart','-n',str(dest)],stdin=subprocess.PIPE)
    for r in sorted(cases,key=lambda w:w['key']):
        key=r['key']
        clips=list(images(key))
        for t in range(1,9):
            out=Image.new('RGB',(1424,776),'#0d1c29')
            write(out,24,37,'V3   /   转弯时车辆能否保持可见',27)
            write(out,652,37,f"{key}    截止帧 {r['cutoff']}    目标帧 {r['cutoff']+t*2}")
            angle=r['request_deg'][t-1]
            write(out,1398,37,f"请求{'右' if angle>0 else '左'}转 {abs(angle):.2f}°     +{t/10:.1f} 秒",23,'#96e6ce','rm')
            for j,(name,im) in enumerate(clips):
                x=24+464*(j%3)
                y=104+316*(j//3)
                write(out,x,y-22,name,21,'#9bdeca' if j in (0,4) else '#cfdeef')
                out.paste(Image.fromarray(im[t]),(x,y))
            write(out,24,710,'先看实拍中的车灯与车身边缘，再看相同位置有没有丢车或重影。各组使用同一截止时刻、驾驶请求与噪声。',19)
            write(out,24,745,'来源为 comma2k19 与本机离线回放  ·  5 个大右转和 1 个左转  ·  原图 448 × 256 像素  ·  五倍慢放  ·  视频压缩仅用于观看',17,'#99b1c6')
            process.stdin.write(out.tobytes())
    process.stdin.close()
    assert process.wait()==0

def diagnostic():
    folder=RUN/'diagnostics'
    k='curve-01'
    ref=np.load(JOINT/'truth'/(k+'.npy'))
    pictures=[('实拍','未来参考，不给模型',ref),
        ('实拍编解码','只测 Wan 压缩损失',np.load(folder/(k+'-real.npy'))),
        ('运动草稿','仅使用过去观测',np.load(RUN/'guard'/k/'draft.npy')),
        ('草稿编解码','原精度 Wan 往返',np.load(folder/(k+'-exact.npy'))),
        ('源特征解码','含共享视觉校正',np.load(RUN/'guard'/k/'condition.npy')),
        ('新增监督','完整 FlashRender',np.load(RUN/'focus'/k/'rgb.npy')),
        ('特征保留','解码前增加保留门',np.load(RUN/'guard'/k/'rgb.npy'))]
    page=Image.new('RGB',(1400,1216),'#0c1d2b')
    write(page,24,34,'银色车在哪一步变得难以辨认？',28)
    write(page,1374,34,'curve-01   /   请求右转 25.45°   /   截止原帧 390',21,'#a6ebdc','rm')
    write(page,24,78,'检查位置',18,'#9eb7ce')
    for i in range(4):write(page,250+i*205,78,f'+0.{5+i} 秒',18,'#9eb7ce')
    write(page,1090,78,'末帧检测与纹理',18,'#9eb7ce')
    # Separate sensitivity analysis. Keep the unadjusted box for all acceptance calculations.
    baseline=next(w for w in read(RUN.parent/'v3-flashrender-20261213/replay/scores.json')['windows'] if w['key']==k)
    req=baseline['driving']['V3']['request_deg'][-1]
    actual=baseline['recorded']['yaw_right_deg'][-1]
    fx=np.load(RUN/'guard'/k/'K.npy')[0,0]
    u=(EXAMPLE[8][0]+EXAMPLE[8][2])*.5
    centre=float(223.5+fx*np.tan(np.arctan((u-223.5)/fx)+np.deg2rad(actual-req)))
    estimate=read(RUN/'guard'/k/'result.json')['trace']['shared']['retrieval']['tracking']['proposals'][0]['centre_x'][-1]
    K=np.load(RUN/'guard'/k/'K.npy')
    x0,y0,x1,y1=EXAMPLE[8]
    spec=np.array([[x,y,1] for x in (x0,x1) for y in (y0,y1)])
    a=np.deg2rad(actual-req)
    rot=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
    projection=K@rot@np.linalg.inv(K)@spec.T
    xy=projection[:2]/projection[2]
    box2=np.r_[xy.min(1),xy.max(1)]
    out=dict(camera=dict(request=req,actual=actual,real_x=u,rotation_only_x=centre,projected_x=estimate,
        rotation_only_box=box2.tolist(),note="Exploratory. Assumes identical camera centres and pure yaw. Not a new reference or acceptance metric."))
    det=Detector()
    for i,(label,note,raw) in enumerate(pictures):
        y=99+i*148
        write(page,24,y+44,label,22,'#e9f3ff')
        write(page,24,y+83,note,16,'#9dc0d5')
        for j,t in enumerate(range(5,9)):
            page.paste(Image.fromarray(raw[t,92:163,343:448]).resize((196,133)),(250+j*205,y))
        obs=raw[8]; x0,y0,x1,y1=EXAMPLE[8]
        p=patch(ref[8],obs,EXAMPLE[8])
        img=obs[y0:y1,x0:x1].astype(float).mean(2)
        p['mean_abs_gradient']=float((abs(np.diff(img,axis=0)).mean()+abs(np.diff(img,axis=1)).mean())/2)
        boxes=det(obs)
        p['detections']=boxes
        p['best_iou']=max([0.]+[float(iou(np.array(EXAMPLE[8]),np.array(box['xyxy']))) for box in boxes])
        p['rotation_only_iou']=max([0.]+[float(iou(box2,np.array(box['xyxy']))) for box in boxes])
        p['rgb_sha']=digest(raw)
        out[label]=p
        write(page,1090,y+38,'车框重叠 %.2f'%p['best_iou'],19,'#9eedd6' if p['best_iou']>=.5 else '#f5b27e')
        write(page,1090,y+72,'纹理相关 %.2f'%p['luma_correlation'],17)
        write(page,1090,y+102,'平均梯度 %.2f 级/像素'%p['mean_abs_gradient'],16)
    write(page,24,1150,'看后窗、车身轮廓与车灯。固定放大同一区域。末帧以人工圈定的实拍车框为参照，检测框交并比达到 0.50 才算匹配。',17)
    write(page,24,1185,'来源为 comma2k19 与本地离线结果。纹理相关为灰度相关系数，范围 −1 至 1。梯度反映相邻亮度差，噪声也会使它升高。',16,'#9fb4c4')
    page.save(folder/'case.png')
    save(folder/'case.json',out)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('cmd',choices=['movie','diagnostic'])
    opt=p.parse_args()
    (movie if opt.cmd=='movie' else diagnostic)()
