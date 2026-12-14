"""Offline audit of vehicle boxes in 47 fixed replays. No use by prediction or training."""
from __future__ import annotations
from collections import defaultdict
import argparse
from statistics import mean
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from .vehicle_detector import iou
from .vehicle_replay import get_record,selected,load,OUT,ARMS,SENSOR
from .vehicle_cutoff import WIDE
from .vehicle_labels import region,write_metadata
from V3.evaluate import sha,read

LIMIT=float(np.degrees(np.arctan(415.5/650.5432366)-np.arctan(223.5/650.5432366)))
# Visual review of the recording (see vehicle-crops.png), in coordinates of
# the original 448x256 RGB target. Fixed before any new model images were read.
EXAMPLE={5:[440,115,448,145],6:[413,109,448,145],7:[390,109,439,143],8:[369,108,416,142]}

def pairs(real,pred,threshold):
    candidates=[]
    for i,a in enumerate(real):
        for j,b in enumerate(pred):
            overlap=float(iou(np.array(a['xyxy']),np.array(b['xyxy'])))
            if overlap>=threshold:
                candidates.append((-overlap,i,j))
    taken=set()
    seen=set()
    hits=[]
    for neg,i,j in sorted(candidates):
        if i in taken or j in seen:continue
        hits.append(dict(overlap=-neg,real_index=i,pred_index=j))
        taken.add(i);seen.add(j)
    return hits

def patch(a,b,xyxy):
    x,y,r,d=xyxy
    u,v=[im[y:d,x:r].astype(np.float64) for im in (a,b)]
    p,q=[im@np.array([.299,.587,.114]) for im in (u,v)]
    p-=p.mean()
    q-=q.mean()
    # No translational search or image rescaling: a shifted vehicle is penalized.
    den=float(np.linalg.norm(p)*np.linalg.norm(q))
    return dict(xyxy=xyxy,rgb_mae=float(abs(u-v).mean()),
                luma_correlation=float((p*q).sum()/den) if den>1e-6 else None)

def frame(key,t,a,b,real,pred,outside):
    matches=pairs(real,pred,.5)
    m=region(real)
    roi=m & outside
    err=abs(a.astype(np.int16)-b)
    row=dict(t=t,real=len(real),predicted=len(pred),matched=len(matches),
             matched_loose=len(pairs(real,pred,.3)),pairs=matches,
             real_pixels=int(m.sum()),real_outside_pixels=int(roi.sum()),
             sum_absolute_rgb=int(err[m].sum()),sum_outside_rgb=int(err[roi].sum()))
    if key=='curve-01' and t in EXAMPLE:
        manual=EXAMPLE[t]
        p=patch(a,b,manual)
        for label,boxes in [('real',real),('generated',pred)]:
            overlap=max((float(iou(np.array(manual),np.array(item['xyxy']))) for item in boxes),default=0.)
            p[label+'_best_iou']=overlap
            p[label+'_matched']=overlap>=.5
        p['outside_fraction']=float(outside[manual[1]:manual[3],manual[0]:manual[2]].mean())
        row['right_vehicle']=p
    return row

def divide(num,den):
    return num/den if den else None

def aggregate(frames):
    d={k:sum(f[k] for f in frames) for k in ('real','predicted','matched','matched_loose',
       'real_pixels','real_outside_pixels','sum_absolute_rgb','sum_outside_rgb')}
    d.update(frames=len(frames),with_real=sum(f['real']>0 for f in frames),
        recall=divide(d['matched'],d['real']),recall_loose=divide(d['matched_loose'],d['real']),
        precision=divide(d['matched'],d['predicted']),extra=d['predicted']-d['matched'],
        unmatched=d['real']-d['matched'],mae=divide(d['sum_absolute_rgb'],d['real_pixels']*3),
        outside_mae=divide(d['sum_outside_rgb'],d['real_outside_pixels']*3))
    return d

def group(rows):
    by_route=defaultdict(list)
    for w in rows:
        by_route[w['route']].append(w)
    def avg(a):
        return mean(a) if a else None
    def rmean(key):
        z={}
        for route,jobs in by_route.items():
            val=[]
            for job in jobs:
                measured=[aggregate([f])[key] for f in job['frames']]
                measured=[x for x in measured if x is not None]
                if measured:val.append(avg(measured))
            if val:z[route]=avg(val)
        return dict(routes=len(z),mean=avg(list(z.values())),by_route=z)
    return dict(keys=[w['key'] for w in rows],windows=len(rows),routes=len(by_route),
        with_real_windows=sum(w['summary']['real']>0 for w in rows),
        pooled=aggregate([f for w in rows for f in w['frames']]),
        route_mean={k:rmean(k) for k in ('recall','recall_loose','precision','mae','outside_mae')},
        by_time=[aggregate([w['frames'][t] for w in rows]) for t in range(8)])

def score(arm,ref,trial,check=False):
    assert arm in ARMS and ref['model']==trial['model']
    rows=[]
    for case in selected():
        key=case['key']
        a,b=load(case,'truth'),load(case,arm)
        real=ref['windows'][key]['frames']
        pred=trial['windows'][key]['frames']
        with np.load(SENSOR/key/'masks.npz',allow_pickle=False) as z:
            outside=z['outside']
        assert outside.shape==(8,256,448)
        frames=[frame(key,t,a[t],b[t],real[t-1],pred[t-1],outside[t-1]) for t in range(1,9)]
        rows.append(dict(key=key,route=case['route'],angle=case['request_deg'][-1],frames=frames,
                         summary=aggregate(frames)))
    curves=[w for w in rows if w['key'].startswith('curve-')]
    original=[w for w in rows if not w['key'].startswith('curve-')]
    right=[w for w in curves if w['angle']>0]
    large=[w for w in right if w['angle']>LIMIT]
    assert [len(g) for g in (curves,original,right,large)]==[24,23,12,5]
    groups={k:group(g) for k,g in [('all',rows),('curves',curves),('original',original),
        ('right',right),('large_right',large)]}
    trace=next(w for w in rows if w['key']=='curve-01')['frames']
    report=dict(arm=arm,groups=groups,windows=rows,model=trial['model'],
                reference_boxes_sha=sha(OUT/'truth-boxes.json'),pred_boxes_sha=sha(OUT/(arm+'-boxes.json')),
                example={str(f['t']):f['right_vehicle'] for f in trace if f.get('right_vehicle')},
                example_success=bool(trace[-1]['right_vehicle']['generated_matched']),
                rule='Same COCO YOLOv5s for truth and generation, one-to-one greedy highest IoU >=0.50; sensitivity 0.30. Car/bus/truck form one category. RGB MAE on union of recorded boxes, 0..255. No duplicate credit. Pooled statistics count detections, not distinct cars. Route mean uses valid frames, then windows, then complete trips, all equal weight at each step. Missing denominators are null.',
                limit_deg=LIMIT,limitations='Pseudo-labels, same detector as training targets and cutoff boxes. Different camera path, blur and partial visibility can prevent a match. A match need not preserve the same vehicle. curve-01 grayscale correlation uses static visually reviewed crops from real frames, not a class label.')
    write_metadata(OUT/(arm+'-scores.json'),report,check)
    for k in ('all','curves','large_right'):
        g=groups[k]
        p=g['pooled']
        print(arm,k,'matches',p['matched'],'of',p['real'],'extra',p['extra'],'mae',p['mae'],
              'trip recall',g['route_mean']['recall']['mean'])
    print(arm,'curve-01 t8',report['example']['8'])
    return report

def sheet(arms,reports):
    """Unmodified crops and one overview image per variant, for independent visual checks."""
    name={'truth':'未来实拍','sensor':'上轮扩幅','long':'长记忆','track':'运动补偿','focus':'新增监督'}
    case=next(w for w in selected() if w['key']=='curve-01')
    width=1420
    height=190+174*(1+len(arms))+88
    page=Image.new('RGB',(width,height),'#0c1620')
    pen=ImageDraw.Draw(page)
    def text(x,y,s,size=18,color='#eef5fa'):
        font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',size,index=2)
        pen.text((x,y),s,font=font,fill=color,anchor='lm')
    text(26,34,'右转 25.45°  ·  银色车还在吗',26)
    text(26,86,'截止宽图右边缘可见这辆车。',19)
    text(26,120,'中央画面在 +0.5 秒才看到车尾。',19)
    raw=np.load(WIDE/'curve-01.npz')['rgb'][-1]
    page.paste(Image.fromarray(raw[92:170,-100:]).resize((176,137)),(437,11))
    text(650,58,'左列展示 +0.8 秒全图。绿色方框标出右侧取景范围。')
    text(650,96,'右侧四帧按同一位置裁剪。看车灯、后窗及两侧轮廓。')
    text(26,169,'curve-01',17,'#88c2e6')
    text(196,169,'原帧 406  ·  末帧',17,'#88c2e6')
    for t in range(5,9):
        text(483+(t-5)*234,169,f'+0.{t} 秒',17,'#88c2e6')
    for i,side in enumerate(['truth']+list(arms)):
        frames=load(case,side)
        y=190+i*174
        text(26,y+54,name[side],21)
        if side!='truth':
            found=reports[side]['example_success']
            text(26,y+99,'末帧已匹配' if found else '末帧未匹配',16,'#9de6c6' if found else '#ffa697')
        page.paste(Image.fromarray(frames[-1]).resize((280,160)),(175,y))
        pen.rectangle((392,y+57,454,y+106),outline='#92ffd8',width=2)
        for t in range(5,9):
            page.paste(Image.fromarray(frames[t,92:170,-100:]).resize((205,160)),(483+(t-5)*234,y))
    text(26,height-59,'来源为 comma2k19 及同窗离线推理。局部取原始右侧 100 × 78 像素，统一放大。未加锐化。',17)
    text(26,height-27,'末帧匹配要求生成车框与实拍目视框的交并比至少为 0.5。未匹配可能来自模糊、错位、遮挡或检测漏报。',17)
    return page

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('arms',nargs='*')
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--redetect',action='store_true')
    a=parser.parse_args()
    arms=a.arms or list(ARMS)
    assert len(set(arms))==len(arms) and set(arms)<=set(ARMS)
    ref=get_record('truth',a.check,a.redetect)
    reports={}
    for arm in arms:
        reports[arm]=score(arm,ref,get_record(arm,a.check,a.redetect),a.check)
    if arms==list(ARMS):
        page=sheet(arms,reports)
        path=OUT/'curve-01.png'
        if path.exists() or a.check:
            assert np.array_equal(np.asarray(page),np.asarray(Image.open(path)))
        else:page.save(path)
        summary={arm:dict(groups={k:{n:v[n] for n in ['windows','routes','with_real_windows','pooled','route_mean']} for k,v in r['groups'].items()},
                   example=r['example'],example_success=r['example_success']) for arm,r in reports.items()}
        write_metadata(OUT/'comparison.json',summary,a.check)

if __name__=='__main__':main()
