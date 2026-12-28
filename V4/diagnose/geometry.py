"""V4.1-A locked-ROI 2D edge and correspondence diagnostics. CPU only.

python3 -B -m V4.diagnose.geometry baseline
Use --key curve-15 for a separate probe and --check to verify the report.
No forecasts or pose requests are produced by this program.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import fmean
import numpy as np

from V2.atlas_factor.prepare import cv2
from V4.region.landmarks import match, block, unique_real

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT/'runs/v41-diagnose-20261228'
JOINT = ROOT/'runs/v2-joint-20261213'
VEH = ROOT/'runs/v3-memory-20261213/vehicles'
DRIVE = ROOT/'runs/v4-control-20261214/driving.json'
CRUISE = ROOT/'runs/v4-recover-20261214/cruise/score47.json'
PIN = {
    VEH/'truth-boxes.json':'a4c63d43ce3b8aa36bb4c5c8add0bad15199b5977ce7936407f9e5649ef84eba',
    JOINT/'score.json':'bf834dd1199d23114af6eb58a2915897a007357b03e7653d819b554a880113d8',
    DRIVE:'b2d5ebc9a6c1247f8c2833c77b035243b5d2ed73a6e28260d06baca630bcb301',
    CRUISE:'a88bb1bb174a39e0c70e1f96c63aff29d0b265fd262318a1500493f923cf0d78',
}
STAGES = ('draft','wan','rgb')
REGIONS = ('road','background')
Y,X = np.indices((256,448))
ROAD = (Y>=120)&(Y<226)&(abs(X-223.5)<=125+.75*(Y-120))
BG = (Y>=24)&(Y<120)&(X>=20)&(X<428)
DISK = np.uint8((np.arange(-3,4)[:,None]**2+np.arange(-3,4)**2)<=9)
LK = dict(winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,30,.01))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text())


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()


def clip(path):
    x=np.load(path,allow_pickle=False)
    require(x.shape==(9,256,448,3) and x.dtype==np.uint8, str(path))
    return x


def gray(rgb):
    return [cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in rgb]


def regions(boxes,offset=0):
    usable=np.ones((256,448),bool)
    for box in boxes:
        x0,y0,x1,y1=np.rint(box[:4]).astype(int)
        left,right=max(0,x0-offset-10),min(448,x1-offset+11)
        if right>left:
            usable[max(0,y0-10):min(256,y1+11),left:right]=False
    return {'road':ROAD&usable,'background':BG&usable}


def edges(gray):
    x=cv2.GaussianBlur(gray,(3,3),.8)
    edge=cv2.Canny(x,24,56,L2gradient=True)>0
    theta=cv2.phase(cv2.Sobel(x,cv2.CV_32F,1,0),cv2.Sobel(x,cv2.CV_32F,0,1),angleInDegrees=True)
    return edge,(np.rint(theta/30).astype(np.uint8)%6)


def edge_counts(real,other,roi):
    """Fixed real edge support. Report symmetric scores alongside directional loss."""
    a,b=real[0]&roi,other[0]&roi
    # Exact 3 px disk. 6 unsigned gradient bins, one bin tolerance either side.
    ys,xs=np.nonzero(roi)
    if len(xs):
        sl=np.s_[ys.min():ys.max()+1,xs.min():xs.max()+1]
        a,b=a[sl],b[sl]
        da,db=real[1][sl],other[1][sl]
        nr=npred=0
        for k in range(6):
            ar=a&(da==k)
            bp=b&(db==k)
            nr+=np.count_nonzero(ar & cv2.dilate(np.uint8(b&(((db.astype(np.int16)-k+1)%6)<3)),DISK).astype(bool))
            npred+=np.count_nonzero(bp & cv2.dilate(np.uint8(a&(((da.astype(np.int16)-k+1)%6)<3)),DISK).astype(bool))
        dist=cv2.distanceTransform(np.uint8(~b),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        total=float(np.minimum(12.,dist[a]).sum(dtype=np.float64))
    else:
        nr=npred=0
        total=0.
    return dict(area_px=int(roi.sum()),edges_real=int(a.sum()),edges_pred=int(b.sum()),
                edges_found=int(nr),edges_explained=int(npred),edge_distance_sum_px=total)


def anchors(prev,now,pmask,nmask):
    """Real-only feature pairs with round-trip consistency and distinctive texture."""
    corners=cv2.goodFeaturesToTrack(now,64,.012,9,mask=np.uint8(nmask))
    if corners is None:
        return 0,[]
    start,ok,_=cv2.calcOpticalFlowPyrLK(now,prev,corners,None,**LK)
    back,ok2,_=cv2.calcOpticalFlowPyrLK(prev,now,start,None,**LK)
    good=ok[:,0].astype(bool)&ok2[:,0].astype(bool)&(np.linalg.norm(back-corners,axis=2)[:,0]<=1)
    pairs=[]
    for i in np.flatnonzero(good):
        x,y,u,v=map(int,np.rint([*start[i,0],*corners[i,0]]))
        if not (20<=x<428 and 20<=y<236 and pmask[y,x]):
            continue
        a,b=block(prev,x,y),block(now,u,v)
        if min(a.std(),b.std())<4 or cv2.matchTemplate(a,b,cv2.TM_CCOEFF_NORMED)[0,0]<.75:
            continue
        if unique_real(prev,x,y) and unique_real(now,u,v):
            pairs.append((x,y,u,v))
    return len(corners),pairs


def offsets(real,pred,t,points,prev_mask,mask):
    """Form matches to both real endpoints separately, so lost points never score as static."""
    out=[]
    for x,y,u,v in points:
        a=[0,0] if t==1 else match(real[t-1],pred[t-1],x,y)
        b=match(real[t],pred[t],u,v)
        if a is None or b is None or not prev_mask[y+a[1],x+a[0]] or not mask[v+b[1],u+b[0]]:
            out.append(None)
        else:
            out.append(a+b)
    return out


def motion_counts(points,observed,common):
    active=[(i,z) for i,z in enumerate(observed) if z is not None]
    errors={i:math.hypot(z[2]-z[0],z[3]-z[1]) for i,z in active}
    good=sum(max(math.hypot(*z[:2]),math.hypot(*z[2:]),errors[i])<=3 for i,z in active)
    return dict(references=len(points),matched=len(active),success=good,
                motion_sum_px=sum(errors.values()),common=len(common),
                common_motion_sum_px=sum(errors[i] for i in common),
                observed_motion_sum_px=sum(math.hypot(u-x,v-y) for x,y,u,v in points),
                target_sum_px=sum(math.hypot(*z[2:]) for i,z in active))


def divide(a,b):
    return a/b if b else None


def metrics(counts):
    r=counts['edges_real']
    p=counts['edges_pred']
    recall=divide(counts['edges_found'],r)
    precision=divide(counts['edges_explained'],p)
    f1=None if not r else 0. if not (recall and precision) else 2*recall*precision/(recall+precision)
    return dict(edge_f1=f1,edge_recall=recall,edge_precision=precision,
                edge_mae_px=divide(counts['edge_distance_sum_px'],r),
                motion_success=divide(counts['success'],counts['references']),
                motion_coverage=divide(counts['matched'],counts['references']),
                motion_mae_px=divide(counts['motion_sum_px'],counts['matched']),
                common_motion_mae_px=divide(counts['common_motion_sum_px'],counts['common']),
                target_mae_px=divide(counts['target_sum_px'],counts['matched']),
                observed_motion_px=divide(counts['observed_motion_sum_px'],counts['references']))


def evaluate_frame(real,pred,t,masks):
    ref=edges(real[t])
    other={s:edges(p[t]) for s,p in pred.items()}
    out={s:{} for s in STAGES}
    refs={}
    for region in REGIONS:
        mask=masks[t][region]
        # Do not reject a real feature merely for crossing the road/sky split.
        prev_mask=masks[t-1]['road']|masks[t-1]['background']
        n,points=anchors(real[t-1],real[t],prev_mask,mask)
        linked={s:offsets(real,pred[s],t,points,prev_mask,mask) for s in STAGES}
        common=[i for i in range(len(points)) if all(linked[s][i] is not None for s in STAGES)]
        refs[region]=dict(candidates=n,points=points,offsets=linked,mask_sha=digest(mask))
        for s in STAGES:
            counts=edge_counts(ref,other[s],mask)
            counts.update(motion_counts(points,linked[s],common))
            out[s][region]={**counts,**metrics(counts)}
    return dict(t_ds=t,refs=refs,**out)


def window(base,k,w,boxes,driving):
    directory=base/k
    result=read(directory/'result.json')
    d=read(directory/'driver.json')
    frames=w['raw_frame_indices']
    require(d['key']==w['key']==k==result['key']==driving['key'] and
            w['route']==boxes['route']==driving['route'] and
            w['cutoff']==result['cutoff']==driving['cutoff']==d['cutoff_frame'],k+' identity')
    require(frames==[w['cutoff']+i*2 for i in range(9)],k+' timing')
    real=clip(JOINT/'truth'/f'{k}.npy')
    require(digest(real)==w['truth_sha256']==boxes['digest'] and
            digest(real[0])==result['input_sha256'],k+' reference change')
    packet=VEH/f'cutoff-{k}.json'
    cut=read(packet)
    require(cut['frame']==frames[0] and cut['digest']==result['wide_sha256'] and
            cut['shape']==[256,832,3],k+' cutoff mask')
    masks=[regions(cut['boxes'],192)]+[regions([b['xyxy'] for b in items]) for items in boxes['frames']]
    camera=d['camera']
    ref=w['recorded']
    pos=np.linalg.norm(np.asarray(camera['xy_m'])[1:]-ref['xy_m'],axis=1)
    yaw=abs((np.asarray(camera['yaw_right_deg'])[1:]-ref['yaw_right_deg']+180)%360-180)
    np.testing.assert_allclose(pos,driving['camera_xy_errors_m'],atol=1e-8,rtol=0)
    np.testing.assert_allclose(yaw,driving['camera_yaw_errors_deg'],atol=1e-8,rtol=0)
    items={s:clip(directory/(s+'.npy')) for s in STAGES}
    hashes={s:digest(x) for s,x in items.items()}
    for stage in STAGES:
        if stage+'_sha256' in result:
            require(result[stage+'_sha256']==hashes[stage],k+' '+stage)
    pred={s:gray(x) for s,x in items.items()}
    gt=gray(real)
    rows=[]
    for t in range(1,9):
        row=evaluate_frame(gt,pred,t,masks)
        row.update(raw_frame=frames[t],camera_xy_m=float(pos[t-1]),camera_yaw_deg=float(yaw[t-1]),
                   alignment_ms=w['alignment_error_ms'][t])
        rows.append(row)
    return dict(frames=rows,route=w['route'],cutoff=w['cutoff'],truth_sha=w['truth_sha256'],
                cutoff_mask_file_sha=sha(packet),camera_sha=sha(directory/'driver.json'),stages=hashes)


def aggregate(rows):
    values={k:sum(r[k] for r in rows) for k in (
        'area_px','edges_real','edges_pred','edges_found','edges_explained','edge_distance_sum_px',
        'references','matched','success','motion_sum_px','common','common_motion_sum_px',
        'observed_motion_sum_px','target_sum_px')}
    return {**values,**metrics(values),
            'frames':len(rows),'frames_with_edges':sum(r['edges_real']>0 for r in rows),
            'frames_with_points':sum(r['references']>0 for r in rows)}


def summarize(windows,keys,times):
    group=[windows[k] for k in keys]
    all_frames=[row for w in group for row in w['frames'] if row['t_ds'] in times]
    routes=sorted(set(w['route'] for w in group))
    table=dict(windows=len(keys),routes=len(routes),frames=len(all_frames),
               camera_xy_m=fmean(row['camera_xy_m'] for row in all_frames),
               camera_yaw_deg=fmean(row['camera_yaw_deg'] for row in all_frames))
    for stage in STAGES:
        table[stage]={}
        for name in REGIONS:
            values=aggregate([r[stage][name] for r in all_frames])
            per=[(w['route'],aggregate([q[stage][name] for q in w['frames'] if q['t_ds'] in times])) for w in group]
            # Micro estimates are the primary summaries. Also expose equal-trip rates.
            for key in ('edge_f1','motion_success'):
                means=[fmean(row[key] for t,row in per if t==route and row[key] is not None)
                       for route in routes if any(t==route and r[key] is not None for t,r in per)]
                values[key+'_trip_mean']=fmean(means) if means else None
                values[key+'_trips']=len(means)
            table[stage][name]=values
    return table


def analyze(base,key=None):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(17)
    cv2.ocl.setUseOpenCL(False)
    for file,h in PIN.items():
        require(sha(file)==h,'reference drift '+str(file))
    shots=read(JOINT/'score.json')
    truth=read(VEH/'truth-boxes.json')['windows']
    drive={v['key']:v for v in read(DRIVE)['windows']}
    old=read(CRUISE)
    series={w['key']:w for p in ('curves','original') for w in shots[p]['windows']}
    require(len(series)==47 and set(series)==set(truth)==set(drive)==set(old['keys']),'different reference set')
    keys=sorted((k for k in series if (base/k/'result.json').exists() and (key is None or key==k)),
                key=lambda k:(k!='curve-15',k))
    require(keys,'no completed windows')
    if (base/'index.json').exists() and key is None:
        manifest=read(base/'index.json')['records']
        require(len(keys)==47 and set(keys)==set(manifest),'incomplete capture')
        for k in keys:
            require(sha(base/k/'result.json')==manifest[k],k+' result hash')
    windows={}
    for k in keys:
        windows[k]=window(base,k,series[k],truth[k],drive[k])
        print(k,'end road F1',*[windows[k]['frames'][-1][s]['road']['edge_f1'] for s in STAGES],flush=True)
    common={k:set(old['groups'][k]['keys']) for k in ('all','original','curves','large_right')}
    common['other_curves']=common['curves']-common['large_right']
    groups={}
    for name,valid in common.items():
        subset=[k for k in keys if k in valid]
        if not subset:continue
        groups[name]={scope:summarize(windows,subset,span)
                      for scope,span in [('all',range(1,9)),('late',range(5,9)),('end',[8])]}
        groups[name]['series']=[summarize(windows,subset,[t]) for t in range(1,9)]
    files={str(p.relative_to(ROOT)):sha(p) for p in [*PIN,Path(__file__).resolve(),ROOT/'V4/region/landmarks.py']}
    return dict(arm=base.name,keys=keys,complete=len(keys)==47,groups=groups,windows=windows,
                sources=files,opencv=cv2.__version__,numpy=np.__version__,protocol=[
        'CPU. 448x256. Real target +0.1..0.8s. Cutoff anchor shared for first motion interval, not scored as output.',
        'Road proxy 120<=y<226, abs(x-223.5)<=125+0.75*(y-120). Background 24<=y<120,20<=x<428.',
        'Real car/bus/truck boxes expanded by 10px and excluded in every arm. Cutoff from same-camera wide crop.',
        'Edge F1: Gaussian 3x3 sigma .8, L2 Canny 24/56. Direction modulo 180 degrees, 1 of 6 bins tolerance, distance <=3px.',
        'Edge MAE is real-to-pred distance to nearest edge (any direction) capped at 12px. Empty prediction gives F1=0 if real edges exist.',
        'Reference = max 64 real corners per band and pair before LK cycle <=1px and unique 15x15 real patch NCC>=.75.',
        'Both real endpoints matched independently to corresponding predictions by NCC>=.70 within +/-12px and reverse error<=1px.',
        'Motion success = both position offsets and displacement error <=3px / all references. Unmatched = failure. No references = null.',
        'Conditional motion MAE uses only matched anchors. Common uses intersection within these three stages only. Offset order dx_before,dy_before,dx_after,dy_after.',
        'Counts pooled. trip_mean first pools each window then averages windows within trips and trips. Camera errors are frame means vs fused localization.',
        '2D proxies only. Texture, illumination, occlusion and missed detections confound geometry. No independent depth or 3D motion accuracy.'])


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('arm')
    cli.add_argument('--key')
    cli.add_argument('--check',action='store_true')
    args=cli.parse_args()
    require(re.fullmatch('[a-z0-9_]+',args.arm),'invalid arm')
    base=RUN/args.arm
    report=analyze(base,args.key)
    filename='geometry'+('-'+args.key if args.key else '')+'.json'
    path=base/filename
    body=json.dumps(report,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n'
    if args.check or path.exists():
        require(path.read_text()==body,'report differs '+str(path))
    else:
        with path.open('x') as f:f.write(body)
    print(path,sha(path))
    for scope in ('all','late','end'):
        for stage in STAGES:
            a=report['groups']['all'][scope][stage]['road']
            print(scope,stage,'road F1 / motion success / refs',a['edge_f1'],a['motion_success'],a['references'])


if __name__=='__main__':main()
