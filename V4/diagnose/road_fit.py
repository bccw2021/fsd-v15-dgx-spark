"""Causal road-plane prior for V4.1-A, CPU only.

python3 -B -m V4.diagnose.road_fit
python3 -B -m V4.diagnose.road_fit --check

H maps wide cutoff pixel centres to the previous observed frame in *wide*
coordinates. The fitter sees only those two frames and the cutoff car boxes.
All four frames are hashed to check the identity of the existing input packet.
Processor time excludes file access and the archived detector measurement.
"""
import argparse
import hashlib
import json
from time import perf_counter

import numpy as np

from .history_flow import ROOT, RUN, WIDE, INDEX_SHA, sha, digest, cv2

BOXES = ROOT/'runs/v3-memory-20261213/vehicles'
BOX_SET_SHA = '6c2de8e6e82f3ab484947ae58ae878b3211a3e4363769eac68c912a1e3660a67'
LK = dict(winSize=(21,21), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS,30,.01))


def masks(boxes):
    y,x = np.ogrid[:256,:832]
    valid = np.uint8((y>=115)&(y<221)&(abs(x-415.5)<170+1.6*(y-120)))
    protected = np.zeros_like(valid)
    for box in boxes:
        # As in the first road probe, omit an extra 7 px around rounded detections.
        a,b,c,d = np.rint(box[:4]).astype(int)
        valid[max(0,b-7):d+8,max(0,a-7):c+8] = 0
        # Protect the half-open native box plus 8 px. Fade across the next 8 px.
        a,b = np.floor(box[:2]).astype(int)
        c,d = np.ceil(box[2:4]).astype(int)
        protected[max(0,b-8):d+8,max(0,a-8):c+8] = 1
    if protected.any():
        distance = cv2.distanceTransform(1-protected,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        s = np.clip(1-distance/8.,0.,1.)
        car = s*s*(3-2*s)
    else:
        car = np.zeros_like(protected,dtype=np.float32)
    return valid,np.ascontiguousarray(car[:,192:640],dtype=np.float32)


def fit(pair,boxes):
    if pair.shape!=(2,256,832,3) or pair.dtype!=np.uint8:
        raise ValueError('expected two observed wide RGB frames')
    start = perf_counter()
    previous,current = (cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in pair)
    support,car = masks(boxes)
    pts = cv2.goodFeaturesToTrack(current,400,.006,5,mask=support)
    n = inliers = 0
    matrix = None
    if pts is not None and len(pts)>=10:
        past,ok,_ = cv2.calcOpticalFlowPyrLK(current,previous,pts,None,**LK)
        back,ok2,_ = cv2.calcOpticalFlowPyrLK(previous,current,past,None,**LK)
        good = (ok[:,0]==1)&(ok2[:,0]==1)&(np.linalg.norm(back-pts,axis=2)[:,0]<=1.)
        n = int(good.sum())
        if n>=10:
            matrix,accepted = cv2.findHomography(pts[good],past[good],cv2.RANSAC,2.)
            if matrix is not None:
                inliers = int(accepted.sum())
    enabled = bool(inliers>=12 and inliers>=.6*n and np.isfinite(matrix).all()
                   and np.linalg.matrix_rank(matrix)==3)
    H = matrix if enabled else np.eye(3,dtype=np.float64)
    return dict(H=H,enabled=enabled,n=n,inliers=inliers,car=car,
                candidates=0 if pts is None else len(pts),seconds=perf_counter()-start)


def record(row,packet):
    key = row['key']
    path = WIDE/(key+'.npz')
    if sha(path)!=row['sha256']:
        raise ValueError('wide archive mismatch '+key)
    with np.load(path,allow_pickle=False) as z:
        rgb,ids,times = z['rgb'],z['ids'],z['times']
    box = json.loads(packet)
    if not (rgb.shape==(4,256,832,3) and rgb.dtype==np.uint8 and digest(rgb)==row['rgb_sha256']
            and ids.tolist()==row['ids'] and times.tolist()==row['times']
            and ids[-1]==row['anchor']==box['frame'] and np.all(np.diff(ids)==2)
            and np.allclose(np.diff(times),.1,atol=.01) and box['time_s']==times[-1]
            and box['key']==key and box['cutoff_only'] and box['array']=='rgb[-1]'
            and box['shape']==[256,832,3] and box['packet']==str(path.relative_to(ROOT))
            and box['digest']==digest(rgb[-1]) and 0<float(box['seconds'])<np.inf):
        raise ValueError('cutoff identity mismatch '+key)
    out = fit(rgb[-2:],box['boxes'])
    out.update(key=key,ids=ids[-2:],times=times[-2:],history_ids=ids,history_times=times,
               rgb_sha256=row['rgb_sha256'],wide_sha256=box['digest'],source_sha256=row['sha256'],
               detector_seconds=box['seconds'],detector_sha256=box['model']['sha256'],
               box_sha256=hashlib.sha256(packet).hexdigest(),index_sha256=INDEX_SHA,
               H_sha256=digest(out['H']),car_sha256=digest(out['car']),opencv=cv2.__version__)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true',help='recompute without writing')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cv2.setRNGSeed(17)
    index = WIDE/'index.json'
    if sha(index)!=INDEX_SHA:
        raise ValueError('unrecognized wide input list')
    rows = [r for r in json.loads(index.read_text()) if r['split']=='replay']
    packets = {r['key']:(BOXES/('cutoff-'+r['key']+'.json')).read_bytes() for r in rows}
    combined = hashlib.sha256(b''.join(packets[k] for k in sorted(packets))).hexdigest()
    if len(packets)!=47 or len(rows)!=47 or combined!=BOX_SET_SHA:
        raise ValueError('cutoff detection set changed')
    dest = RUN/'road_inputs'
    if not args.check:
        dest.mkdir(exist_ok=True)
    run = []
    for row in sorted(rows,key=lambda r:r['key']!='curve-15'):
        k = row['key']
        path = dest/(k+'.npz')
        out = record(row,packets[k])
        if not args.check and not path.exists():
            with path.open('xb') as file:
                np.savez(file,**out)
        with np.load(path,allow_pickle=False) as z:
            if set(z.files)!=set(out):
                raise ValueError('incomplete prior '+k)
            for field,v in out.items():
                if field!='seconds' and not np.array_equal(z[field],v):
                    raise ValueError('changed prior '+k+' '+field)
            if not (0<float(z['seconds'])<np.inf and 0<=z['car'].min()<=z['car'].max()<=1):
                raise ValueError('invalid timing or mask '+k)
            run.append((k.startswith('curve-'),out['enabled'],float(z['seconds']),float(z['detector_seconds'])))
        print(k,out['enabled'],out['inliers'],'/',out['n'])
    for is_curve in (False,True):
        subset = [r for r in run if r[0]==is_curve]
        print('curve' if is_curve else 'original',sum(r[1] for r in subset),'/',len(subset))
    print('CPU fit and historical detector seconds, p50/p95',np.percentile(np.asarray(run)[:,2:],[50,95],axis=0))


if __name__=='__main__':
    main()
