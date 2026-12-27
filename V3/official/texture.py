"""Offline diagnostics only. Never import into rendering or model selection code.

python3 -B -m V3.official.texture retake
python3 -B -m V3.official.texture retake --check
Controls: control = real target, copy = unchanged source, sketch = raw V3 draft.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from .source import ANCHOR, OUT as OBS, K, cv2, overlap, read, sha, store

RUN = OBS.parent
KEYS = read(ANCHOR/'metrics.json')['groups']['large']['keys']
W, H = 448, 256
DEG = np.rad2deg(np.arctan2(K[0,2],K[0,0])) / K[0,2]
Y, X = np.indices((H,W))
THETA = np.deg2rad((X-K[0,2])*DEG)
CYL = ((K[0,2]+K[0,0]*np.tan(THETA)).astype('f'),
       (K[1,2]+(Y-K[1,2])/np.cos(THETA)).astype('f'))
SHIFTS = np.arange(-int(14/DEG),int(14/DEG)+1)
SHIFTED = ('retake','high','control','copy')


def cylindrical(img):
    return cv2.remap(cv2.cvtColor(img,cv2.COLOR_RGB2GRAY), *CYL, cv2.INTER_LINEAR)[10:-10]


def evidence(g):
    # Bandpass, then local contrast normalization to reduce dominance by single bright objects.
    x = g.astype('f')
    x -= cv2.GaussianBlur(x,(0,0),3.5)
    x /= np.sqrt(16.0+cv2.GaussianBlur(x*x,(0,0),6.0))
    return np.fft.rfft(x,n=2*W), np.r_[0.,np.cumsum(np.sum(x*x,axis=0),dtype=float)]


def coarse(a,b):
    fa,ea = evidence(a)
    fb,eb = evidence(b)
    corr = np.fft.irfft((fa*np.conj(fb)).sum(0),n=2*W)[SHIFTS]
    r = np.maximum(0,SHIFTS)
    l = np.maximum(0,-SHIFTS)
    scores = corr/np.sqrt(np.maximum(1,(ea[W-l]-ea[r])*(eb[W-r]-eb[l])))
    i = np.argmax(scores)
    return int(SHIFTS[i]), float(scores[i])


def track(a,b):
    """Blind yaw from same-instant RGB only. No requested direction or angle as input."""
    d,score = coarse(a,b)
    row = dict(coarse_deg=d*DEG,coarse_ncc=score,corners=0,fb=0,texture=0,inliers=0,
               span_px=0.,valid=False,yaw_deg=None,vertical_median_abs_px=None,yaw_mad_deg=None)
    p = cv2.goodFeaturesToTrack(a,450,.004,7,blockSize=5)
    if p is None:
        return row
    row['corners'] = len(p)
    shift = np.array([d,0],dtype='f')
    opts = dict(winSize=(23,23),maxLevel=2,minEigThreshold=2e-5,flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    q,ok,_ = cv2.calcOpticalFlowPyrLK(a,b,p,p-shift,**opts)
    back,rev,_ = cv2.calcOpticalFlowPyrLK(b,a,q,q+shift,**opts)
    good = ((ok>0)&(rev>0)&(np.linalg.norm(p-back,axis=2)<=1.) &
            (np.minimum(p,q)>=13).all(-1)&(np.maximum(p,q)<[W-13,len(a)-13]).all(-1))
    row['fb'] = int(good.sum())
    keep = []
    for x,y in zip(p[good],q[good]):
        u = cv2.getRectSubPix(a,(13,13),tuple(x)).astype('f')
        v = cv2.getRectSubPix(b,(13,13),tuple(y)).astype('f')
        u -= u.mean()
        v -= v.mean()
        uu,vv = (u*u).mean(),(v*v).mean()
        if min(uu,vv)>=2.25 and (u*v).mean()>=.55*np.sqrt(uu*vv):
            keep.append((x[0]-y[0], x[1]-y[1], x[0]))
    row['texture'] = len(keep)
    if not keep:
        return row
    dx,dy,x = np.array(keep,dtype=float).T
    agree = (np.abs(dx-np.median(dx))*DEG<=.85)&(np.abs(dy)<=10)
    n = int(agree.sum())
    width = float(np.ptp(x[agree])) if n else 0.
    row.update(inliers=n,span_px=width)
    if n>=12 and width>=112 and 2*n>=len(keep):
        degrees = float(np.median(dx[agree])*DEG)
        row.update(valid=True,yaw_deg=degrees,vertical_median_abs_px=float(np.median(abs(dy[agree]))),
                   yaw_mad_deg=float(np.median(abs(dx[agree]*DEG-degrees))))
    return row


def render(arm,key,rec,anchor,observed):
    if arm in ('control','copy'):
        return observed('real' if arm=='control' else 'retake'), {}
    if arm in ('sketch','condition','anchor'):
        folder = ANCHOR/key
        file = dict(sketch='draft',condition='condition',anchor='rgb')[arm]
        digest = (anchor['trace']['condition_rgb_sha'] if file=='condition' else anchor[file+'_sha256'])
    else:
        folder = RUN/arm/key
        meta = read(folder/'result.json')
        assert meta['key']==key and meta['route']==rec['route']
        if arm in ('real','retake','high'):
            assert meta['noncausal'] and meta['cutoff']==rec['cutoff']
            assert meta['source_rgb_sha256']==rec['rgb_sha256'][arm]
        file,digest = 'rgb',meta['rgb_sha256']
    result = np.load(folder/(file+'.npy'),allow_pickle=False)
    assert hashlib.sha256(result.tobytes()).hexdigest()==digest
    return result, dict(result_json_sha256=sha(folder/'result.json'),rgb_sha256=digest)


def gradients(rgb):
    return np.stack(np.gradient(rgb.astype(float).mean(-1),axis=(-2,-1)),-1)


def measure(key,arm):
    base = OBS/key
    rec = read(base/'record.json')
    anchor = read(ANCHOR/key/'result.json')
    assert anchor['route']==rec['route'] and rec['key']==key
    assert sha(ANCHOR/key/'masks.npz')==anchor['masks_sha256']

    def observed(name):
        path = base/(name+'.npy')
        assert sha(path)==rec['file_sha256'][path.name]
        return np.load(path,allow_pickle=False)

    ref = observed('real')
    pred, provenance = render(arm,key,rec,anchor,observed)
    assert pred.shape==ref.shape==(9,H,W,3) and pred.dtype==ref.dtype==np.uint8
    yaw = observed('yaw')
    with np.load(ANCHOR/key/'masks.npz',allow_pickle=False) as m:
        outside,void = m['outside'],m['void']
    masks = dict(central=~outside,recoverable=outside&~void,void=void,outside=outside)
    if arm in SHIFTED:
        src = observed('high' if arm=='high' else 'retake')
        if arm=='high':
            src = np.stack([cv2.resize(x,(W,H),interpolation=cv2.INTER_AREA) for x in src])
        seen = np.stack([overlap(deg) for deg in yaw[1:]])
        assert seen.sum((1,2)).tolist()==rec['overlap_pixels'][1:]
        masks.update(overlap=seen,disoccluded=~seen)
    gr, gp = gradients(ref[1:]),gradients(pred[1:])
    rgb_err = np.abs(pred[1:].astype(float)-ref[1:]).mean(-1)
    field = dict(rgb_mae=rgb_err,grad_mae=np.abs(gr-gp).mean(-1),
                 ref_grad=np.hypot(*gr.transpose(3,0,1,2)),out_grad=np.hypot(*gp.transpose(3,0,1,2)))
    parts = {}
    for label,section in [('all',slice(None)),('late',slice(4,None)),('end',slice(7,None))]:
        parts[label] = {}
        for name,mask in masks.items():
            use = mask[section]
            if not use.any():
                continue
            stats = {n:float(z[section][use].mean()) for n,z in field.items()}
            parts[label][name] = dict(stats,pixels=int(use.sum()),area=float(use.mean()),
                                      gradient_ratio=stats['out_grad']/max(1e-10,stats['ref_grad']))
    rows = []
    if arm in SHIFTED or arm=='real':
        for i in range(1,9):
            b = cylindrical(pred[i])
            pairs = [('target',ref[i],0.)]
            if arm in SHIFTED:
                pairs.append(('source',src[i],float(-yaw[i])))
            for name,a,expected in pairs:
                fit = track(cylindrical(a),b)
                diff = fit['yaw_deg']-expected if fit['valid'] else None
                rows.append(dict(t=i,frame=rec['frames'][i],from_image=name,expected_deg=expected,**fit,
                          error_deg=diff,error_px=None if diff is None else diff/DEG))
    return dict(route=rec['route'],cutoff=rec['cutoff'],record_sha256=sha(base/'record.json'),
                masks_sha256=anchor['masks_sha256'],**provenance,parts=parts,alignment=rows)


def mean(items):
    items = list(items)
    return float(np.mean(items)) if items else None


def aggregate(clips):
    regions = {}
    for label in ('all','late','end'):
        buckets = [c['parts'][label] for c in clips]
        regions[label] = {}
        for name in sorted(set().union(*buckets)):
            obs = [b[name] for b in buckets if name in b]
            regions[label][name] = dict(windows=len(obs),**{n:mean(r[n] for r in obs) for n in obs[0]})
    fits = {}
    for name in ('source','target'):
        rows = [r for c in clips for r in c['alignment'] if r['from_image']==name]
        if not rows:
            continue
        fits[name] = {}
        for t in range(9):
            frames = [r for r in rows if not t or r['t']==t]
            ok = [r for r in frames if r['valid']]
            fits[name][str(t) if t else 'all'] = dict(
                frames=len(frames),valid=len(ok),points=sum(r['inliers'] for r in ok),
                min_points=min((r['inliers'] for r in ok),default=None),
                yaw_abs_deg=mean(abs(r['yaw_deg']) for r in ok),
                requested_abs_deg=mean(abs(r['expected_deg']) for r in ok),
                mae_deg=mean(abs(r['error_deg']) for r in ok),
                mae_px=mean(abs(r['error_px']) for r in ok),
                vertical_median_abs_px=mean(r['vertical_median_abs_px'] for r in ok),
                same_direction=sum(r['yaw_deg']*r['expected_deg']>0 for r in ok) if name=='source' else None)
    return dict(windows=len(clips),regions=regions,alignment=fits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm')
    parser.add_argument('--check',action='store_true')
    arg = parser.parse_args()
    arm = arg.arm
    assert re.fullmatch('[A-Za-z0-9_-]+',arm)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    clips = {k:measure(k,arm) for k in KEYS}
    routes = sorted({c['route'] for c in clips.values()})
    summary = aggregate(list(clips.values()))
    by_route = {r:aggregate([c for c in clips.values() if c['route']==r]) for r in routes}
    if arm=='control':
        top = summary['alignment']['source']['all']
        assert top['valid']>=50 and top['mae_deg']<.05, top
    if arm=='copy':
        top = summary['alignment']['source']['all']
        assert top['valid']>=50 and top['yaw_abs_deg']<.05, top
    doc = dict(arm=arm,script_sha256=sha(Path(__file__)),opencv=cv2.__version__,numpy=np.__version__,
               degrees_per_cylindrical_pixel=DEG,scope='7 large turns; 8 targets only, late=5..8, end=8. Equal window weight for region statistics, equal valid-frame weight for yaw. RGB levels 0..255. Gradients of channel means per pixel. Gradient ratio = mean magnitude output / reference. Angular error is signed output minus requested. Derived same-center source diagnostic only. Not a forecast or independent pose label.',
               summary=summary,by_route=by_route,clips=clips)
    digest = store(RUN/'texture'/(arm+'.json'),doc,arg.check)
    print(arm,digest,flush=True)
    print(json.dumps({k:[v['all'],v['8']] for k,v in summary['alignment'].items()}))
    print(json.dumps({k:[round(v[x],4) for x in ('rgb_mae','grad_mae','gradient_ratio')]
                      for k,v in summary['regions']['late'].items()}))


if __name__=='__main__':
    main()
