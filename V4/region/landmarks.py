"""Background correspondence diagnostic separate from training and acceptance.

python3 -B -m V4.region.landmarks --references
python3 -B -m V4.region.landmarks --wait 3600
python3 -B -m V4.region.landmarks --check
"""
from __future__ import annotations

import argparse
from collections import Counter
import math
from pathlib import Path
from statistics import mean
import time

from .score import (ALL, OLD, PIN, ROOT, RUN, SCRIPT as SCORER, REFERENCE, TRIAL,
                    JOINT, digest, np, pixels, read, require, sha, write)
from V4.score import TRUTH, pause
from V2.atlas_factor.prepare import cv2, K


PLAN = Path(__file__).with_name('LANDMARKS.md')
REFS = RUN/'landmark-references.json'
INPUTS = {PLAN:'508d472e430eaa1d948e233888c387de352997d41c82956c4641d6a434b32cc1',
          TRUTH:PIN[TRUTH], JOINT/'score.json':'bf834dd1199d23114af6eb58a2915897a007357b03e7653d819b554a880113d8',
          OLD/'anchor/score47.json':PIN[OLD/'anchor/score47.json']}
R, W = 7, 12
AX = np.arange(-W,W+1)
GAP = (AX[:,None]**2 + AX**2)>9
FLOW = dict(winSize=(21,21),maxLevel=3,flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))


def gray(video):
    return [cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY) for frame in video]


def background(boxes):
    mask = np.zeros((256,448),np.uint8)
    mask[20:200,20:428] = 255
    for box in boxes:
        x0,y0,x1,y1 = np.rint(box['xyxy']).astype(int)
        mask[max(y0-8,0):y1+9,max(x0-8,0):x1+9] = 0
    return mask


def block(img,x,y,r=R):
    return img[y-r:y+r+1,x-r:x+r+1]


def correlation(template,target):
    return cv2.matchTemplate(target,template,cv2.TM_CCOEFF_NORMED)


def unique_real(img,x,y):
    scores = correlation(block(img,x,y),block(img,x,y,W+R))
    return scores[GAP].max()<=.94


def candidates(prev,now,pmask,nmask,degrees):
    """Select common reference points only from adjacent *recorded* frames."""
    seen = cv2.goodFeaturesToTrack(now,180,.015,10,mask=nmask)
    n = len(seen) if seen is not None else 0
    counts = Counter(candidates=n)
    if n==0: return [],counts
    # Map target rays into the previous camera, positive yaw to the right.
    angle = math.radians(degrees)
    c,s = math.cos(angle),math.sin(angle)
    h = K@np.array([[c,0,s],[0,1,0],[-s,0,c]])@np.linalg.inv(K)
    initial = cv2.perspectiveTransform(seen,h)
    past,valid,_ = cv2.calcOpticalFlowPyrLK(now,prev,seen,initial.copy(),**FLOW)
    again,back,_ = cv2.calcOpticalFlowPyrLK(prev,now,past,seen.copy(),**FLOW)
    use = (valid[:,0]==1)&(back[:,0]==1)&(np.linalg.norm(again-seen,axis=2)[:,0]<=1)
    aligned = np.linalg.norm(past-initial,axis=2)[:,0]<=6
    counts['reject_flow'] = int((~use).sum())
    counts['reject_rotation'] = int((use&~aligned).sum())
    points = []
    for i in np.flatnonzero(use&aligned):
        x,y,u,v = [int(z) for z in np.rint([*past[i,0],*seen[i,0]])]
        if not (0<=x<448 and 0<=y<256 and pmask[y,x] and nmask[v,u]):
            counts['reject_margin_or_vehicle'] += 1
            continue
        a,b = block(prev,x,y),block(now,u,v)
        if a.std()<4 or b.std()<4:
            counts['reject_contrast'] += 1
            continue
        if correlation(a,b)[0,0]<.75:
            counts['reject_similarity'] += 1
            continue
        if not unique_real(prev,x,y) or not unique_real(now,u,v):
            counts['reject_ambiguity'] += 1
            continue
        points.append([x,y,u,v])
    counts['references'] = len(points)
    require(sum(counts.values())==2*n,'reference accounting')
    return points,counts


def references():
    base = read(OLD/'anchor/score47.json')
    records = read(JOINT/'score.json')
    refs = {w['key']:w for name in ('original','curves') for w in records[name]['windows']}
    truth = read(TRUTH)['windows']
    require(set(refs)==set(base['keys'])==set(truth) and len(refs)==47,'reference window set')
    windows = {}
    for row in base['windows']:
        key = row['key']
        boxes, rec = truth[key],refs[key]
        clip = pixels(JOINT/'truth'/(key+'.npy'))
        require(digest(clip)==rec['truth_sha256']==boxes['digest']==row['truth_sha256']
                and rec['route']==boxes['route']==row['route'] and rec['cutoff']==row['cutoff']
                and rec['raw_frame_indices']==[rec['cutoff']+2*i for i in range(9)],key+' cutoff')
        masks = REFERENCE/key/'masks.npz'
        require(sha(masks)==row['mask_sha256'],'changed support')
        with np.load(masks) as f: outside=f['outside']
        grays = gray(clip)
        valid = [None]+[background(q) for q in boxes['frames']]
        yaw = rec['recorded']['yaw_right_deg']
        spans = []
        for t in range(5,9):
            coords,counts = candidates(grays[t-1],grays[t],valid[t-1],valid[t],yaw[t-1]-yaw[t-2])
            spans.append(dict(t_ds=t,raw_ids=rec['raw_frame_indices'][t-1:t+1],counts=dict(counts),
                              xyxy=coords,outside=[bool(outside[t-1,v,u]) for x,y,u,v in coords]))
        windows[key]=dict(route=row['route'],truth_sha256=row['truth_sha256'],frames=spans)
    return dict(windows=windows,sources={str(f.relative_to(ROOT)):sha(f) for f in
                (*INPUTS,Path(__file__).resolve(),ROOT/'V2/atlas_factor/prepare.py')},
                calibration=K.tolist(),numpy=np.__version__,opencv=cv2.__version__)


def match(truth,pred,x,y):
    # 15x15 real patch in a 39x39 predicted neighborhood centered at truth.
    scores = correlation(block(truth,x,y),block(pred,x,y,R+W))
    _,best,_,(i,j) = cv2.minMaxLoc(scores)
    if best<.70:return None
    mask = ((AX+W-i)[None,:]**2+(AX+W-j)[:,None]**2)>9
    if best-float(scores[mask].max())<.04:return None
    dx,dy = i-W,j-W
    q = block(pred,x+dx,y+dy)
    if q.std()<3:return None
    # Recenter reverse search on the prediction, clipping safely at image edges.
    left,top=max(0,x+dx-R-W),max(0,y+dy-R-W)
    field = truth[top:y+dy+W+R+1,left:x+dx+W+R+1]
    _,_,_,(xx,yy) = cv2.minMaxLoc(correlation(q,field))
    if math.hypot(left+R+xx-x,top+R+yy-y)>1:return None
    return [dx,dy]


def measure(real,pred,spans):
    hits=[]
    for span in spans:
        t=span['t_ds']
        for x,y,u,v in span['xyxy']:
            a=match(real[t-1],pred[t-1],x,y)
            b=match(real[t],pred[t],u,v)
            hits.append(a+b if a is not None and b is not None else None)
    return hits


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--references',action='store_true',help='Freeze real points before reading forecasts')
    parser.add_argument('--wait',type=int,default=0)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    for f,h in INPUTS.items():require(sha(f)==h,'changed landmark reference '+str(f))
    cv2.setNumThreads(1)
    cv2.setRNGSeed(17)
    refs=references()
    write(REFS,refs,args.check)
    if not args.references:
        deadline=time.monotonic()+args.wait
        while not (RUN/'verdict.json').exists():pause(deadline,'wait for the official V4 comparison')
        report(refs,args.check)


def ratio(a,b):
    return a/b if b else None


def mean_or_none(values):
    return mean(values) if values else None


def success(m):
    return m is not None and math.hypot(*m[:2])<=3 and math.hypot(*m[2:])<=3


def errors(points):
    return dict(count=len(points),
                target_error_px=mean_or_none([math.hypot(*p[2:]) for p in points]),
                motion_error_px=mean_or_none([math.hypot(p[2]-p[0],p[3]-p[1]) for p in points]))


def summary(data,keys,outsiders=False):
    eligible = {}
    for key in keys:
        item = data[key]
        eligible[key]=[i for i,is_outside in enumerate(item['outside']) if not outsiders or is_outside]
    valid = [k for k,v in eligible.items() if v]
    pairlist = [(k,i) for k in keys for i in eligible[k]]
    matched = lambda k,a,i: data[k]['offsets'][a][i]
    common = [(k,i) for k,i in pairlist if all(matched(k,a,i) is not None for a in ALL)]
    routes = sorted(set(data[k]['route'] for k in valid))
    denom = len(pairlist)
    by_arm = {}
    for arm in ALL:
        points = [matched(k,arm,i) for k,i in pairlist if matched(k,arm,i) is not None]
        same = [matched(k,arm,i) for k,i in common]
        recorded = [k for k in valid if any(matched(k,arm,i) is not None for i in eligible[k])]
        totals = sum(success(p) for p in points)
        per_window = {k:mean([int(success(matched(k,arm,i))) for i in eligible[k]]) for k in valid}
        per_route = {r:mean([per_window[k] for k in valid if data[k]['route']==r]) for r in routes}
        by_arm[arm] = dict(matched=len(points), match_rate=ratio(len(points),denom),
            hits=totals,success_rate=ratio(totals,denom),windows_with_matches=len(recorded),
            routes_with_matches=len(set(data[k]['route'] for k in recorded)),
            match_errors=errors(points), common_errors=errors(same),
            route_mean_success_rate=mean_or_none(list(per_route.values())),
            success_by_route=per_route,success_by_window=per_window)
    return dict(windows=len(keys),routes=len(set(data[k]['route'] for k in keys)),references=denom,
                reference_windows=len(valid),reference_routes=len(routes),windows_without_reference=[k for k in keys if k not in valid],
                common=len(common),common_windows=len(set(k for k,i in common)),
                common_routes=len(set(data[k]['route'] for k,i in common)),by_arm=by_arm)


def report(refs,check):
    v=read(RUN/'verdict.json')
    paths = {a:(RUN if a==TRIAL else OLD)/a/'score47.json' for a in ALL}
    require(all(v['sha256'][str(p.relative_to(ROOT))]==sha(p) for p in (*paths.values(),SCORER)),
            'changed forecast scores')
    baseline=read(paths['anchor'])
    records={a:{w['key']:w for w in read(p)['windows']} for a,p in paths.items()}
    data={}
    for key,ref in refs['windows'].items():
        raw=pixels(JOINT/'truth'/(key+'.npy'))
        require(digest(raw)==ref['truth_sha256'],key+' recorded image mismatch')
        real=gray(raw)
        spans=ref['frames']
        outside=[flag for f in spans for flag in f['outside']]
        identity=measure(real,real,spans)
        require(all(m==[0,0,0,0] for m in identity) and len(identity)==len(outside),
                key+' identity calibration failed')
        offsets={}
        for arm in ALL:
            row=records[arm][key]
            folder=REFERENCE if arm=='anchor' else paths[arm].parent
            clip=pixels(folder/key/'rgb.npy')
            require(digest(clip)==row['rgb_sha256'] and ref['truth_sha256']==row['truth_sha256']
                    and row['route']==ref['route'],key+' prediction mismatch')
            offsets[arm]=measure(real,gray(clip),spans)
            require(len(offsets[arm])==len(outside),key+' incomplete point diagnostics')
        data[key]=dict(route=ref['route'],outside=outside,offsets=offsets)
    groups={}
    for scope,g in baseline['groups'].items():
        keys=g['keys']
        counts=Counter()
        for k in keys:
            for frame in refs['windows'][k]['frames']:counts.update(frame['counts'])
        cohort=summary(data,keys)
        require(cohort['references']==counts['references'],'landmark count mismatch '+scope)
        groups[scope]=dict(selection=dict(counts),all_points=cohort,wide_outside=summary(data,keys,True))
        print(scope,cohort['references'],'real pairs, common',cohort['common'], 'hits',
              {a:c['hits'] for a,c in cohort['by_arm'].items()},flush=True)
    hashes={str(p.relative_to(ROOT)):sha(p) for p in (REFS, PLAN, Path(__file__).resolve(),SCORER,
                                                      RUN/'verdict.json',*paths.values())}
    out=dict(groups=groups,windows=data,sha256=hashes,identity_control='all recorded self-matches exactly zero',
        notes='Additional diagnostics, never used to accept or select a model. Adjacent t-1 and t targets, '
              't=+0.5 to +0.8 s. Offsets in integer pixels [dx_prev,dy_prev,dx_now,dy_now] or null '
              'for an unmatched pair. Pooled rates divide by ALL filtered real point pairs, '
              'including unmatched references. Common errors only for pairs matched in all five versions. '
              'Approximate background features, not manual ground truth. Limited texture and motion range, '
              'repeated observations possible. Outside = V3 mask at the current endpoint only.')
    write(RUN/'landmarks.json',out,check)


if __name__=='__main__':
    main()
