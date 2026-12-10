"""Independent, pre-cutoff image tracks. Never import the generator or predicted depth."""
from pathlib import Path
import argparse, hashlib, json, sys
from concurrent.futures import ThreadPoolExecutor
from collections import Counter

import numpy as np
from PIL import Image
from V2.atlas_factor.prepare import ROOT, NATIVE, K, decode, cv2, sha, read

SOURCE=ROOT/'runs/v2-atlas-factor-20261209'
OUT=ROOT/'runs/v2-atlas-memory-20261209/evidence'
KEYS=('n00','n03','n06','n09','n12','n15','f0','f1','p110','p244')
VAL={'f0':'left','f1':'right','p110':'right','p244':'left'}
OFFSET=np.array([190,52],np.float32)
SIZE=(828,360)
NEW_K=K.copy()
NEW_K[:2,2]+=OFFSET
M=NATIVE@np.linalg.inv(NEW_K)
BORDER=11
SIDE=np.arctan2(224.,K[0,0])
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
LK=dict(winSize=(19,19),maxLevel=3,criteria=(3,24,.015),minEigThreshold=.00015)
SCALES=(.62,.75,.88,1.,1.12,1.25,1.45)
G=np.arange(-6,7,dtype=np.float32)
XX,YY=np.meshgrid(G,G)


def gray(im):
    return cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)


def warp(frame):
    return cv2.warpPerspective(frame,M,SIZE,flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)


def in_image(p,shape):
    return np.isfinite(p).all(1)&(p.min(1)>=BORDER)&(p[:,0]<shape[1]-BORDER)&(p[:,1]<shape[0]-BORDER)


def visible(points):
    x=(points[:,0]-NEW_K[0,2])/K[0,0]
    y=(points[:,1]-NEW_K[1,2])/K[1,1]
    a=np.deg2rad(np.arange(1,61)[None,:]*.5)*np.sign(x[:,None])
    z=np.cos(a)+np.sin(a)*x[:,None]
    u=(np.cos(a)*x[:,None]-np.sin(a))/z*K[0,0]+K[0,2]
    v=y[:,None]/z*K[1,1]+K[1,2]
    return ((u>=0)&(u<=447)&(v>=0)&(v<=255)).any(1)


def sift(g):
    method=cv2.SIFT_create(contrastThreshold=.012,edgeThreshold=10)
    keys,desc=method.detectAndCompute(g,None)
    return np.array([k.pt for k in keys],np.float32).reshape(-1,2),desc


def bidirectional(a,b):
    if any(d is None or len(d)<2 for _,d in [a,b]):return np.empty((0,4),float)
    def good(x,y):
        return {m.queryIdx:m.trainIdx for m,n in cv2.BFMatcher(cv2.NORM_L2).knnMatch(x,y,k=2)
                if m.distance<.78*n.distance}
    reverse=good(b[1],a[1])
    return np.asarray([[*a[0][i],*b[0][j]] for i,j in good(a[1],b[1]).items()
                       if reverse.get(j)==i]).reshape(-1,4)


def init_points(g,features):
    corners=cv2.goodFeaturesToTrack(g,1800,.001,4.,blockSize=5)
    p=features[0] if corners is None else np.vstack([features[0],corners[:,0]])
    narrow=p[:,0]-OFFSET[0]
    p=p[in_image(p,g.shape)&visible(p)&((narrow<=-5.5)|(narrow>=452.5))]
    # Keep one representative of coincident SIFT orientations or corner detectors.
    sites=[]; close=np.zeros_like(g,dtype=np.uint8)
    for i,q in enumerate(p):
        x,y=np.rint(q).astype(int)
        if not close[y,x]:
            sites.append(i)
            cv2.circle(close,(x,y),4,1,-1)
    return np.ascontiguousarray(p[sites].astype('f'))


def tracks(frames,ids,initial):
    old=frames[int(ids[-1])]
    seq=initial.copy()
    which=np.arange(len(seq))
    worst=np.zeros(len(initial))
    output={}
    for i in range(int(ids[-1])-1,int(ids[0])-1,-1):
        if not len(seq):break
        now=frames[i]
        nxt,ok,e=cv2.calcOpticalFlowPyrLK(old,now,seq,None,**LK)
        prev,rev,f=cv2.calcOpticalFlowPyrLK(now,old,nxt,None,**LK)
        fb=np.linalg.norm(prev-seq,axis=1)
        keep=(ok[:,0]>0)&(rev[:,0]>0)&(fb<=.8)&(np.maximum(e[:,0],f[:,0])<=16)&in_image(nxt,now.shape)
        which=which[keep];seq=nxt[keep];old=now
        worst[which]=np.maximum(worst[which],fb[keep])
        if i in ids[:-1]:
            h=int(np.flatnonzero(ids==i)[0])
            point=seq-OFFSET
            valid=in_image(point,(256,448))
            output[h]=(which[valid],point[valid],worst[which[valid]])
    return output


def patch(g,pt,s=1.):
    return cv2.remap(g,XX*s+np.float32(pt[0]),YY*s+np.float32(pt[1]),cv2.INTER_LINEAR).astype('f')


def match(g,p,template):
    # Histogram-free normalized cross-correlation. Only real, complete target patches.
    x,y=np.rint(p).astype(int)
    x0,y0=max(0,x-22),max(0,y-22)
    roi=g[y0:y+23,x0:x+23].astype('f')
    score=cv2.matchTemplate(roi,template,cv2.TM_CCOEFF_NORMED)
    _,best,_,(px,py)=cv2.minMaxLoc(score)
    sep=float(np.hypot(px+x0+6-p[0],py+y0+6-p[1]))
    cv2.circle(score,(px,py),4,-1,-1)
    return best,sep,best-float(score.max())


def test_direct(a,b,p,q,is_sift):
    # Allow apparent scale change between historical time and cutoff.
    ref=patch(b,q)
    std=ref.std()
    if std<6:return None
    stack=np.stack([patch(a,p,s) for s in SCALES],axis=0)
    sig=stack.std((1,2))
    ncc=((stack-stack.mean((1,2),keepdims=True))*(ref-ref.mean())).mean((1,2))/(std*sig).clip(min=1e-6)
    ncc[sig<6]=-2
    j=int(ncc.argmax())
    if ncc[j]<.85:return None
    s=SCALES[j]
    if is_sift:return 1,float(ncc[j]),s
    direct=match(b,q,stack[j])
    opposite=match(a,p,patch(b,q,1/s))
    if min(direct[0],opposite[0])>=.92 and max(direct[1],opposite[1])<=1.5 and min(direct[2],opposite[2])>=.06:
        return 2,float(ncc[j]),s


def verify(anchor,old):
    a,initial,desc,history=anchor
    rows=[]
    for h,(indices,xy,fb) in sorted(history.items()):
        if not len(indices):continue
        b=gray(old[h])
        good=bidirectional(desc,sift(b))
        for i,q,worst in zip(indices,xy,fb):
            p=initial[i]
            spatial=((good[:,:2]-p)**2).sum(1)<=9
            by_sift=bool((((good[spatial,2:]-q)**2).sum(1)<=9).any())
            accepted=test_direct(a,b,p,q,by_sift)
            if not accepted:continue
            method,ncc,s=accepted
            u,v,_=M@np.r_[p,1.]
            rows.append(dict(id=int(i),h=h,u=u,v=v,x=q[0],y=q[1],method=method,ncc=ncc,
                             fb=worst,scale=s))
    freq=Counter(r['id'] for r in rows)
    return [r for r in rows if freq[r['id']]>=2],len(rows)


def split_rows(rows,src):
    sides=[VAL[src]] if src in VAL else ['left','right']
    return [r for r in rows if ('left' if r['u']<582 else 'right') in sides]


def arrays(rows):
    return {k:np.asarray([r[k] for r in rows],np.int32 if k in ('id','h','method') else np.float64)
            for k in ('id','u','v','h','x','y','method','ncc','fb','scale')}


def one(src,check):
    manifest=read(SOURCE/'inputs/manifest.json')
    record={r['key']:r for r in manifest['rows']}
    r=record[src]
    video=Path(manifest['raw_root'])/r['folder']/'video.hevc'
    inp=SOURCE/'inputs'/f'{src}.npz'; wide=SOURCE/'wide'/f'{src}.png'
    assert sha(video)==r['video_sha256'] and sha(inp)==r['input_sha256'] and sha(wide)==r['wide_sha256']
    with np.load(inp) as obs:
        ids=obs['ids']; rgb=obs['rgb']
        assert np.array_equal(obs['K'],K) and len(ids)==16 and np.diff(ids).min()>=1
    raw=decode(video,list(range(int(ids[0]),int(ids[-1])+1)))
    assert np.array_equal(raw[int(ids[-1])],np.asarray(Image.open(wide)))
    frames={}
    for i,im in raw.items():
        view=warp(im)
        if i in ids:
            assert np.array_equal(view[52:308,190:638],rgb[int(np.flatnonzero(ids==i)[0])])
        frames[i]=gray(view)
    del raw
    g=frames[int(ids[-1])]
    d=sift(g)
    pts=init_points(g,d)
    entries=tracks(frames,ids,pts)
    support=(g,pts,d,entries)
    confirmed,pre=verify(support,rgb[:15])
    # Fixed shifted-date control. Training sources never read validation sources.
    pool=KEYS[:6] if src not in VAL else KEYS[6:]
    other=pool[(pool.index(src)+1)%len(pool)]
    with np.load(SOURCE/'inputs'/f'{other}.npz') as wrong:
        mismatch,pre_neg=verify(support,wrong['rgb'][:15])
    rows=split_rows(confirmed,src)
    bad=split_rows(mismatch,src)
    data=arrays(rows)
    dest=OUT/f'{src}.npz'
    if not check:
        tmp=OUT/f'{src}.tmp.npz';np.savez(tmp,**data);tmp.replace(dest)
    with np.load(dest) as got:
        for k,v in data.items():np.testing.assert_array_equal(got[k],v)
    summary={}
    for side in ([VAL[src]] if src in VAL else ['left','right']):
        portion=[r for r in rows if (r['u']<582)==(side=='left')]
        nfalse=[r for r in bad if (r['u']<582)==(side=='left')]
        summary[side]=dict(points=len(set(z['id'] for z in portion)),matches=len(portion),
                       sift=sum(z['method']==1 for z in portion),templates=sum(z['method']==2 for z in portion),
                       negative_matches=len(nfalse),negative_points=len(set(z['id'] for z in nfalse)))
    result=dict(key=src,date=r['day'],route=r['route'],frame_ids=ids.tolist(),sha=sha(dest),
        video_sha=r['video_sha256'],wide_sha=r['wide_sha256'],inputs_sha=r['input_sha256'],
        opposite_date=record[other]['day'],negative_source=other,detected_both_sides=len(pts),
        tracked_observations_both_sides=sum(len(v[0]) for v in entries.values()),direct_before_repeat=pre,
        negative_before_repeat=pre_neg,sides=summary)
    print(src,summary,flush=True)
    return result


if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('--check',action='store_true')
    args=arg.parse_args()
    digest=(OUT/'PROTOCOL.sha256').read_text().split()[0]
    assert sha(OUT/'PROTOCOL.md')==digest
    with ThreadPoolExecutor(3) as pool:
        sources=list(pool.map(lambda k:one(k,args.check),KEYS))
    meta=dict(sources=sources,protocol=digest,script=sha(Path(__file__)),opencv=cv2.__version__,
              numpy=np.__version__,source_manifest=sha(SOURCE/'inputs/manifest.json'),
              units='u,v native pixel centres. h zero-based history index 0..14. x,y cropped pixel centres. id inside source.',
              method={'1':'mutual SIFT + LK + direct NCC','2':'mutual template + LK + direct NCC'})
    m=OUT/'manifest.json'
    if args.check:assert read(m)==meta
    else:m.write_text(json.dumps(meta,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
