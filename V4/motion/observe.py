"""Measured cutoff-to-past image motion only. No camera prediction, scores or truth files here."""
from pathlib import Path
from time import perf_counter
import json
import numpy as np
from V4.diagnose.history_flow import WIDE, INDEX_SHA, ROOT, digest, sha, cv2
from V4.diagnose.road_fit import BOXES, BOX_SET_SHA

DEST=ROOT/'runs/v41b-motion-20261228/observations'
LK=dict(winSize=(15,15),maxLevel=3,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,30,.01))


def scale_fit(x,y):
    """Robust apparent scale from separated feature pairs in one box."""
    if len(x)<4:return 1.
    i,j=np.triu_indices(len(x),1)
    base=np.linalg.norm(x[i]-x[j],axis=1)
    keep=base>=max(5.,.4*base.max())
    if keep.sum()<4:return 1.
    ratio=np.linalg.norm(y[i]-y[j],axis=1)[keep]/base[keep]
    return float(np.clip(np.median(ratio),.88,1.12))


def observations(images,boxes):
    assert images.shape==(4,256,832,3) and images.dtype==np.uint8
    start=perf_counter()
    gray=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in images]
    p=cv2.goodFeaturesToTrack(gray[-1],1200,.002,4,blockSize=5)
    n=0 if p is None else len(p)
    keep=np.ones(n,bool)
    samples=[]
    if n:
        for past in gray[:-1]:
            q,ok,_=cv2.calcOpticalFlowPyrLK(gray[-1],past,p,None,**LK)
            back,ok2,_=cv2.calcOpticalFlowPyrLK(past,gray[-1],q,None,**LK)
            keep &= (ok.ravel()==1)&(ok2.ravel()==1)&(np.linalg.norm(back-p,axis=2).ravel()<.8)
            samples.append(q[:,0])
    orig=p[keep,0] if n else np.empty((0,2))
    history=np.array(samples)[:,keep,:] if n else np.empty((3,0,2))
    x,y=orig.T
    sky=(x>=272)&(x<562)&(y<85)
    objects=[]
    for l,t,r,b,score in boxes:
        sky &= ~((x>l-2)&(x<r+2)&(y>t-2)&(y<b+2))
        car=(x>=l)&(x<r)&(y>=t)&(y<b)
        tracks=history[:,car]
        delta=tracks-orig[car][None]
        flow=np.median(delta,axis=1) if car.any() else np.zeros((3,2))
        scatter=np.median(np.linalg.norm(delta-flow[:,None],axis=2),axis=1) if car.any() else np.zeros(3)
        objects.append(dict(box=[l-192,t,r-192,b],score=score,count=int(car.sum()),
                            flow=flow.tolist(),spread=scatter.tolist(),
                            scale=[scale_fit(orig[car],z) for z in tracks]))
    bg=history[:,sky]-orig[None,sky]
    shift=np.median(bg,axis=1) if sky.any() else np.zeros((3,2))
    mad=np.median(abs(bg-shift[:,None]),axis=1) if sky.any() else np.zeros((3,2))
    return dict(background=shift.tolist(),scatter=mad.tolist(),sky_count=int(sky.sum()),
                tracked=int(keep.sum()),proposed=n,objects=objects,seconds=perf_counter()-start)


def main():
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    assert sha(WIDE/'index.json')==INDEX_SHA
    rows=[r for r in json.loads((WIDE/'index.json').read_text()) if r['split']=='replay']
    assert len(rows)==47
    packets={r['key']:(BOXES/('cutoff-'+r['key']+'.json')).read_bytes() for r in rows}
    import hashlib
    assert hashlib.sha256(b''.join(packets[k] for k in sorted(packets))).hexdigest()==BOX_SET_SHA
    DEST.mkdir(exist_ok=True,parents=True)
    for row in sorted(rows,key=lambda r:r['key']!='curve-14'):
        key=row['key']
        box=json.loads(packets[key])
        src=WIDE/(key+'.npz')
        assert sha(src)==row['sha256']
        with np.load(src) as archive:
            rgb=archive['rgb']
            assert (archive['ids'].tolist()==row['ids'] and archive['times'].tolist()==row['times']
                    and np.all(np.diff(archive['ids'])==2) and np.allclose(np.diff(archive['times']),.1,atol=.01))
        assert box['cutoff_only'] and box['frame']==row['ids'][-1]==row['anchor']
        assert box['digest']==digest(rgb[-1]) and row['rgb_sha256']==digest(rgb)
        result=observations(rgb,box['boxes'])
        result.update(key=key, times=row['times'], ids=row['ids'], rgb_sha256=digest(rgb),
                      observation_sha256=row['sha256'], cutoff_sha256=hashlib.sha256(packets[key]).hexdigest(),
                      opencv=cv2.__version__, code_sha256=sha(Path(__file__)))
        out=DEST/(key+'.json')
        if out.exists():
            old=json.loads(out.read_text())
            assert {**result,'seconds':old['seconds']}==old
        else:
            out.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
        print(key,result['sky_count'],np.round(result['background'][0],2),np.round(result['scatter'][0],2),round(result['seconds'],4))


if __name__=='__main__':
    main()
