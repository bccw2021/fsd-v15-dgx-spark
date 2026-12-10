"""Cutoff-only auxiliary labels. Never imported by the inference worker."""
import json
import numpy as np
from PIL import Image
from V2.atlas_views.geometry import path
from V2.atlas_views.quality import cv2
from V2.atlas_factor.decide import OUT,sha

TRAIN=['n00','n03','n06','n09','n12','n15']
def teacher(src,trajectory):
    if src not in TRAIN or trajectory not in ('pan_left','pan_right'):raise ValueError(src)
    data=json.loads((OUT/'inputs/manifest.json').read_text())
    row=next(x for x in data['rows'] if x['key']==src)
    file=OUT/'wide'/f'{src}.png'
    assert sha(file)==row['wide_sha256']
    wide=np.asarray(Image.open(file).convert('RGB'))
    K=np.array(data['K']);native=np.array(data['native_K'])
    Y,X=np.indices((256,448))
    xyz=np.stack([X,Y,np.ones_like(X)],-1)@np.linalg.inv(K).T
    frames=[];support=[];seen=[]
    for pose in path(trajectory,61):
        ray=xyz@pose[:3,:3].T
        v=ray/ray[:,:,2,None]
        u,w,_=(v@native.T).transpose(2,0,1)
        a,b,_=(v@K.T).transpose(2,0,1)
        # The replicated margin is strictly confined to the frozen label encoder.
        rgb=cv2.remap(wide,u.astype('f'),w.astype('f'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        frames.append(rgb)
        support.append((u>=16)&(w>=16)&(u<=1147)&(w<=857))
        seen.append((a>=0)&(b>=0)&(a<=447)&(b<=255))
    with np.load(OUT/'inputs'/f'{src}.npz') as x:
        assert np.max(np.abs(np.array(frames[0],int)-x['rgb'][-1].astype(int)))<=1
        frames[0]=x['rgb'][-1]
    def cells(values):
        return np.stack(values[1:]).reshape(15,4,16,16,28,16)
    good=cells(support).all((1,3,5))
    known=cells(seen).mean((1,3,5))
    mass=np.stack([good*known,good*(1-known)]).astype('f')
    assert good.sum()>0 and np.all(mass.sum((1,2,3))>0)
    return np.stack(frames),mass

if __name__=='__main__':
    root=OUT/'labels';root.mkdir(exist_ok=True)
    labels={}
    for i,source in enumerate(TRAIN):
        trajectory=('pan_left','pan_right')
        for side in trajectory:
            name=f'{source}-{side}';file=root/(name+'.npz')
            y,m=teacher(source,side)
            if not file.exists():np.savez(file,y=y,m=m)
            with np.load(file) as z:
                assert np.array_equal(z['y'],y) and np.array_equal(z['m'],m)
            labels[name]=dict(sha=sha(file),mass=m.sum((1,2,3)).tolist())
            print(name,labels[name]['mass'],flush=True)
    (root/'index.json').write_text(json.dumps(labels,indent=2)+'\n')
