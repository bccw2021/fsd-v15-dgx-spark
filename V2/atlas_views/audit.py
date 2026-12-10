"""No GPU or inference imports. Recompute geometry, timing, temporal support and decimation."""
from pathlib import Path
import numpy as np
import json,sys,hashlib,math,statistics
from .inputs import RUN,ROOT,sha
from .quality import cv2
def read(p):return json.loads(p.read_text())
def digest(x):return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
ARMS=('original','cache','velocity','dense','all')

def overlap(first,src,K,poses):
    # Independent check using OpenCV projective warp; a static instant, no future labels.
    source=np.ones(src.shape[:2],np.uint8);rows=[]
    for j in range(1,len(first)):
        H=K@poses[j,:3,:3].T@np.linalg.inv(K)
        ref=cv2.warpPerspective(src,H,(448,256),flags=cv2.INTER_LINEAR)
        ok=cv2.warpPerspective(source,H,(448,256),flags=cv2.INTER_NEAREST)
        ok=cv2.erode(ok,np.ones((5,5),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
        delta=cv2.absdiff(first[j],ref)
        v=round(sum(cv2.mean(delta,mask=ok)[:3])/3,6)
        rows.append(dict(frame=j,coverage=float(ok.mean()),error=v))
    return dict(mean=statistics.mean(x['error'] for x in rows),rows=rows)

def verify(key,final):
    src,name=key.split('-');folder=RUN/key
    with np.load(RUN/'inputs'/f'{src}.npz') as raw:
        K=raw['K'];h=raw['rgb']
    out={};base=None
    for arm in ARMS:
        d=folder/arm
        meta=read(d/'result.json')
        if final:assert sha(d/'result.json')==final[key][arm]
        dense=arm in ('all','dense');n=121 if dense else 61
        z=np.load(d/'rgb.npy',mmap_mode='r');p=np.load(d/'poses.npy')
        pi=np.load(d/'internal_poses.npy')
        full=np.load(d/'internal.npy',mmap_mode='r') if dense else z
        assert z.dtype==np.uint8 and z.shape==(61,256,448,3) and len(full)==n
        assert digest(full)==meta['internal_sha'] and digest(z)==meta['rgb_sha']
        assert np.array_equal(z,full[::2 if dense else 1])
        assert meta['indices']==list(range(0,n,2 if dense else 1))
        assert meta['fps']==10 and meta['frames']==61 and meta['first_last_s']==6
        assert np.array_equal(K,np.load(d/'K.npy'))
        assert np.array_equal(p,pi[::2 if dense else 1])
        # Independent axis-angle path, checked at every native position including odd indices.
        orbit='orbit' in key;sign=-1 if name.endswith('left') else 1
        for j,g in enumerate(pi):
            a=(math.pi/3 if orbit else math.pi/6)*sign*j/(n-1)
            R=cv2.Rodrigues(np.array([0.,-a if orbit else a,0.]))[0]
            eye=[math.sin(a),0.,1.-math.cos(a)] if orbit else [0.,0.,0.]
            np.testing.assert_allclose(R,g[:3,:3],atol=2e-14,rtol=0)
            np.testing.assert_allclose(eye,g[:3,3],atol=2e-14,rtol=0)
        assert meta['input_sha']==digest(h) and meta['pose_sha']==digest(p)
        assert meta['seed']==17 and meta['detail']['internal_frames']==n
        assert meta['detail']['groups']==(n-1)//4 and len(meta['detail']['support'])==n-1
        r=meta['trace'];nc=16 if dense else 8
        assert r['steps']==2 and r['cfg']==1. and r['delay']==1 and r['chunk']==2
        assert (r['clean'],r['correction'])==(arm in ('all','cache'),arm in ('velocity','all'))
        if base is None:base=meta
        for f in ['input_sha','start_sha','pose_sha','feature_sha','shared_noise_sha']:assert meta[f]==base[f],(key,arm,f)
        if arm=='dense':dbase=meta
        same=dbase if dense else base
        for f in ['noise_sha','condition_sha']:assert meta[f]==same[f],(key,arm,f)
        assert [a['chunk'] for a in r['commits']]==list(range(nc if r['clean'] else nc-4))
        assert all(a['t']==0 and a['offset']==a['chunk']*2 for a in r['commits'])
        last={}
        for j,b in enumerate(r['rounds']):
            assert b['active']==[k for k in (j-1,j) if 0<=k<nc]
            assert b['finished']==([j-1] if j else [])
            assert b['corrected']==(b['finished'] if r['correction'] else [])
            if r['clean']:
                assert not b['stale'] and b['active']==list(range(*b['window']))
                for ci in b['finished']:assert r['commits'][ci]['round']==j
            for ci in b['active']:
                k=min(2*ci+1,((n-1)//4))-2*b['window'][0]
                assert b['t'][k]>b['next_t'][k] and last.get(ci,1.)==b['t'][k]
                last[ci]=b['next_t'][k]
        assert len(last)==nc and max(last.values())==0.
        data=dict(cache_writes=len(r['commits']),stale=r['inactive_nonzero_t'],corrected=sum(len(b['corrected']) for b in r['rounds']),
                  start_rgb=digest(z[0]),internal_frames=n,all_frames_checked=True)
        if not orbit:data['static_overlap']=overlap(z,h[-1],K,p)
        out[arm]=data
    return out
def main():
    partial='--partial' in sys.argv
    final=read(RUN/'complete.json') if not partial else None
    env=read(RUN/'environment.json')
    for file,expected in env['code'].items():assert sha(Path(__file__).parent/file)==expected,file
    for file,expected in env['weights'].items():assert sha(ROOT/file)==expected,file
    warm=read(RUN/'warmup/result.json');assert warm['reference']['equal'] and warm['reference']['sha']==warm['latent_sha']
    x={}
    for key in ['day-pan_left','night-pan_right','day-orbit_left','night-orbit_right']:
        if partial and not all((RUN/key/a/'result.json').exists() for a in ARMS):continue
        x[key]=verify(key,final)
        print(key,[(a,r['cache_writes'],r['stale'],round(r['static_overlap']['mean'],3) if 'static_overlap' in r else None) for a,r in x[key].items()])
    if not partial:
        dest=RUN/'audit.json'
        if '--check' in sys.argv:assert x==read(dest)
        else:dest.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
