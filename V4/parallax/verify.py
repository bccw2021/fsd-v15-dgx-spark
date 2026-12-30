"""Separate post-run checks. Only this scoring path can read the recorded future."""
from pathlib import Path
import json
import numpy as np
from V4.diagnose import geometry as geo
from V4.parallax.metrics import RUN,BASE,read,sha,write,require

C=RUN/'pavement_ramp_ascent'
cv2=geo.cv2


def verify_speed():
    # Replay with the original kernels on changed grids. For the remaining cases
    # validate that the draft and intermediates really do reproduce B.
    new=read(C/'index.json')['records']
    different=[]
    rebuilt=[]
    for k,h in new.items():
        path=C/k/'result.json'
        m=read(path)
        require(sha(path)==h and not m['noncausal'] and m['history'][-1]==m['cutoff'],'bad receipt')
        ref=read(BASE/k/'result.json')
        if m['draft_sha256']!=ref['draft_sha256']:
            different.append(k)
            ref=read(RUN/'pavement_ramp'/k/'result.json')
        else:
            rebuilt.append(k)
        for field in ('draft_sha256','rgb_sha256','wan_sha256','history','seed','steps'):
            require(m[field]==ref[field],(k,field))
        for field in ('source_sha256','latent_sha256','noise_sha256','target_c2w_m','clip_sha256'):
            require(m['trace'][field]==ref['trace'][field],(k,field))
        require(m['intervention']['acceleration']['mode']=='ascent','speed')
    require(len(new)==47,'incomplete')
    return dict(changed=different,matched_B=len(rebuilt),bit_exact=len(new))


def check_projection(keys):
    results=[]
    for k in keys:
        with np.load(C/k/'projection.npz') as p:
            K,pose=p['K'],p['pose']
        obs=read(BASE.parent/'observations'/(k+'.json'))
        dt=obs['times'][-1]-obs['times'][0]
        pitch=np.array(obs['background'])[0,1]/dt
        info=read(C/k/'result.json')['intervention']['geometry']
        for name,group in info.get('actor',{}).items():
            if name in ("mode","travel_weights"):continue
            for tr in group['tracks']:
                cap=12. if name=='outline' else 10.
                err=[]
                for i,M in enumerate(pose[1:],1):
                    P=np.array(tr['centre_m'])+np.array(tr['velocity_mps'])*(.1*i)
                    T=M.astype(float).copy()
                    T[1,3]+=T[2,3]*tr['slope']
                    world_to_camera=np.linalg.inv(T)
                    pix,_=cv2.projectPoints(P,cv2.Rodrigues(world_to_camera[:3,:3])[0],world_to_camera[:3,3],K,None)
                    pix[0,0,1]-=.1*i*np.clip(pitch,-cap,cap)
                    err.append(float(np.linalg.norm(pix[0,0]-tr['future_px'][i-1])))
                require(max(err)<.001, (k,err))
                results.append(dict(key=k,kind=tr['kind'],steps=len(err),max_px=max(err)))
    return results


def control():
    """Check that the same strict thresholds accept a perfect prediction."""
    frames=read(BASE/'geometry.json')['windows']
    truth=read(geo.VEH/'truth-boxes.json')['windows']
    counts=[]
    cv2.setNumThreads(1)
    for k in read(BASE/'score.json')['groups']['curves']['keys']:
        x=geo.clip(geo.JOINT/'truth'/(k+'.npy'))
        require(geo.digest(x)==frames[k]['truth_sha'],'truth')
        real=geo.gray(x)
        masks=[geo.regions([v['xyxy'] for v in row]) for row in truth[k]['frames']]
        for t in range(5,9):
            pts=frames[k]['frames'][t-1]['refs']['road']['points']
            mask=masks[t-1]['road']
            prior=masks[t-2]['road']|masks[t-2]['background']
            offsets=geo.offsets(real,real,t,pts,prior,mask)
            counts.append(geo.motion_counts(pts,offsets,[]))
    return {n:sum(q[n] for q in counts) for n in ('references','matched','success')}


if __name__=='__main__':
    evidence=verify_speed()
    evidence.update(rays=check_projection(evidence['changed']),identity_road_control=control())
    write(RUN/'verification.json',evidence,False)
    print(json.dumps(evidence,indent=2))
