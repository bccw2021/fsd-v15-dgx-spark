"""Past observations at 2 Hz. Registration uses only measured speeds, RGB and predicted depth."""
import numpy as np
import torch
import torch.nn.functional as F
from V3.common import digest,sha
from V3.turn.retrieve import project
from V3.revision.memory import _project
from .paths import RUN

def observations(shot,flip=False):
    path=RUN/'history'/(shot.driver['key']+'.npz')
    with np.load(path,allow_pickle=False) as f:
        assert int(f['anchor'])==shot.driver['cutoff_frame'] and f['cutoff_s']==shot.history_times_s[-1]
        ids=f['ids']; t=f['times']; v=f['speed']; vt=f['speed_time_s']
        full=f['vertical']; im=f['rgb']
    assert len(t)==len(v)==len(im)==len(ids) and np.all(np.diff(t)>0)
    assert np.all(t<shot.history_times_s[0]) and np.all((vt<=t)&(vt>=t-.1))
    assert np.all((v>=0)&(v<=70)) and np.all(np.isfinite(t))
    assert np.array_equal(ids,shot.driver['cutoff_frame']+np.arange(-10*len(ids),0,10))
    assert np.all(np.abs(t-shot.history_times_s[-1]-.05*(ids-shot.driver['cutoff_frame']))<.035)
    if flip:im=im[:,:,::-1].copy();full=full[:,::-1].copy()
    assert np.array_equal(full[176:432],shot.history_wide_rgb[-1])
    return im,full,t,v,dict(ids=ids.tolist(),times=t.tolist(),speed_times=vt.tolist(),sha256=sha(path),
                           span_s=float(shot.history_times_s[-1]-t[0]) if len(t) else 0.)

def chain(xy,dist,k):
    # Current camera to each previous camera, composing adjacent transforms.
    yaw=(xy[:,0]/k[0,0]).atan()
    n=len(dist)
    delta=torch.eye(4,device=xy.device).repeat(n,1,1)
    delta[:,0,0]=delta[:,2,2]=yaw.cos()
    delta[:,0,2]=yaw.sin()
    delta[:,2,0]=-yaw.sin()
    delta[:,0,3]=dist*(yaw/2).sin()
    delta[:,2,3]=dist*(yaw/2).cos()
    delta[:,1,:]+=xy[:,1,None]/k[1,1]*delta[:,2,:]
    result=[delta[-1]]
    for a in reversed(delta[:-1]):result.append(a@result[-1])
    return torch.stack(result[::-1])

def register(bank,inv,k,dist):
    """Multiscale direct alignment of adjacent pairs, large turns allowed."""
    gray=bank.mean(1,keepdim=True)*.5+.5
    shift=k.new_zeros(len(dist),2)
    for stride,step,r in [(8,16.,24),(4,4.,3),(2,1.,3)]:
        ref=F.avg_pool2d(gray,stride)
        h,w=ref.shape[-2:]
        local=ref[1:]-F.avg_pool2d(ref[1:],3,1,1,count_include_pad=False)
        importance=.10+(local.abs()*24).clamp_max(1)
        vertical=1 if stride==8 else 2
        search=torch.cartesian_prod(torch.arange(-r,r+1,device=k.device),torch.arange(-vertical,vertical+1,device=k.device))
        cand=shift[:,None]+step*search
        dep=F.avg_pool2d(inv[1:],stride)
        grids=torch.cat([_project(k,dep[i],dist[i:i+1],cand[i:i+1],stride)[0] for i in range(len(dist))])
        matched=F.grid_sample(ref[:-1],grids.flatten(1,2),align_corners=False)
        err=(matched.reshape(len(dist),-1,h,w)-ref[1:]).abs().clamp_max(.12)
        cost=(torch.where((grids.abs()<1).all(-1),err,.085)*importance).mean((-2,-1))
        cost+=2e-8*cand.square().sum(-1)
        shift=cand[torch.arange(len(dist),device=k.device),cost.argmin(1)]
    return chain(shift,dist,k),shift

def sample(src,coords):
    return F.grid_sample(src,coords.reshape(len(src),-1,1,2),align_corners=False).reshape(len(src),src.shape[1],*coords.shape[1:-1])

def rays(k,mat,idx):
    f,y,x=idx.T
    vec=torch.stack(((x-k[0,2]+192)/k[0,0],(y-k[1,2])/k[1,1],torch.ones_like(x)),1)
    return torch.einsum('bnij,nj->bni',mat[:,f,:3,:3],vec),mat[:,f,:3,3]

def query(k,mat,rgb,inv,features,missing):
    """Sparse plane sweep. Each accepted pixel needs two independent source frames."""
    ix=missing.nonzero()
    coarse=ix.clone()
    coarse[:,1:]//=4
    unique,labels=torch.unique(coarse,dim=0,return_inverse=True)
    unique[:,1:]=unique[:,1:]*4+1
    d,o=rays(k,mat,unique)
    z=torch.logspace(.08,2.35,48,device=k.device)
    points=d[:,:,None]*z[:,None]+o[:,:,None]
    uv,inside=project(k,points)
    observed=sample(inv[:,None],uv)[:,0]
    score=(1-(observed*points[...,2]-1).abs()/.19).clamp_min(0)*inside
    winner=score.sum(0).argmax(-1)
    z0=z[winner]
    g,ok=project(k,d*z0[None,:,None]+o)
    confidence=score.gather(-1,winner[None,:,None].expand(len(mat),-1,1))[:,:,0]*ok
    desc=F.normalize(sample(features,g),dim=1)
    other=torch.zeros_like(confidence)
    for shift in range(1,len(mat)):
        sim=(desc*desc.roll(shift,0)).sum(1)
        other=torch.maximum(other,confidence.roll(shift,0)*((sim-.30)/.50).clamp(0,1))
    d,o=rays(k,mat,ix)
    points=d*z0[labels][None,:,None]+o
    uv,inside=project(k,points)
    err=(sample(inv[:,None],uv)[:,0]*points[...,2]-1).abs()
    geom=(confidence*other)[:,labels]*inside*(1-err/.22).clamp_min(0)
    colour=sample(rgb,uv)
    vote=torch.zeros_like(geom)
    for shift in range(1,len(mat)):
        diff=(colour-colour.roll(shift,0)).abs().mean(1)
        vote=torch.maximum(vote,geom.roll(shift,0)*(1-diff/.26).clamp_min(0))
    # Only return a past pixel. The last item is the latest observation for agreement checks.
    weight=geom[:-1]*vote[:-1].sqrt()*torch.linspace(.65,1.,len(mat)-1,device=k.device)[:,None]
    best,which=weight.max(0)
    good=torch.zeros_like(missing)
    good[tuple(ix.T)]=best>.065
    good &= F.avg_pool2d(good[:,None].float(),3,1,1)[:,0]>.5
    take=good[tuple(ix.T)]
    picked=which[take]
    keep=torch.arange(len(ix),device=k.device)[take]
    return good,picked,colour[picked,:,keep]

@torch.no_grad()
def extend(shot,encoder,rgb,t,speeds,wide,raw,missing,info):
    k=wide.new_tensor(shot.K)
    k[0,2]+=192
    info.update(queries=int(missing.sum()),hits=[0]*len(t))
    source=torch.full_like(missing,-1,dtype=torch.int8)
    if not len(t) or not missing.any():return raw,source
    images=np.concatenate((rgb,shot.history_wide_rgb[-1:]))
    when=np.append(t,shot.history_times_s[-1])
    speed=np.append(speeds,shot.history_speed_mps[-1])
    dist=k.new_tensor((speed[1:]+speed[:-1])*.5*np.diff(when))
    bank=torch.as_tensor(images,device=k.device).permute(0,3,1,2).float()/127.5-1
    rows=[]
    for im,ts in zip(images,when,strict=True):
        # The intervals exceed the stream cache limit; do not pass stale keys.
        encoder.reset('wide-keyframe')
        rows.append(encoder.step(im,float(ts),'wide-keyframe',float(shot.K[0,0])))
    feats=torch.stack([r['features'] for r in rows])
    depth=torch.stack([r['depth_m'] for r in rows])
    inv=torch.where(torch.isfinite(depth)&(depth>.5),1/depth,0.)
    p,shift=register(bank,inv,k,dist)
    info.update(feature_sha=digest(feats),depth_sha=digest(depth),relative_px=shift.tolist(),
                poses=p.tolist(),shape=list(feats.shape),dist_m=dist.tolist())
    mat=torch.cat([p,torch.eye(4,device=k.device)[None]])[:,None]@k.new_tensor(shot.poses_m[1:])[None]
    good,idx,values=query(k,mat,bank,inv,feats,missing)
    raw.permute(0,2,3,1)[good]=values
    source[good]=idx.to(torch.int8)
    info['hits']=[int((idx==j).sum()) for j in range(len(t))]
    return raw,source
