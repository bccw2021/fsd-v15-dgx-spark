"""Per-vehicle, past-only appearance memory. The output is a generator condition."""
import numpy as np
import torch
import torch.nn.functional as F

from V3.common import digest
from V3.memory.gate import LIMIT, flatten
from V3.memory.motion import boxes, extrapolate, track, shift_patch
from V3.turn.extra import diffuse


def offsets(omega, t):
    # We have one velocity observation, not a measurement of acceleration.
    return .5*(extrapolate(omega,t)+omega*t)


def alignments(wide,box,flow,cx):
    """Follow the visible inner strip backwards. Stop on occlusion or ambiguity."""
    l,t,r,b,_=box
    x=round(l+2) if l>cx else round(r-17)
    y=round(t+.1*(b-t))
    h=max(10,round(.8*(b-t)))
    dx,dy=flow['dx'],flow['dy']
    yield 1,dx,dy
    prev=dx
    for lag in range(2,len(wide)):
        now,before=wide[-lag],wide[-lag-1]
        match=shift_patch(now,before,x+dx,y+dy,15,h,prev)
        if not match:break
        u,v,_=match
        reverse=shift_patch(before,now,x+dx+u,y+dy+v,15,h,-u)
        if not reverse or max(abs(reverse[0]+u),abs(reverse[1]+v))>2:break
        dx+=u
        dy+=v
        prev=u
        yield lag,dx,dy


def appearance(wide,box,flow,cx):
    """Store aligned local colour and gradient descriptors, reject stale/occluded pixels."""
    l,t,r,b,_=box
    a,y,c,d=max(int(l),0),max(int(t),0),min(int(r)+1,832),min(int(b)+1,256)
    crop=wide[-1,:,y:d,a:c]
    yy,xx=torch.meshgrid(torch.arange(y,d,device=wide.device),torch.arange(a,c,device=wide.device),indexing='ij')
    def descriptor(im):
        # Intensity and local contrast, computed independently per track.
        fine=im-F.avg_pool2d(im[None],3,1,1,count_include_pad=False)[0]
        return torch.cat([im,fine*2],dim=0)
    ref=descriptor(crop)
    total=crop.clone()
    weight=torch.ones_like(crop[0])
    frames=[]
    for lag,dx,dy in alignments(wide,box,flow,cx):
        u,v=xx+dx,yy+dy
        valid=(u>=0)&(v>=0)&(u<832)&(v<256)
        obs=wide[-lag-1,:,v.clamp(0,255),u.clamp(0,831)]
        desc=descriptor(obs)
        cost=(desc-ref).abs().mean(0)
        accept=valid&(cost<.12)
        w=accept*(1-cost/.12).clamp_min(0)*(.5**lag)
        weight+=w
        total+=obs*w
        frames.append(dict(lag=lag,dx=dx,dy=dy,visible=int(valid.sum()),used=int(accept.sum()),
                           descriptor=digest(desc)))
    image=wide[-1].clone()
    image[:,y:d,a:c]=total/weight
    return image,dict(cutoff=digest(ref),history=frames,shape=list(ref.shape),
                      supported=int((weight>1).sum()),mean_old_fraction=float((1-1/weight).mean()))


def project(shot,raw,wide,grid,meta,head):
    from .track_head import score
    p=shot.poses_m[1:]
    yaw=np.arctan2(p[:,0,2],p[:,2,2])
    log=dict(seconds=0.,proposals=[])
    if abs(np.degrees(yaw[-1]))<=LIMIT or not meta.get('history_yaw_deg'):
        return raw,log,None
    candidates,sec,source=boxes(shot,False)
    log.update(seconds=sec,det_sha=source,boxes=len(candidates))
    dt=float(np.diff(shot.history_times_s)[-1])
    assert .065<=dt<=.135
    k=shot.K
    cx,fx=float(k[0,2])+192,float(k[0,0])
    area=None
    for box in candidates:
        l,t,r,b,_=box
        if np.sign(yaw[-1])*((l+r)/2-cx)<224:continue
        motion=track(wide,box,fx,cx,meta['history_yaw_deg'][-1],dt)
        if motion is None:continue
        delta=offsets(np.deg2rad(motion['deg_s']),np.arange(1,9)/10.)
        centre=np.arctan(((l+r)/2-cx)/fx)
        x=k[0,2]+fx*np.tan(centre+delta-yaw)
        if np.all((x<-(r-l)/2)|(x>=448+(r-l)/2)):continue
        strength=float(score(head,box,motion,float(shot.history_speed_mps[-1]),dt))
        assert 0<=strength<=1
        memory,detail=appearance(wide,box,motion,cx)
        scale=np.clip(np.cos(centre)/np.cos(centre+delta-yaw),.75,1.3)
        yy,xx=torch.meshgrid(torch.arange(256,device=wide.device),torch.arange(448,device=wide.device),indexing='ij')
        s=wide.new_tensor(scale)[:,None,None]
        u=(xx-wide.new_tensor(x)[:,None,None])/s+(l+r)/2
        v=(yy-float(k[1,2]))/s+float(k[1,2])
        uv=(torch.stack([u,v],-1)+.5)/grid.new_tensor([416.,128.])-1
        inside=(u>=0)&(u<=830)&(v>=0)&(v<=255)
        # A box is weak supervision, not a silhouette. Taper near its edges.
        # In particular the crop boundary cannot be evidence of a vertical car edge.
        margin=max(3.,min(9.,.17*min(r-l,b-t)))
        edge=torch.minimum(torch.minimum(u-l,r-u),torch.minimum(v-t,b-v))
        support=torch.minimum(torch.minimum(u,831-u),edge+1)
        w=(support/margin).clamp(0,1)
        alpha=inside*w.square()*(3-2*w)
        x0=(grid[...,0]+1)*224-.5+192
        y0=(grid[...,1]+1)*128-.5
        old=(x0>=l-1)&(x0<=r+1)&(y0>=t-1)&(y0<=b+1)
        observed=F.grid_sample(memory[None].expand(8,-1,-1,-1),uv,align_corners=False)
        raw=torch.lerp(diffuse(old,raw),observed,alpha[:,None])
        # Max over 4 RGB times: a compressed site can encode the car at any one of them.
        region=F.avg_pool2d(alpha[:,None],8).reshape(2,4,32,56).amax(1,keepdim=True)*strength
        area=region if area is None else torch.maximum(area,region)
        log['proposals'].append(dict(**motion,box=box,centre_x=x.tolist(),delta_deg=np.degrees(delta).tolist(),
            strength=strength,memory=detail,pixels=(alpha>0).sum((1,2)).tolist(),removed=old.sum((1,2)).tolist()))
    return raw,log,area


def retain(generated,source,alpha,area):
    # The trained per-patch gate remains authoritative outside tracked footprints.
    assert alpha is not None and alpha.shape==area.shape
    w=torch.lerp(alpha,torch.full_like(alpha,.97),area.clamp(0,1))
    y=torch.lerp(flatten(generated),flatten(source),w).transpose(0,1)[None]
    return torch.cat([generated[:,:,:1],y.to(generated)],2),w
