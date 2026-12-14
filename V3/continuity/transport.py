"""Causal, window-local vehicle memory. Every track has one appearance and one path."""
import numpy as np
import torch
from torch.nn import functional as F
from V3.common import ROOT,digest,sha
from V3.memory.gate import LIMIT
from V3.visibility.objects import offsets
from V3.turn.extra import diffuse
from .associate import load,path_for


def kinematics(track,times,angles,k,pose):
    # Displacements refer to the same observed template. Near the crop edge its
    # centre cannot be approximated by the centre of a full, unclipped car.
    cx,fx=k[0,2]+192,k[0,0]
    x=track['anchor_x']-cx
    l,t,r,b,_=track['box']
    rates=[]
    for h in track['history']:
        lag=h['lag']
        dt=times[-1]-h['time_s']
        assert 1<=lag<4 and abs(dt-.1*lag)<.035 and h['time_s']==times[-1-lag]
        omega=np.arctan(x/fx)-np.arctan((x+h['dx'])/fx)+np.deg2rad(angles[-lag])
        rates.append(float(np.degrees(omega)/dt))
    median=float(np.median(rates))
    if not np.isfinite(median) or abs(median)>32 or np.median(np.abs(np.array(rates)-median))>4:
        return None
    centre=np.arctan(((l+r)/2-cx)/fx)
    yaw=np.arctan2(pose[1:,0,2],pose[1:,2,2])
    dt=np.arange(1,9)/10
    # A moving object and parallax can both induce this apparent rate.
    delta=offsets(np.deg2rad(median),dt)
    a=centre+delta-yaw
    if (abs(a)>1.4).any():return None
    pos=k[0,2]+fx*np.tan(a)
    scale=np.clip(np.cos(centre)/np.cos(a),.75,1.3)
    if np.all((pos<-(r-l)*scale/2)|(pos>=448+(r-l)*scale/2)):return None
    return dict(rates_deg_s=rates,deg_s=median,centre_x=pos.tolist(),scale=scale.tolist(),delta_deg=np.degrees(delta).tolist())


def appearance(wide,track):
    l,t,r,b,_=track['box']
    a,y,c,d=int(l),int(t),min(int(r)+1,832),min(int(b)+1,256)
    crop=wide[-1,:,y:d,a:c]
    yy,xx=torch.meshgrid(torch.arange(y,d,device=wide.device),torch.arange(a,c,device=wide.device),indexing='ij')
    def desc(im):
        band=im-F.avg_pool2d(im[None],3,1,1,count_include_pad=False)[0]
        return torch.cat([im,band*2],dim=0)
    ref=desc(crop)
    acc=crop.clone()
    denom=torch.ones_like(crop[0])
    observations=[]
    for h in track['history']:
        lag=h['lag']
        u,v=xx+h['dx'],yy+h['dy']
        l0,t0,r0,b0,_=h['box']
        valid=(u>=0)&(v>=0)&(u<832)&(v<256)&(u>=l0)&(u<r0)&(v>=t0)&(v<b0)
        rgb=wide[-lag-1,:,v.clamp(0,255),u.clamp(0,831)]
        f=desc(rgb)
        cost=(f-ref).abs().mean(0)
        w=valid*(1-cost/.12).clamp_min(0)*(.5**lag)
        acc+=rgb*w
        denom+=w
        observations.append(dict(lag=lag,frame=h['frame'],used=int((w>0).sum()),descriptor=digest(f)))
    image=wide[-1].clone()
    image[:,y:d,a:c]=acc/denom
    return image,dict(cutoff=digest(ref),history=observations,supported=int((denom>1).sum()))


def place(track,path,k,xx,yy):
    l,t,r,b,_=track['box']
    scale=xx.new_tensor(path['scale'])[:,None,None]
    u=(xx-xx.new_tensor(path['centre_x'])[:,None,None])/scale+(l+r)/2
    v=(yy-float(k[1,2]))/scale+float(k[1,2])
    uv=(torch.stack([u,v],-1)+.5)/xx.new_tensor([416.,128.])-1
    inside=(u>=0)&(u<=830)&(v>=0)&(v<=255)
    margin=max(3.,min(9.,.17*min(r-l,b-t)))
    border=torch.minimum(torch.minimum(u-l,r-u),torch.minimum(v-t,b-v))
    w=(torch.minimum(torch.minimum(u,831-u),border+1)/margin).clamp(0,1)
    return uv,inside*w.square()*(3-2*w)


def project(shot,raw,wide,grid,meta,head):
    log=dict(seconds=0.,proposals=[])
    pose=shot.poses_m
    if abs(np.degrees(np.arctan2(pose[-1,0,2],pose[-1,2,2])))<=LIMIT:return raw,log,None
    rec=load(shot)
    f=path_for(rec['key'])
    log.update(seconds=rec['seconds'],det_sha=rec['cutoff_sha256'],boxes=len(rec['tracks']),
               identity=dict(file=str(f.relative_to(ROOT)),sha256=sha(f),seconds=rec['seconds'],tracks=len(rec['tracks'])))
    tracks=sorted((tr for tr in rec['tracks'] if tr['trusted']),key=lambda tr:tr['box'][3]-tr['box'][1])
    yy,xx=torch.meshgrid(torch.arange(256,device=wide.device,dtype=torch.float32),
                         torch.arange(448,device=wide.device,dtype=torch.float32),indexing='ij')
    x0=(grid[...,0]+1)*224-.5+192
    y0=(grid[...,1]+1)*128-.5
    erase=torch.zeros_like(x0,dtype=torch.bool)
    layers=[]
    for tr in tracks:
        l,t,r,b,_=tr['box']
        path=kinematics(tr,shot.history_times_s,meta['history_yaw_deg'],shot.K,pose)
        if path is None:continue
        uv,alpha=place(tr,path,shot.K,xx,yy)
        if not (alpha>.1).any():continue
        im,record=appearance(wide,tr)
        observed=F.grid_sample(im[None].expand(8,-1,-1,-1),uv,align_corners=False)
        old=(x0>=l-1)&(x0<=r+1)&(y0>=t-1)&(y0<=b+1)
        erase|=old
        confidence=tr['confidence']
        layers.append((observed,alpha,confidence))
        log['proposals'].append(dict(**path,id=tr['id'],box=tr['box'],strength=confidence,
                  memory=record,pixels=(alpha>0).sum((1,2)).tolist(),removed=old.sum((1,2)).tolist()))
    if not layers:return raw,log,None
    # Remove all static hypotheses together, before compositing the tracked near objects.
    raw=diffuse(erase,raw)
    coverage=torch.zeros_like(x0)
    for observed,alpha,confidence in layers:
        raw=torch.lerp(raw,observed,alpha[:,None])
        coverage=torch.maximum(coverage,alpha*confidence)
    area=F.avg_pool2d(coverage[:,None],8).reshape(2,4,32,56).amax(1,keepdim=True)
    return raw,log,area
