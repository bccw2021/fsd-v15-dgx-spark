"""Extrapolate only observed edge tracks. Move their condition, never edit the output."""
import numpy as np
import torch
import torch.nn.functional as F
from V3.common import read,digest,sha
from .paths import RUN

def boxes(shot,flip):
    key=shot.driver['key']
    path=RUN/'vehicles'/('cutoff-'+key+'.json')
    d=read(path)
    im=shot.history_wide_rgb[-1]
    assert d['key']==key and d['cutoff_only'] and d['frame']==shot.driver['cutoff_frame']
    assert d['time_s']==shot.history_times_s[-1] and d['digest']==digest(im[:,::-1] if flip else im)
    assert d['array'] in ('rgb[-1]','wide[-1]') and d['model']['threshold']==.35
    return [[832-x2,y,832-x,z,s] if flip else [x,y,x2,z,s] for x,y,x2,z,s in d['boxes']],float(d['seconds']),sha(path)

def shift_patch(ref,past,x,y,w,h,expected):
    # Forward/backward robust template match on the inward, still visible part of the box.
    h,w=int(h),int(w)
    patch=ref[:,y:y+h,x:x+w]
    if patch.std()<.048:return None
    left=max(0,x+round(expected)-42); right=min(832-w,x+round(expected)+42)
    top=max(0,y-10);bottom=min(256-h,y+10)
    if right<left or bottom<top:return None
    bank=past[:,top:bottom+h,left:right+w].unfold(1,h,1).unfold(2,w,1)
    cost=(bank-patch[:,None,None]).abs().clamp_max(.27).mean((0,3,4))
    i,j=divmod(int(cost.argmin()),cost.shape[1])
    dx,dy=j+left-x,i+top-y
    yy,xx=torch.meshgrid(torch.arange(cost.shape[0],device=ref.device),torch.arange(cost.shape[1],device=ref.device),indexing='ij')
    other=cost.masked_fill(((yy-i).abs()<4)&((xx-j).abs()<5),1.).min()
    if cost[i,j]>.095 or cost[i,j]>.92*other:return None
    return dx,dy,float(cost[i,j])

def track(wide,box,fx,cx,bg_deg,dt):
    a,b,c,d,score=box
    if d-b<16 or c-a<20 or score<.50:return None
    x=round(a+2) if a>cx else round(c-17)
    y=round(b+.1*(d-b)); h=max(10,round(.8*(d-b)))
    if x<0 or x+15>832 or y<0 or y+h>256:return None
    angle=np.arctan((x+7-cx)/fx)
    expected=fx*(np.tan(angle+np.deg2rad(bg_deg))-np.tan(angle))
    match=shift_patch(wide[-1],wide[-2],x,y,15,h,expected)
    if not match:return None
    dx,dy,cost=match
    reverse=shift_patch(wide[-2],wide[-1],x+dx,y+dy,15,h,-expected)
    if not reverse or abs(reverse[0]+dx)>2 or abs(reverse[1]+dy)>2:return None
    rate=(np.deg2rad(bg_deg)+angle-np.arctan((x+7+dx-cx)/fx))/dt
    if not 2.5<=abs(np.rad2deg(rate))<=32:return None
    return dict(dx=dx,dy=dy,cost=cost,fb_error=[reverse[0]+dx,reverse[1]+dy],deg_s=float(np.rad2deg(rate)))

def extrapolate(omega,t):
    # Exponentially damp the measured residual velocity, tau=1 s.
    return omega*(-np.expm1(-t))

def compensate(shot,raw,wide,grid,meta,flip=False):
    from V3.turn.extra import diffuse
    rot=shot.poses_m[1:]
    a=np.arctan2(rot[:,0,2],rot[:,2,2])
    result=dict(seconds=0.,proposals=[])
    if abs(np.degrees(a[-1]))<=13.61 or not meta.get('history_yaw_deg'):
        return raw,result
    detections,sec,source=boxes(shot,flip)
    result.update(seconds=sec,det_sha=source,boxes=len(detections))
    dt=float(np.diff(shot.history_times_s)[-1])
    k=shot.K
    cx,fx=float(k[0,2])+192,float(k[0,0])
    for box in detections:
        l,t,r,b,score=box
        if np.sign(a[-1])*((l+r)/2-cx)<224:continue
        motion=track(wide,box,fx,cx,meta['history_yaw_deg'][-1],dt)
        if motion is None:continue
        delta=extrapolate(np.deg2rad(motion['deg_s']),np.arange(1,9)/10.)
        # Estimate angular centre using true observed extents. Never complete a truncated box.
        centre=np.arctan(((l+r)/2-cx)/fx)
        x=k[0,2]+fx*np.tan(centre+delta-a)
        width=max(1.,r-l)
        if np.all((x<-width/2)|(x>=448+width/2)):continue
        # Use box height as a weak scale prior. Yaw foreshortening affects both axes.
        scale=np.clip(np.cos(centre)/np.cos(centre+delta-a),.75,1.3)
        yy,xx=torch.meshgrid(torch.arange(256,device=wide.device),torch.arange(448,device=wide.device),indexing='ij')
        s=wide.new_tensor(scale)[:,None,None]
        u=(xx-wide.new_tensor(x)[:,None,None])/s+(l+r)/2
        v=(yy-float(k[1,2]))/s+float(k[1,2])
        coords=(torch.stack([u,v],-1)+.5)/grid.new_tensor([416.,128.])-1
        inside=(u>=0)&(u<=830)&(v>=0)&(v<=255)
        border=torch.minimum(torch.minimum(u-l,r-u),torch.minimum(v-t,b-v))
        alpha=inside*((border+1)/3).clamp(0,1)
        # Erase only the old static hypothesis in the input. Do not leave two copies.
        x0=(grid[...,0]+1)*224-.5+192
        y0=(grid[...,1]+1)*128-.5
        old=(x0>=l-1)&(x0<=r+1)&(y0>=t-1)&(y0<=b+1)
        clean=diffuse(old,raw)
        observed=F.grid_sample(wide[-1:].expand(8,-1,-1,-1),coords,align_corners=False)
        raw=torch.lerp(clean,observed,alpha[:,None])
        result['proposals'].append(dict(**motion,box=box,centre_x=x.tolist(),delta_deg=np.rad2deg(delta).tolist(),
            pixels=(alpha>0).sum((1,2)).tolist(),removed=old.sum((1,2)).tolist()))
    return raw,result
