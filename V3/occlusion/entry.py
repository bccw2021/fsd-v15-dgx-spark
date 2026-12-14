"""Conditional recovery of edge arrivals from a narrow, two-way verified visible strip."""
from unittest.mock import patch
import numpy as np
import torch
import torch.nn.functional as F
from V3.continuity import transport
from V3.late import support
from .ranging import project
from .tangent import conservative
from . import canopy,daylight
from .daylight import sample,count,readout,dependencies as base
dependencies=['daylight.py',*base]

def peak(p,im):
    if min(p.shape)<5 or p.std()<6 or any(a<b for a,b in zip(im.shape,p.shape)):return None
    t=np.lib.stride_tricks.sliding_window_view(im,p.shape)
    m=np.mean((t-t.mean((-1,-2),keepdims=True))*(p-p.mean()),(-1,-2))/np.maximum(t.std((-1,-2)),1)/p.std()
    j,i=np.unravel_index(m.argmax(),m.shape)
    val=float(m[j,i])
    m[max(0,j-2):j+3,max(0,i-3):i+4]=-1
    if val<.88 or val-float(m.max())<.04:return None
    return int(i),int(j),val

def sliver(g,t):
    if t['trusted'] or t['history']:return
    l,y,r,b,score=t['box']
    if score<.65 or min(l,832-r)<1 or min(r-l,b-y)<12:return
    left=l<416
    if left:g=g[:,:,::-1];l,r=832-r,832-l
    if r<768 or y<7 or b>248:return
    x=round(l);u,v=round(y),round(b)
    n=6
    p=g[-1,u:v,x:x+n]
    a=peak(p,g[-2,u-6:v+6,x+12:])
    if not a:return
    dx=a[0]+12;dy=a[1]-6
    q=g[-2,u+dy:v+dy,x+dx:x+dx+n]
    c=peak(q,g[-1,u-6:v+6,x-96:])
    if not c or abs(c[0]-96)>1 or abs(c[1]-6)>1 or np.abs(q-p).mean()>13:return
    return dict(dx=-dx if left else dx,dy=dy,x=831-(x+2.5) if left else x+2.5,
                score=min(a[2],c[2]),fb=[c[0]-96,c[1]-6],support_px=int(p.size))

def locate(t,m,shot,meta):
    k=shot.K; fx,cx=k[0,0],k[0,2]+192
    a=shot.history_times_s
    dt=a[-1]-a[-2]
    assert .065<dt<.135
    u=m['x']-cx
    omega=(np.arctan(u/fx)-np.arctan((u+m['dx'])/fx)+np.deg2rad(meta['history_yaw_deg'][-1]))/dt
    l,y,r,b,_=t['box']
    theta=np.arctan(((l+r)/2-cx)/fx)
    if omega*theta>0 or abs(omega)>.25:return None
    # Provisional distance from the observed height, not a recovered 3D identity.
    d=float(np.clip(1.55*fx/(b-y),10.,90.))
    speed=meta['forward_arc_m'][-1]/dt
    x,sc,v=project(k,shot.poses_m,theta,d,omega,13.,speed)
    m.update(omega_deg_s=float(np.degrees(omega)),range_prior=d,forward_mps=speed)
    return dict(centre_x=x.tolist(),scale=sc.tolist())

def run(engine,driver,shot,extra,policy=conservative,sky=True):
    recovery=[]
    background=support.coherent
    def fill(raw,erase,wide,shot,meta,rec):
        g=shot.history_wide_rgb[-2:].mean(-1,dtype=np.float32)
        items=[]
        for t in rec['tracks']:
            m=sliver(g,t)
            if m is None:continue
            p=locate(t,m,shot,meta)
            if p is not None:items.append((t,m,p))
        if not items:return background(raw,erase,wide,shot,meta,rec)
        grid=cache['grid']
        xx=(grid[...,0]+1)*224-.5+192
        yy=(grid[...,1]+1)*128-.5
        for t,_,_ in items:
            l,y,r,b,_=t['box']
            erase=erase|((xx>l-1)&(xx<r+1)&(yy>y-1)&(yy<b+1))
        out,mask=background(raw,erase,wide,shot,meta,rec)
        y,x=torch.meshgrid(torch.arange(256,device=raw.device,dtype=torch.float32),
                           torch.arange(448,device=raw.device,dtype=torch.float32),indexing='ij')
        for t,m,p in items:
            uv,a=transport.place(t,p,shot.K,x,y)
            obs=F.grid_sample(wide[-1:].expand(8,-1,-1,-1),uv,align_corners=False)
            out=torch.lerp(out,obs,a[:,None])
            recovery.append(dict(box=t['box'],candidate=t['id'],past_frames=rec['frame_ids'][-2:],match=m,path=p))
        return out,mask
    cache={}
    old=canopy.render
    def insert(engine,driver,shot,extra,policy,**kwargs):
        from V3.continuity import source
        probe=source.proposal
        def save(wide,grid):
            cache['grid']=grid
            return probe(wide,grid)
        with patch.object(source,'proposal',save):
            return old(engine,driver,shot,extra,policy,background=fill,**kwargs)
    with patch.object(canopy,'render',insert):
        out=daylight.use(engine,driver,shot,extra,policy) if sky else insert(engine,driver,shot,extra,policy)
    out[1]['retrieval']['arrivals']=recovery
    return out
def condition(engine,driver,shot,extra):
    return run(engine,driver,shot,extra)
