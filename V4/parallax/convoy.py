"""Keep a locally coherent motion field for neighbouring small vehicles."""
from importlib import import_module
import numpy as np
import torch
kind='actor'
vehicle=import_module('V4.parallax.vehicle')


def enabled(shot,details):
    return vehicle.enabled(shot,details) and not details.get('motion')


def correct(loc,mask,shot,obs,d,mode):
    depth=shot.depth_m.float().cpu().numpy()
    k=shot.K
    speed=float(shot.history_speed_mps[-1])
    dt=obs['times'][-1]-obs['times'][0]
    poses=shot.poses_m
    tracks=[]
    for obj in obs['objects']:
        tr=vehicle.estimate(obj,depth,k,poses,obs,speed,'distant')
        if tr is None:
            continue
        # A locally turning traffic stream shares part of the camera's lateral
        # shift. Estimate horizontal velocity independently of the road warp.
        l,t,r,b=obj['box']
        point=np.array(tr['centre_m'])
        v=np.array(tr['velocity_mps'])
        residual=obj['flow'][0][0]-obs['background'][0][0]
        vx=-residual/dt*point[2]/k[0,0]+point[0]*(v[2]-speed)/point[2]
        v[0]=np.clip(vx,-6.,6.)
        out=vehicle.project(k,poses,point,v,tr['slope'],np.clip(obs['background'][0][1]/dt,-10,10))
        if out is None:continue
        uv,scale=out
        tr.update(future_px=uv.tolist(),scale=scale.tolist(),velocity_mps=v.tolist())
        tracks.append(tr)
    d['tracks']=tracks
    if len(tracks)<2:
        return loc,mask
    norm=loc.new_tensor([224.,128.])
    y,x=torch.meshgrid(torch.arange(256,device=loc.device),torch.arange(448,device=loc.device),indexing='ij')
    xy=torch.stack((x,y),-1)
    old=(loc+1)*norm-.5
    offset=torch.zeros_like(old)
    weight=torch.zeros_like(old[...,:1])
    for tr in tracks:
        l,t,r,b=tr['box']
        centre=loc.new_tensor([(l+r)/2,(t+b)/2])
        uv=loc.new_tensor(tr['future_px'])[:,None,None]
        # Suppress unreliable breathing of tiny boxes. Decay into the same
        # flow on both sides to avoid tearing a following car at its edge.
        sc=loc.new_tensor(tr['scale'])[:,None,None,None].clamp(.94,1.06)
        src=centre+(xy-uv)/sc
        radius=loc.new_tensor([(r-l)*.6,(b-t)*.6])
        distance=(((src-centre).abs()-radius)/loc.new_tensor([15.,12.])).amax(-1,keepdim=True)
        alpha=(1.-distance).clamp(0,1)
        alpha=alpha.square()*(3-2*alpha)
        offset+=(src-old)*alpha
        weight+=alpha
    new=old+offset/weight.clamp_min(1.)
    ok=(weight[...,0]>0)&((new>=0)&(new<=loc.new_tensor([447.,255.]))).all(-1)
    return torch.where(ok[...,None],(new+.5)/norm-1,loc),mask|ok
