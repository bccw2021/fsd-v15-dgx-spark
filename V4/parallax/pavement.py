"""Carry the fitted road to the lower border. Do not mix stale near-field paint back in."""
from importlib import import_module
import torch
from torch.nn import functional as F
import numpy as np

kind='plane'
road=import_module('V4.parallax.road')
steady=import_module('V4.parallax.steady')
enabled=steady.enabled


def correct(loc,mask,shot,obs,d,mode):
    partial,valid=steady.correct(loc,mask,shot,obs,d,mode)
    if not d['road_plane']['enabled']:
        return loc,mask
    n=np.array(d['road_plane']['normal_per_m'])
    K=shot.K
    H=loc.new_tensor(road._map(K,shot.poses_m[1:],n))
    # A road point near the bottom remains road as it leaves the field of view.
    # There is no reason to fade the planar warp out on this particular edge.
    y,x=torch.meshgrid(torch.arange(256,device=loc.device),torch.arange(448,device=loc.device),indexing='ij')
    pix=torch.stack((x,y,torch.ones_like(x)),-1).float()
    rays=torch.einsum('nij,hwj->nhwi',H,pix)
    uv=rays[...,:2]/rays[...,2:].clamp_min(.05)
    proposed=(uv+.5)/loc.new_tensor([224.,128.])-1
    depth=shot.depth_m
    inv=loc.new_tensor(n@np.linalg.inv(K))
    relative=depth*(pix*inv).sum(-1)
    # Exclude actual nearer surfaces. The road must have positive depth and an
    # unobstructed sample at the projected coordinate, not at the same target pixel.
    confidence=torch.where(torch.isfinite(relative),road._ramp((.45-(relative-1.).abs())/.25),0.)
    free=torch.ones_like(depth)
    for obj in obs['objects']:
        l,t,r,b=obj['box']
        distance=torch.maximum(torch.maximum(l-x,x-r),torch.maximum(t-y,y-b))
        free=torch.minimum(free,road._ramp((distance-1.)/5.))
    maps=torch.stack((free*confidence,free))[None].expand(8,-1,-1,-1)
    support=F.grid_sample(maps,proposed,align_corners=False)[:,0]
    foreground=F.grid_sample(maps[:,1:],loc,align_corners=False)[:,0]
    alpha=support*foreground*road._ramp((y-127.)/23.)*(rays[...,2]>.05)
    alpha*=road._ramp((1.-proposed.abs().amax(-1))*16.)
    # Where the horizon and road diverge, keep the conservative existing warp.
    out=torch.lerp(partial,proposed,alpha[...,None])
    d['near_weight']=float(alpha[:,200:].mean())
    return out,valid|(alpha>0)
