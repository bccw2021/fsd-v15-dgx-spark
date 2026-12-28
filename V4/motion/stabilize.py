"""Decouple distant background yaw from velocities extrapolated near the traffic band."""
from importlib import import_module
import torch
import numpy as np

refine=import_module('V4.motion.refine')
base=import_module('V4.motion.split')
deps=['split.py','refine.py']
probe=refine.probe


def correct(arm,a,use,grid,K,pose,flow,car,H,obs,d):
    loc,mask=refine.correct('refine',a,use,grid,K,pose,flow,car,H,obs,d)
    if not d.get('motion') or d['mode']=='pitch':return loc,mask
    y,x=torch.meshgrid(torch.arange(256,device=a.device),torch.arange(448,device=a.device),indexing='ij')
    pix=torch.stack((x,y,torch.ones_like(x)),-1).float()
    k=a.new_tensor(K)
    ray=torch.einsum('nij,hwj->nhwi',a.new_tensor(pose[1:,:3,:3])@torch.linalg.inv(k),pix)
    rot=ray[...,:2]/ray[...,2:].clamp_min(.01)*k.diagonal()[:2]+k[:2,2]
    norm=a.new_tensor([224.,128.])
    # Distant landmarks do not follow the instantaneous velocities of cars.
    # Blend over a wide support so that the predicted tracks keep their contour.
    limit=84 if arm=='stabilize' else 102
    ramp=base.ramp((limit-y)/35.)
    xy=(loc+1)*norm-.5
    du=rot[...,0]-xy[...,0]
    if d['mode']=='low_support':
        ramp=base.ramp((100-y)/30.)
    uv=xy.clone()
    uv[...,0]+=ramp*du
    ok=((uv>=uv.new_tensor([-192,0]))&(uv<=uv.new_tensor([639,255]))).all(-1)
    d['rotation_cutoff']=limit
    return torch.where((ok&(ramp>0))[...,None],(uv+.5)/norm-1,loc),mask|(ok&(ramp>0))
