"""Ablate constant radial and tangential velocity inferred for a verified edge arrival."""
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
from . import arrival,half
from .arrival import policy

deps=['arrival.py',*arrival.deps]

def extrapolate(base,t,meta,k,pose,prior=13.,size=True):
    # Keep the original camera path. On a very short track depth is uncertain.
    # Estimate range from apparent height. A road-speed prior is the same
    # hypothesis used for arrivals in V3.occlusion.entry, not a measurement.
    l,y,r,b,_=t['box']
    phi=np.arctan(((l+r)/2-k[0,2]-192)/k[0,0])
    d=np.clip(1.55*k[1,1]/((b-y)*np.cos(phi)),10.,90.)
    dt=np.arange(1,9)/10.
    vel=np.deg2rad(base['half_rate_deg_s'])
    remaining=d-np.minimum(prior*dt,.3*d)
    turn=np.arctan2(pose[1:,0,2],pose[1:,2,2])
    offset=d*vel*dt
    theta=phi+np.arctan2(offset,remaining)-turn
    if np.max(np.abs(theta))>1.35:return base
    cx=k[0,2]+k[0,0]*np.tan(theta)
    scale=np.asarray(base['scale'])
    if size:
        z=np.hypot(remaining,offset)*np.cos(theta)
        scale=np.clip(d*np.cos(phi)/z,.75,1.3)
    # Keep the original centre-height prediction when changing the extent.
    dy=np.array(base['vertical_px'])+(np.asarray(base['scale'])-scale)*((y+b)/2-k[1,2])
    return dict(base,centre_x=cx.tolist(),scale=scale.tolist(),vertical_px=dy.tolist(),
                radial=dict(range_prior_m=float(d),closing_prior_mps=prior,size=size))

@contextmanager
def test(model,**opts):
    original=half.path
    def path(t,m,meta,k,pose,dt,old=None):
        p=original(t,m,meta,k,pose,dt,old)
        if not p or old is not None:return p
        return extrapolate(p,t,meta,k,pose,**opts)
    with patch.object(half,'path',path),arrival.fast(model):
        yield

def fast(model):
    return test(model)
