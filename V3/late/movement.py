"""Causal vehicle-motion hypotheses on the frozen stable path."""
from functools import partial
from unittest.mock import patch
import numpy as np
import torch
from V3.continuity import source,stable,transport
from V3.continuity.stable import count,sample,readout
from V3.continuity.steady import angle,LIMIT
from V3.visibility.objects import offsets

def place(track,path,k,xx,yy):
    if 'vertical_px' not in path:
        return original_place(track,path,k,xx,yy)
    y=yy[None]-yy.new_tensor(path['vertical_px'])[:,None,None]
    return original_place(track,path,k,xx,y)

original_place=transport.place

def path(track,times,angles,k,pose,depth,policy):
    p=stable.supported(track,times,angles,k,pose,depth)
    if not p:return p
    return policy(track,times,k,pose,p)

def build(engine,driver,shot,extra,policy,project=None):
    if angle(shot.poses_m)<=LIMIT:
        return stable.condition(engine,driver,shot,extra)
    depth=shot.depth_m.detach().float().cpu().numpy()
    f=partial(path,depth=depth,policy=policy)
    # Single-threaded GPU worker. All scoped overrides unwind before the next request.
    with patch.object(transport,'kinematics',f),patch.object(transport,'place',place), \
            patch.object(transport,'project',project or transport.project):
        return source.build(engine,driver,shot,'identity',extra)

def velocity(tr,ts):
    return np.asarray([-it['dy']/(ts[-1]-it['time_s']) for it in tr['history']])

def vertical(tr,ts,k,pose,p):
    l,t,r,b,_=tr['box']
    if l<=1 or r>=831:return p
    vy=velocity(tr,ts)
    rate=np.median(vy)
    times=np.arange(1,9)/10
    dy=np.clip(offsets(rate,times),-(b-t)*.4,(b-t)*.4)
    p.update(vertical_px=dy.tolist(),vy_samples=vy.tolist())
    return p
