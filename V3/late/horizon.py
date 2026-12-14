"""Low-frequency radiance prior, only for unsupported rays in the second half."""
from unittest.mock import patch
import torch
from torch.nn import functional as F
from V3.continuity import source,transport
from .reliable import motion,count,sample,readout,build,dependencies as base
dependencies=['reliable.py',*base]

def tone(wide,raw,grid,void,amount):
    # Robust horizontal illumination profile. It cannot describe an unseen car.
    x=(grid[...,0].abs()*224.-415.5).clamp_min(0.)
    h,w=wide.shape[-2:]
    blocks=F.avg_pool2d(wide[-1:],(1,32))
    profile=blocks.sort(-1).values[...,4:-4].mean(-1,keepdim=True)
    profile=F.avg_pool2d(profile,(13,1),1,(6,0),count_include_pad=False)
    dist=(x/56.).clamp(0,1)
    weight=void*dist.square()*(3-2*dist)*amount
    weight[:4]=0
    out=torch.lerp(raw,profile,weight[:,None])
    return out,dict(affected=(weight>0).sum((1,2)).tolist(),weight=weight.sum((1,2)).tolist())

def forecast(engine,driver,shot,extra,policy,amount,layer=transport.project):
    state={}
    extend=source.extend
    def gather(*args):
        result,ids=extend(*args)
        state['void']=args[-2]&(ids<0)
        return result,ids
    def project(shot,raw,wide,grid,meta,head):
        raw,report=tone(wide,raw,grid,state['void'],amount)
        out,log,area=layer(shot,raw,wide,grid,meta,head)
        log['illumination']=report
        return out,log,area
    with patch.object(source,'extend',gather):
        return build(engine,driver,shot,extra,policy,project)

def condition(engine,driver,shot,extra):
    return forecast(engine,driver,shot,extra,motion,.8)
