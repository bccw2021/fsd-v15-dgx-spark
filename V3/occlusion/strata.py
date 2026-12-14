"""Low-order illumination field on unsupported rays. Fit low frequencies only."""
from unittest.mock import patch
import torch
import torch.nn.functional as F
from . import canopy
from .canopy import sample,count,readout,dependencies as base
from V3.late import support
dependencies=['canopy.py',*base]
def low(full,wide,raw,grid,void,amount,strength,limit):
    z,info=support.taper(wide,raw,grid,void,amount)
    left=bool((grid[-1,...,0].mean()<0).item())
    f=full.flip(-1) if left else full
    sky=f[:,72:154,-96:].mean((1,2))
    if sky.mean()<-.2:return z,info
    strip=f[:,176:240]
    edge=strip[:,:,-32:].mean((1,2))
    back=strip[:,:,-128:-64].mean((1,2))
    contrast=(edge-back).mean().clamp(-.5,.5)
    goal=torch.minimum(edge+contrast,torch.maximum(sky,edge)).clamp(-1,1)
    # Smoothly extend a single strip statistic. No artificial image boundary or tile texture.
    x=((grid[...,0].abs()*224-415.5)/72.).clamp(0.,1.)
    y=torch.arange(256,device=f.device)[:,None]
    q=((limit-y)/70.).clamp(0.,1.)
    def fade(t):return t.square()*(3.-2.*t)
    gate=void*fade(x)*fade(q)*(contrast.abs()/.26).clamp_max(1.)*strength
    gate[:4]=0.
    info.update(contrast=float(contrast),prior=goal.tolist(),support_weight=gate.sum((1,2)).tolist())
    return torch.lerp(z,goal[None,:,None,None],gate[:,None]),info
def run(engine,driver,shot,extra,strength=.65,limit=94,policy=canopy.conservative):
    with patch.object(canopy,'illuminate',low):
        return canopy.use(engine,driver,shot,extra,strength,limit,policy)
def condition(engine,driver,shot,extra):
    return run(engine,driver,shot,extra)
