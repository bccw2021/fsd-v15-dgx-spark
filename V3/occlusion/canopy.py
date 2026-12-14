"""Directional illumination continuation from the uncropped cutoff image."""
from unittest.mock import patch
import torch
import torch.nn.functional as F
from V3.continuity import source
from V3.late import support
from .tangent import conservative,count,sample,readout,render,dependencies as base
dependencies=['tangent.py',*base]

def illuminate(full,wide,raw,grid,void,amount,strength,limit):
    z,info=support.taper(wide,raw,grid,void,amount)
    # The camera still sees the upper strip of a sky or canopy as the horizontal crop ends.
    # A horizontal luminance trend is weak information, never mark this as observed texture.
    left=bool((grid[-1,...,0].mean()<0).item())
    f=full.flip(-1) if left else full
    sky=f[:,72:154,-96:].mean((1,2))
    if sky.mean()<-.2:return z,info
    band=f[:,176:432,-128:]
    low=F.avg_pool2d(band[None],(25,1),1,(12,0),count_include_pad=False)[0]
    rim=low[:,:,-32:].mean(-1)[:,:,None]
    back=low[:,:,:64].mean(-1)[:,:,None]
    trend=(rim-back).mean(0)
    y=torch.arange(256,device=f.device)[:,None]
    x=(grid[...,0].abs()*224-415.5).clamp_min(0)
    q=(x/80.).clamp(0.,1.)
    visible=sky[:,None,None]
    extend=rim+trend*q[:,None]
    extend=torch.minimum(extend,torch.maximum(visible,rim)).clamp(-1.,1.)
    w=void*q*((limit-y)/40.).clamp(0.,1.)*(trend.abs()/.22).clamp(0,1)*strength
    w[:4]=0.
    info.update(upper_direction='left' if left else 'right',prior=sky.tolist(),support_weight=w.sum((1,2)).tolist())
    return torch.lerp(z,extend,w[:,None]),info

def use(engine,driver,shot,extra,strength=.85,limit=100,policy=conservative):
    observe=source.observations
    cache={}
    def capture(*args):
        values=observe(*args)
        cache['full']=values[1]
        return values
    def tone(wide,*args):
        full=torch.as_tensor(cache['full'],device=wide.device).permute(2,0,1).float()/127.5-1
        return illuminate(full,wide,*args,strength,limit)
    with patch.object(source,'observations',capture):
        return render(engine,driver,shot,extra,policy,light=tone)

def condition(engine,driver,shot,extra):
    return use(engine,driver,shot,extra)
