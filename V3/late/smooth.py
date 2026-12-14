"""Continuous velocity: no mid-clip switch between extrapolation models."""
import numpy as np
from .approach import radial,run,sample,readout,count,dependencies as prev
dependencies=['approach.py',*prev]
def uniform(tr,ts,k,pose,p):
    p=radial(tr,ts,k,pose,p)
    if 'range_gain' not in p:return p
    # Apply one consistent translation to a verified approaching object.
    l,_,r,_,_=tr['box']
    dt=np.arange(1,9)/10.
    x=(l+r)/2-192+np.median(p['measured_px_s'])*dt
    base=np.asarray(p['centre_x'])-p['transverse_px']
    p.update(centre_x=x.tolist(),transverse_px=(x-base).tolist())
    return p

def condition(engine,driver,shot,extra):
    return run(engine,driver,shot,extra,uniform,.7)
