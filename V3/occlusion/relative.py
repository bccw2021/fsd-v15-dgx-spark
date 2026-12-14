"""Object from one short correspondence. Marginalize closing speed with a weak prior."""
from . import entry
from .entry import dependencies as base,readout,count,sample
from unittest.mock import patch
import numpy as np
dependencies=['entry.py',*base]
old=entry.locate
def relative(t,m,shot,meta):
    p=old(t,m,shot,meta)
    if p is None:return None
    l,y,r,b,_=t['box']
    k=shot.K
    phi=np.arctan(((l+r)/2-192-k[0,2])/k[0,0])
    d=m['range_prior']
    speed=m['forward_mps']
    closing=.5*(speed*np.cos(phi)+13.)
    x,scale,_=entry.project(k,shot.poses_m,phi,d,np.deg2rad(m['omega_deg_s']),closing,speed)
    m.update(model='relative',closing_prior_mps=float(closing))
    return dict(centre_x=x.tolist(),scale=scale.tolist())
def condition(engine,driver,shot,extra):
    with patch.object(entry,'locate',relative):
        return entry.run(engine,driver,shot,extra)
