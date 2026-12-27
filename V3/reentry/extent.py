"""Account for early truncation and uncertain aspect when following an edge entry."""
from unittest.mock import patch
import numpy as np
from V3.occlusion import entry,relative,stationary
from V3.occlusion.daylight import readout,sample,count
dependencies=[]

def locate(t,m,shot,meta):
    p=relative.relative(t,m,shot,meta)
    if not p:return None
    l,y,r,b,_=t['box']
    # A barely visible strip anchors one side, not a full-width detection.
    # Blend bearings in the same camera coordinate system as the proposal.
    k=shot.K
    theta=np.arctan(((l+r)/2-192-k[0,2])/k[0,0])
    x0,s0,_=entry.project(k,shot.poses_m,theta,m['range_prior'],0.,
                          m['forward_mps']*np.cos(theta),m['forward_mps'])
    x=np.asarray(p['centre_x'])
    margin=np.minimum(x,447-x)/(r-l)
    w=np.clip(margin+.5,0.,1.)
    w=w*w*(3-2*w)
    w*=min(1.,m['score']*np.sqrt(m['support_px']/((b-y)*8)))
    p.update(centre_x=(x0+w*(x-x0)).tolist(),scale=(s0+w*(p['scale']-s0)).tolist(),trust=w.tolist())
    return p

def condition(engine,driver,shot,extra):
    with patch.object(entry,'locate',locate):
        return entry.run(engine,driver,shot,extra,policy=stationary.policy)
