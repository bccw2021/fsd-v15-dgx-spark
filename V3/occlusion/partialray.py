"""Use actual measured angular velocity for slivers. No assumed extra radial velocity."""
import numpy as np
from unittest.mock import patch
from . import entry
from .entry import dependencies as base,readout,count,sample
dependencies=['entry.py',*base]
old=entry.locate
def ray(t,m,shot,meta):
    p=old(t,m,shot,meta)
    if p is None:return None
    l,y,r,b,_=t['box']
    k=shot.K
    yaw=np.arctan2(shot.poses_m[1:,0,2],shot.poses_m[1:,2,2])
    theta=np.arctan(((l+r)/2-192-k[0,2])/k[0,0])
    angle=theta+np.deg2rad(m['omega_deg_s'])*np.arange(1,9)/10-yaw
    # Limited perspective scaling: combine the radial hypothesis and fixed distance.
    x=k[0,2]+k[0,0]*np.tan(angle)
    sc=np.cos(theta)/np.cos(angle)
    m['model']='angular velocity, depth change half-weight'
    return dict(centre_x=x.tolist(),scale=((sc+p['scale'])*.5).tolist())
def condition(engine,driver,shot,extra):
    with patch.object(entry,'locate',ray):
        return entry.run(engine,driver,shot,extra)
