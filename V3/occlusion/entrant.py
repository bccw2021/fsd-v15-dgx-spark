"""Introduce the new motion hypothesis gradually as the vehicle enters the camera."""
from . import entry
from .relative import relative,readout,sample,count,dependencies as base
from unittest.mock import patch
import numpy as np
dependencies=['relative.py',*base]

def dynamic(t,m,shot,meta):
    p=relative(t,m,shot,meta)
    if p is None:return
    k=shot.K
    x0,_,x1,_,_=t['box']
    phi=np.arctan(((x0+x1)*.5-192-k[0,2])/k[0,0])
    yaw=np.arctan2(shot.poses_m[1:,0,2],shot.poses_m[1:,2,2])
    angle=phi-yaw
    u=k[0,2]+k[0,0]*np.tan(angle)
    s=np.cos(phi)/np.cos(angle)
    c=np.asarray(p['centre_x'])
    # Uncertain slivers get a smooth two-width transition to dynamic projection.
    w=np.clip(np.minimum(447.-c,c)/(2*(x1-x0)),0.,1.)
    w=w*w*(3.-2.*w)
    m.update(weight=w.tolist())
    return dict(centre_x=((1-w)*u+w*c).tolist(),scale=((1-w)*s+w*np.array(p['scale'])).tolist())
def condition(engine,driver,shot,extra):
    with patch.object(entry,'locate',dynamic):
        return entry.run(engine,driver,shot,extra)
