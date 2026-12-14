"""Keep the old path on clipped shapes, direction reversals or no recent displacement."""
from .extent import expand,build,count,sample,readout
from .movement import velocity
import numpy as np
dependencies=['movement.py','extent.py']

def motion(tr,ts,k,pose,p):
    vy=velocity(tr,ts)
    # Demand a recent velocity. Do not predict pitch from a stale observation.
    if tr['history'][0]['lag']!=1 or not vy[0] or np.any(vy*vy[0]<0):return p
    return expand(tr,ts,k,pose,p)

def condition(engine,driver,shot,extra):
    return build(engine,driver,shot,extra,motion)
