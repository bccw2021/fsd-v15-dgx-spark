"""Reproject distant, nearly stationary occluded objects along the full camera arc."""
from . import daylight
from .daylight import count,sample,readout,dependencies as base
from .ranging import kinetic
from .tangent import conservative
dependencies=['daylight.py',*base]
def policy(t,p,z,meta,k,pose):
    # With three agreeing prior observations and negligible relative rotation,
    # recover the translation of the host vehicle even near crop exit.
    if len(t['history'])==3 and abs(p['deg_s'])<1.0 and z[0]>25:
        return kinetic(t,p,z,meta,k,pose)
    return conservative(t,p,z,meta,k,pose)
def condition(engine,driver,shot,extra):
    return daylight.use(engine,driver,shot,extra,policy)
