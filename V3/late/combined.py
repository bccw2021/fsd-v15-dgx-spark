"""Complement multi-view recovery with a weak row profile only deep inside a gap."""
from .horizon import forecast,count,sample,readout,motion,dependencies as prev
from .uncover import layer
dependencies=['uncover.py','horizon.py',*prev]
def condition(engine,driver,shot,extra):
    return forecast(engine,driver,shot,extra,motion,.4,layer)
