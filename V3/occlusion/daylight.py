"""Reject low contrast extrapolation. 0.2 normalized levels = 25.5 out of 255."""
from . import strata
from .strata import count,sample,readout,dependencies as sky
from unittest.mock import patch
dependencies=['strata.py',*sky]
original=strata.low
def supported(full,wide,raw,grid,void,amount,strength,limit):
    f=full.flip(-1) if grid[-1,...,0].mean()<0 else full
    band=f[:,176:240]
    change=band[:,:,-32:].mean()-band[:,:,-128:-64].mean()
    if change.abs()<.20:return strata.support.taper(wide,raw,grid,void,amount)
    return original(full,wide,raw,grid,void,amount,strength,limit)
def use(engine,driver,shot,extra,policy=strata.canopy.conservative):
    with patch.object(strata,'low',supported):
        return strata.run(engine,driver,shot,extra,policy=policy)
def condition(engine,driver,shot,extra):
    return use(engine,driver,shot,extra)
