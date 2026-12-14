from . import strata
from .strata import count,sample,readout,dependencies as sky
from .crossroad import approaching
from unittest.mock import patch
dependencies=['strata.py','crossroad.py',*sky]
original=strata.low
def reliable(full,wide,raw,grid,void,amount,strength,limit):
    f=full.flip(-1) if grid[-1,...,0].mean()<0 else full
    band=f[:,176:240]
    delta=abs(band[:,:,-32:].mean()-band[:,:,-128:-64].mean())
    if delta<.12:return strata.support.taper(wide,raw,grid,void,amount)
    return original(full,wide,raw,grid,void,amount,strength,limit)
def use(engine,driver,shot,extra,policy):
    with patch.object(strata,'low',reliable):
        return strata.run(engine,driver,shot,extra,policy=policy)
def condition(engine,driver,shot,extra):
    return use(engine,driver,shot,extra,approaching)
