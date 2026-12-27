"""Use triangulated parked cars and relative edge-entry motion together."""
from unittest.mock import patch
from V3.occlusion import entry,relative,stationary
from V3.occlusion.daylight import readout,sample,count
dependencies=[]

def condition(engine,driver,shot,extra):
    with patch.object(entry,'locate',relative.relative):
        return entry.run(engine,driver,shot,extra,policy=stationary.policy)
