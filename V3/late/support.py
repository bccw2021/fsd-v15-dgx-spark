"""Separate weak colour continuation from re-observation of a vacated background."""
from unittest.mock import patch
import torch
from . import horizon,uncover
from .combined import forecast,count,sample,readout,motion,dependencies as prev
dependencies=['combined.py',*prev]
initial=horizon.tone
reveal=uncover.fill_background

def taper(wide,raw,grid,void,amount):
    # Prefer the nearest valid measurement in a one-patch seam, then
    # attenuate the predicted chromatic bias in the far unsupported region.
    distance=(grid[...,0].abs()*224.-415.5).clamp_min(0.)
    weight=((distance-16.)/48.).clamp(0.,1.)*amount
    return initial(wide,raw,grid,void,weight)

def coherent(raw,erase,wide,shot,meta,record):
    z,mask=reveal(raw,erase,wide,shot,meta,record)
    # Sparse points from a mostly hidden object do not establish a background.
    if mask.sum()<.1*erase[4:].sum():
        return uncover.diffuse(erase,raw),mask & False
    return z,mask

def run(engine,driver,shot,extra,policy,amount,light=taper):
    with patch.object(horizon,'tone',light),patch.object(uncover,'fill_background',coherent):
        return forecast(engine,driver,shot,extra,policy,amount,uncover.layer)
def condition(engine,driver,shot,extra):
    return run(engine,driver,shot,extra,motion,.7)
