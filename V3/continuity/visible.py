"""Separate visible central surfaces from the unsupported exterior of the central image."""
from .exact import sample,readout,count,dependencies as base
from . import source
from unittest.mock import patch
dependencies=['exact.py',*base]

def visible(x):
    # Alpha is the observed fraction, with no extrapolation beyond support.
    return x[...,404:408].mean(-1)[None,None].clamp(0,1)

def condition(engine,driver,shot,extra):
    with patch.object(source,'visibility',visible):
        return source.build(engine,driver,shot,'identity',extra)
