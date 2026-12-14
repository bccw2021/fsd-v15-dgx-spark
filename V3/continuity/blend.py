"""Blend soft support and depth reliability in the latent condition, never in the output pixels."""
from .exact import sample,readout,count,dependencies as base
from . import source
from .visible import visible
from unittest.mock import patch
trust=source.visibility
dependencies=['exact.py','visible.py',*base]

def mix(x):
    return .5*(visible(x)+trust(x))

def condition(engine,driver,shot,extra):
    with patch.object(source,'visibility',mix):
        return source.build(engine,driver,shot,'identity',extra)
