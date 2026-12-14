"""Two-step speed control. Same input, anchor, tracks, readout and weights."""
from .exact import condition,readout,sample
from .exact import dependencies as original
dependencies=original+['exact.py']

def count(pose):
    return 2
