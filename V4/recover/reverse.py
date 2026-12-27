"""Separate a prior on colour from a prior on texture."""
from . import bands
from .bands import policy
deps=['bands.py',*bands.deps]
def fast(model):
    return bands.test(model,invert=True)
