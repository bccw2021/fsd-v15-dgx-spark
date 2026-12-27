"""Separate centre displacement from a poorly supported size change."""
from . import radial
from .radial import policy
deps=['radial.py',*radial.deps]
def fast(model):
    return radial.test(model,size=False)
