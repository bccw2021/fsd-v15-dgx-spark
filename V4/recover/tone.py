"""Restore only the neighbourhood average difference."""
from . import support
from .support import policy
deps=['support.py',*support.deps]
def fast(model):
    return support.test(model,band='low')
