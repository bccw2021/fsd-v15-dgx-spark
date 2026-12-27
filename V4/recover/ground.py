"""Limit upper-field corrections to low spatial frequencies."""
from . import horizon
from .horizon import policy
deps=['horizon.py',*horizon.deps]
def fast(model):
    return horizon.test(model,projection=True)
