"""Split the uncertainty with time squared, including the earlier interval."""
from . import temporal
from .temporal import policy
deps=['temporal.py',*temporal.deps]
def fast(model):
    return temporal.test(model,both=True)
