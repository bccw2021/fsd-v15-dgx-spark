"""Trust the renderer more in the central region where perspective shifts."""
from . import periphery
from .periphery import policy
deps=['periphery.py',*periphery.deps]
def fast(model):
    return periphery.test(model,center=.25)
