"""Native-cadence confirmation at large turns. The original history tensor is unchanged."""
from contextlib import contextmanager
from unittest.mock import patch
from V4 import draft
from . import half
from .linear import optimize
from .motion import crossing_policy as policy

deps=['linear.py','half.py']

@contextmanager
def fast(model):
    inner=draft.replay
    def replay(ctx,shot):
        with half.apply(shot) as info:
            out=inner(ctx,shot)
        tr=out[1]['retrieval']['tracking']
        tr['seconds']+=info['seconds']
        tr['half']=info
        return out
    with optimize(model),patch.object(draft,'replay',replay):
        yield
