"""Treat new native-cadence confirmations as object support, not scene confidence."""
from contextlib import contextmanager
from unittest.mock import patch
import torch
from V4 import draft
from V4.trace import predict as forecast
from V3.continuity import transport
from . import tangent
from .tangent import policy

deps=['tangent.py',*tangent.deps]

@contextmanager
def isolate(model):
    # Record exactly the native short-track masks used in the draft.
    old=forecast.integrate
    place=transport.place
    state={}
    def record(t,p,k,x,y):
        grid,alpha=place(t,p,k,x,y)
        if 'half_rate_deg_s' in p:
            support=torch.nn.functional.avg_pool2d(alpha[:,None],8).view(2,4,32,56).amax(1,keepdim=True)
            state['mask']=torch.maximum(state.get('mask',support),support)
        return grid,alpha
    def transform(net,d,mode):
        if 'mask' in state:
            d.update(arrivals=state['original'],area=torch.maximum(d['area'],state['mask']))
        return old(net,d,mode)
    with tangent.fast(model):
        replay=draft.replay
        def prepare(ctx,shot):
            out=replay(ctx,shot)
            items=out[1]['retrieval'].get('arrivals',[])
            state['original']=any('native_frames' not in item['match'] for item in items)
            if any('native_frames' in item['match'] for item in items):assert 'mask' in state
            return out
        # movement.place is the normal vertical displacement wrapper on big turns.
        from V3.late import movement
        with patch.object(movement,'original_place',record),patch.object(draft,'replay',prepare),patch.object(forecast,'integrate',transform):
            yield
fast=isolate
