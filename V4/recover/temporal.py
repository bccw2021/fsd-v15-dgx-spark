"""Short-horizon draft support plus release to the renderer as projected error accumulates."""
from contextlib import contextmanager
from unittest.mock import patch
import torch
from V3.memory import gate
from V4 import draft
from V4.trace import predict as forecast
from . import tangent
from .tangent import policy
deps=['second.md','tangent.py',*tangent.deps]

@contextmanager
def test(model, *, both=False):
    data={}
    old=forecast.integrate
    def merge(net,d,mode):
        result,w,obj=old(net,d,mode)
        if not data:return result,w,obj
        # At short horizons more source pixels remain reliable. A moving
        # monocular camera progressively loses unoccluded static support.
        dt=w.new_tensor([.5,1.]).view(2,1,1,1)
        wide=.65*data['wide']*(.97-w).clamp_min(0)
        short=(.97-w).clamp_min(0)*(1-dt)
        late=w*(dt.square() if both else (dt*2-1))*.4
        change=(wide+(short-late)*data['inner'])*(1-obj)
        delta=gate.flatten(d['z'])-gate.flatten(d['pred'])
        future=gate.flatten(result)+change*delta
        d['route']+='-temporal'
        return torch.cat([result[:,:,:1],future.transpose(0,1)[None].to(result)],2),w+change,obj
    with tangent.fast(model):
        old_draft=draft.replay
        def prepare(ctx,shot):
            out=old_draft(ctx,shot)
            if out[1]['retrieval']['tracking']['half']['enabled']:
                mask=out[3]
                data.update(wide=gate.masks(mask['outside']&~mask['void']),inner=1-gate.masks(mask['outside']))
            return out
        with patch.object(draft,'replay',prepare),patch.object(forecast,'integrate',merge):
            yield
fast=test
