"""The far field is dominated by rotation. Nearby road texture is supported by depth."""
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
def test(model, *, projection=False):
    data={}
    old=forecast.integrate
    def merge(net,d,mode):
        result,w,obj=old(net,d,mode)
        if not data:return result,w,obj
        # Interpolate across a band centred at the principal point. Do not
        # assume we have any support at disoccluded pixels.
        y=torch.arange(32,device=w.device).view(1,1,32,1)*8+3.5
        lower=((y-data['cy'])/48+.5).clamp(0,1)
        change=(.97-w).clamp_min(0)*(.65*data['wide']+.5*lower*data['inner'])
        change-=.4*(1-lower)*data['inner']*w
        change=change*(1-obj)
        delta=gate.flatten(d['z'])-gate.flatten(d['pred'])
        if projection:
            delta=torch.lerp(gate.mean3(delta),delta,lower)
        future=gate.flatten(result)+change*delta
        d['route']+='-horizon'
        return torch.cat([result[:,:,:1],future.transpose(0,1)[None].to(result)],2),w+change,obj
    with tangent.fast(model):
        old_draft=draft.replay
        def prepare(ctx,shot):
            out=old_draft(ctx,shot)
            if out[1]['retrieval']['tracking']['half']['enabled']:
                mask=out[3]
                data.update(cy=float(shot.K[1,2]),wide=gate.masks(mask['outside']&~mask['void']),
                            inner=1-gate.masks(mask['outside']))
            return out
        with patch.object(draft,'replay',prepare),patch.object(forecast,'integrate',merge):
            yield
fast=test
