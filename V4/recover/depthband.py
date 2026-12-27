"""Trust the renderer near the skyline and the depth-warped texture on the road."""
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
def test(model, *, floor=True):
    data={}
    original=forecast.integrate
    def merge(net,d,mode):
        result,w,obj=original(net,d,mode)
        if not data:return result,w,obj
        # Perspective: the projected horizon separates mostly rotational
        # sky motion from ground approaching the camera. Clip the transition.
        y=torch.arange(32,device=w.device).view(1,1,32,1)*8+3.5
        below=((y-data['cy'])/32).clamp(0,1)
        side=.65*data['wide']
        trust=side+.5*below*data['inner'] if floor else side
        change=(.97-w).clamp_min(0)*trust-.25*(1-below)*data['inner']*w
        change=change*(1-obj)
        delta=gate.flatten(d['z'])-gate.flatten(d['pred'])
        future=gate.flatten(result)+change*delta
        d['route']+='-depthband'
        return torch.cat([result[:,:,:1],future.transpose(0,1)[None].to(result)],2),w+change,obj
    with tangent.fast(model):
        old=draft.replay
        def prepare(ctx,shot):
            out=old(ctx,shot)
            if out[1]['retrieval']['tracking']['half']['enabled']:
                mask=out[3]
                data.update(cy=float(shot.K[1,2]),wide=gate.masks(mask['outside']&~mask['void']),
                            inner=1-gate.masks(mask['outside']))
            return out
        with patch.object(draft,'replay',prepare),patch.object(forecast,'integrate',merge):
            yield
fast=test
