"""Split the background into coarse geometry and texture. No change to observed vehicle pixels after decode."""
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
def test(model, *, invert=False):
    data={}
    old=forecast.integrate
    def merge(net,d,mode):
        result,w,obj=old(net,d,mode)
        if not data:return result,w,obj
        # Follow the camera at coarse scale. Preserve observed texture if
        # projected draft and late prediction differ at fine scale.
        delta=gate.flatten(d['z'])-gate.flatten(d['pred'])
        low=gate.mean3(delta)
        high=delta-low
        if invert:low,high=high,low
        up=(.97-w).clamp_min(0)*(1-obj)
        down=w*(1-obj)
        side=.65*up*data['wide']
        damp=.25*down*data['inner']
        detail=.25*up*data['inner']
        future=gate.flatten(result)+side*delta-damp*low+detail*high
        d['route']+='-bands'+('-reverse' if invert else '')
        return torch.cat([result[:,:,:1],future.transpose(0,1)[None].to(result)],2),w+side-damp,obj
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
