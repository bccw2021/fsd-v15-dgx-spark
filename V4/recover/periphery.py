"""Protect motion. Use actual wide-view coverage to keep detail at the edge."""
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
def test(model,center=0.,outer=.65):
    saved={}
    old=forecast.integrate
    def merge(net,d,mode):
        result,w,obj=old(net,d,mode)
        if 'outer' not in saved:return result,w,obj
        # Per latent cell: fraction of past evidence outside the central
        # image. Avoid using the background where a tracked car is expected.
        visible=saved['outer']
        alpha=outer*visible*(.97-w).clamp_min(0)
        alpha-=center*saved['inner']*w
        alpha=alpha*(1-obj)
        future=gate.flatten(result)+alpha*(gate.flatten(d['z'])-gate.flatten(d['pred']))
        d['route']+='-periphery'
        return torch.cat([result[:,:,:1],future.transpose(0,1)[None].to(result)],2),w+alpha,obj
    with tangent.fast(model):
        old_draft=draft.replay
        def prepare(ctx,shot):
            out=old_draft(ctx,shot)
            if out[1]['retrieval']['tracking']['half']['enabled']:
                mask=out[3]
                saved['outer']=gate.masks(mask['outside']&~mask['void'])
                saved['inner']=1-gate.masks(mask['outside'])
            return out
        with patch.object(draft,'replay',prepare),patch.object(forecast,'integrate',merge):
            yield
fast=test
