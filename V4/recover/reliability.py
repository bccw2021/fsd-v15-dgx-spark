"""Use prior dominance, not a clip name, to decide whether high frequencies need more support."""
from contextlib import contextmanager
from unittest.mock import patch
import torch
from V3.memory import gate
from V4 import draft
from V4.trace import predict as forecast
from . import tangent
from .tangent import policy
deps=['second.md','tangent.py',*tangent.deps]

def compensate(result,d,w,obj,outer,inner):
    # Apply additional source detail only where the forecast is otherwise
    # dominated by synthesis. If the draft already dominates, release a
    # quarter of its background contribution to avoid double projection.
    detail=bool(w.mean()<.5)
    delta=gate.flatten(d['z'])-gate.flatten(d['pred'])
    if detail:
        lo=gate.mean3(delta)
        side=.65*(.97-w).clamp_min(0)*(1-obj)*outer
        down=.25*w*(1-obj)*inner
        up=.25*(.97-w).clamp_min(0)*(1-obj)*inner
        future=gate.flatten(result)+side*delta-down*lo+up*(delta-lo)
        coarse=w+side-down
    else:
        change=(.65*outer*(.97-w).clamp_min(0)-.25*inner*w)*(1-obj)
        future=gate.flatten(result)+change*delta
        coarse=w+change
    d['route']+='-detail' if detail else '-release'
    return torch.cat([result[:,:,:1],future.transpose(0,1)[None].to(result)],2),coarse,obj

@contextmanager
def fast(model):
    data={}
    original=forecast.integrate
    def merge(net,d,mode):
        result,w,obj=original(net,d,mode)
        if not data:return result,w,obj
        return compensate(result,d,w,obj,**data)
    with tangent.fast(model):
        old=draft.replay
        def prepare(ctx,shot):
            out=old(ctx,shot)
            if out[1]['retrieval']['tracking']['half']['enabled']:
                mask=out[3]
                data.update(outer=gate.masks(mask['outside']&~mask['void']),inner=1-gate.masks(mask['outside']))
            return out
        with patch.object(draft,'replay',prepare),patch.object(forecast,'integrate',merge):
            yield
