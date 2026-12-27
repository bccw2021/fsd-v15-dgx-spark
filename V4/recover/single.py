"""Do not boost the road twice. An arrival already raises the observed background weight."""
from contextlib import contextmanager
from unittest.mock import patch
import torch
from V3.memory import gate
from V4 import draft
from V4.trace import predict as forecast
from . import tangent
from .tangent import policy
deps=['second.md','tangent.py',*tangent.deps]

def merge_background(result,d,w,obj,wide,inner,cy):
    # V4.trace.target.integrate already adds 65% of the remaining source
    # weight on supported background when an arrival is present. Don't add
    # another road prior in that case. Keep the same foreground protection.
    if d['arrivals']:
        change=.65*wide*(.97-w).clamp_min(0)-.25*inner*w
        d['route']+='-entry'
    else:
        y=torch.arange(32,device=w.device).view(1,1,32,1)*8+3.5
        below=((y-cy)/32).clamp(0,1)
        change=(.97-w).clamp_min(0)*(.65*wide+.5*below*inner)-.25*(1-below)*inner*w
        d['route']+='-road'
    change=change*(1-obj)
    delta=gate.flatten(d['z'])-gate.flatten(d['pred'])
    future=gate.flatten(result)+change*delta
    return torch.cat([result[:,:,:1],future.transpose(0,1)[None].to(result)],2),w+change,obj

@contextmanager
def fast(model):
    data={}
    original=forecast.integrate
    def merge(net,d,mode):
        result,w,obj=original(net,d,mode)
        if not data:return result,w,obj
        return merge_background(result,d,w,obj,**data)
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
