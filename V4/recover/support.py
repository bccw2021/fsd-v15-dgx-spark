"""Bounded last-step background support for large turns, before the native decoder."""
from contextlib import contextmanager
from unittest.mock import patch
import torch
from V3.memory import gate
from V4.trace import predict as forecast
from . import tangent
from .tangent import policy
deps=['second.md','tangent.py',*tangent.deps]

def adjust(result,d,w,obj,band='all',strength=.5,scope='visible'):
    p=d['pose'][-1]
    if torch.rad2deg(torch.atan2(p[0,2],p[2,2])).abs()<=gate.LIMIT:
        return result,w,obj
    src=gate.flatten(d['z'])
    gen=gate.flatten(d['pred'])
    miss=gate.masks(d['void'])
    confidence={'visible':1-miss,'hidden':miss,'all':torch.ones_like(miss)}[scope]
    alpha=(.97-w).clamp_min(0)*strength*(1-obj)*confidence
    residual=src-gen
    if band=='low':residual=gate.mean3(residual)
    elif band!='all':raise ValueError(band)
    target=gate.flatten(result)+alpha*residual
    d['route']+='-'+band+'-'+scope
    return torch.cat((result[:,:,:1],target.transpose(0,1)[None].to(result)),2),w+alpha,obj

@contextmanager
def test(model,**kw):
    original=forecast.integrate
    def replace(net,d,mode):
        result,w,obj=original(net,d,mode)
        return adjust(result,d,w,obj,**kw)
    with tangent.fast(model),patch.object(forecast,'integrate',replace):
        yield
fast=test
