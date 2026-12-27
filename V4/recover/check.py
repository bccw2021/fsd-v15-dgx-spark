"""GPU event breakdown for the original adaptive forecast. No synthetic tensors."""
from collections import defaultdict
from contextlib import ExitStack
from unittest.mock import patch
import torch
from V3.common import save,read,sha,digest,stamp
from V3.continuity import rotary
from V4.trace.predict import forecast
from V4.trace.worker import RUN as PREV
from .worker import RUN

def event():
    t=torch.cuda.Event(enable_timing=True)
    t.record()
    return t

def measure(model,key):
    e=model.ctx.engine
    intervals=defaultdict(list)
    def row(k,fn):
        def f(*args,**kw):
            a=event()
            val=fn(*args,**kw)
            intervals[k].append((a,event()))
            return val
        return f
    with ExitStack() as stack:
        def watch(m,n):
            stack.enter_context(patch.object(m,'forward',row(n,m.forward)))
        for b in e.dit.blocks:
            watch(b,'block')
            for name in ('norm1','norm2','norm3','gate','ffn','cross_attn'):
                watch(getattr(b,name),name)
            for j,sub in enumerate(b.ffn):watch(sub,'ffn.'+str(j))
            sa=b.self_attn
            for name in ('norm_q','norm_k','q','k','v','o','attn','rope_phase_qk','rope_phase_vo'):
                watch(getattr(sa,name),'self.'+name)
            for name in ('norm_q','norm_k','norm_k_img','attn','q','k','k_img','o'):
                watch(getattr(b.cross_attn,name),'cross.'+name)
        for name in ('matrices','rotate','model_fn_wan_video'):
            stack.enter_context(patch.object(rotary,name,row(name,getattr(rotary,name))))
        meta,_,rgb,_,_=forecast(model,model.cases[key],'adaptive')
    stamp()
    assert digest(rgb)==read(PREV/'adaptive'/key/'result.json')['rgb_sha256']
    return dict(key=key,sha=digest(rgb),steps=meta['steps'],observed_s=meta['seconds'],
                timings={k:dict(ms=sum(a.elapsed_time(b) for a,b in v),calls=len(v)) for k,v in intervals.items()})

def run(model,*args):
    keys=args or ('tr2',)
    forecast(model,model.cases[keys[0]],'adaptive')
    save(RUN/'profile-ffn.json',dict(warmup=keys[0],code=sha(__file__),rows=[measure(model,k) for k in keys]))
