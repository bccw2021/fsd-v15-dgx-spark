"""Microbenchmarks on actual activations of a frozen driving clip."""
from statistics import median
import torch
import torch.nn.functional as F
from V3.common import save,read,sha,digest,stamp
from V4.trace.predict import forecast
from .worker import RUN

def test(name,f,ref):
    out=f()
    exact=torch.equal(out,ref)
    gap=float((out.float()-ref.float()).abs().max())
    count=int((out!=ref).sum())
    times=[]
    for i in range(6):
        t=stamp()
        for _ in range(4):out=f()
        times.append((stamp()-t)*250)
    d=dict(name=name,ms=median(times),series=times,exact=bool(exact),maximum=gap,changed=count)
    print(name,round(d['ms'],3),exact,count,gap,flush=True)
    return d

@torch.no_grad()
def run(model,*args):
    if args:
        from .timing import run as timed
        return timed(model,*args)
    dit=model.ctx.engine.dit
    fc=dit.blocks[8].ffn[2]
    cache=[]
    hook=fc.register_forward_hook(lambda m,inputs,out:cache.append((inputs[0],out)))
    try:
        meta,*_=forecast(model,model.cases['tr2'],'adaptive')
    finally:hook.remove()
    x,ref=cache[0]
    w,b=fc.weight,fc.bias
    print('real',x.shape,x.stride(),x.dtype,w.shape,w.stride(),w.dtype,b.dtype,ref.dtype,flush=True)
    a=x.view(-1,x.shape[-1])
    z=ref.view(-1,w.shape[0])
    p=w.T.contiguous()
    funcs={'linear':lambda:fc(x).view_as(z),'packed':lambda:torch.addmm(b,a,p),
           'mm':lambda:torch.mm(a,w.T)+b,
           'transpose':lambda:torch.addmm(b[:,None],w,a.T).T.contiguous(),
           'bmm':lambda:torch.bmm(x,w.T[None])[0]+b,
           'rows':lambda:torch.cat([F.linear(part,w,b) for part in a.chunk(2)]),
           'cols':lambda:torch.cat([F.linear(a,wi,bi) for wi,bi in zip(w.chunk(2),b.chunk(2))],-1),
           'rows4':lambda:torch.cat([F.linear(part,w,b) for part in a.chunk(4)]),
           'bias_full':lambda:torch.addmm(b.expand_as(z),a,w.T)}
    tests=[test(name,fn,z) for name,fn in funcs.items()]
    save(RUN/'linear.json',dict(activation=digest(x),dtype=str(x.dtype),shape=list(x.shape),output=digest(z),tests=tests,
          key='tr2',cutoff=meta['cutoff'],script=sha(__file__)))
