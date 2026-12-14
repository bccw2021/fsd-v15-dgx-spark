"""Export the local, hash-pinned training record without numpy time scalars."""
import torch, numpy as np
from V3.common import read,save,sha,digest
from .paths import RUN

ROOT=RUN/'fit'
HASH={'adapter.pt':'9a81e058be416a98bd3e82737f798e3eb33bc370a203c6daf4472d7df3dade23',
      'resume.pt':'951aa6c547ad280b7e2d9b4942491fc40a009d7c60939a2ec9c6daa7448a4405'}

def local_scalars():
    assert all(sha(ROOT/f)==h for f,h in HASH.items())
    return torch.serialization.safe_globals([np._core.multiarray.scalar,np.dtype,type(np.dtype(np.float64))])


def same(a,b):
    if torch.is_tensor(a):
        assert a.dtype==b.dtype and torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for name in a:same(a[name],b[name])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):same(x,y)
    else:assert a==b


def convert():
    with local_scalars():
        params,resume=[torch.load(ROOT/f,map_location='cpu',weights_only=True) for f in HASH]
    same(params,resume)
    assert params['step']==64 and params['epoch']==1
    assert params['config']==read(ROOT/'config.json')
    log=read(ROOT/'steps.json')
    same(params['history'],log)
    dest=ROOT/'portable.pt'
    if not dest.exists():torch.save(dict(params,history=log),dest)
    after=torch.load(dest,map_location='cpu',weights_only=True)
    same(params,after)
    report=dict(native=HASH,portable=sha(dest),steps=after['step'],epoch=after['epoch'],
                parameter_sha256={n:digest(v) for n,v in after['model'].items()},optimizer_identical=True,rng_identical=True)
    save(ROOT/'conversion.json',report)
    print('portable',report['portable'],'step',report['steps'])
if __name__=='__main__':convert()
