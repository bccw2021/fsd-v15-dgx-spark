"""Development-only decoding. Saved predictions are never used in formal generation."""
from pathlib import Path
import torch
import numpy as np
from V3.common import read,save,sha,digest
from V3.codec import decode
from .target import integrate
from .worker import RUN
from .probe import LARGE

@torch.no_grad()
def develop(model,scope,*names):
    if scope not in ('curves','large','original'):raise ValueError(scope)
    ks=[k for k in model.cases if k.startswith('curve-')==(scope!='original')]
    if scope=='large':ks=LARGE
    elif scope=='curves':ks=[*LARGE,*(k for k in ks if k not in LARGE)]
    files=[Path(__file__).with_name(n+'.py') for n in ('target','develop','guidance','prior')]
    if any(n not in ('project','balance','detail') for n in names):
        files.append(Path(__file__).with_name('refine.py'))
    code={str(p.name):sha(p) for p in files}
    for k in ks:
        dst=RUN/'aux'/k
        info=read(dst/'state.json')
        assert info['sha256']==sha(dst/'state.pt')
        d=torch.load(dst/'state.pt',weights_only=True,map_location='cuda')
        for mode in names:
            f=RUN/('dev_'+mode)/k
            if (f/'check.json').exists():
                assert read(f/'check.json')['code']==code
                continue
            f.mkdir(exist_ok=True,parents=True)
            pred,w,obj=integrate(model.gate,d,mode)
            assert torch.equal(pred[:,:,:1],d['pred'][:,:,:1]) and torch.isfinite(pred).all()
            rgb=decode(model.ctx.engine.vae,pred)
            np.save(f/'rgb.npy',rgb)
            save(f/'check.json',dict(rgb=digest(rgb),latent=digest(pred),key=k,state=info['sha256'],
                       weight=float(w.mean()),footprint=float(obj.sum()),code=code))
        print('screen',k,names,flush=True)
