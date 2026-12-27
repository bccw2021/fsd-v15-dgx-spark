"""Cheap development comparison. Decode a frozen replay, no end-to-end timing claim."""
from pathlib import Path
import numpy as np
import torch
from V3.common import sha,digest,save,stamp,read
from V3.codec import decode
from .worker import RUN
from .probe import LARGE
from .guidance import guide

@torch.no_grad()
def run(model,scope,*names):
    if scope=="paired":
        from .replay import measure
        return measure(model,*names)
    if scope.startswith("dev-"):
        from .develop import develop
        return develop(model,scope[4:],*names)
    for k in LARGE if scope=='large' else model.cases:
        state=RUN/'wan'/k
        assert sha(state/'state.pt')==read(state/'probe.json')['state_sha']
        d=torch.load(state/'state.pt',weights_only=True,map_location='cuda')
        for name in names:
            dst=RUN/name/k
            if (dst/'check.json').is_file():continue
            dst.mkdir(exist_ok=True,parents=True)
            t=stamp()
            if name.startswith('dev_'):
                from .target import integrate
                out,w,h=integrate(model.gate,d,name[4:])
            else:
                out,w,h=guide(model.gate,d['z'],d['pred'],d['area'],d['pose'],d['void'],name)
            assert torch.equal(out[:,:,:1],d['pred'][:,:,:1])
            rgb=decode(model.ctx.engine.vae,out)
            dt=stamp()-t
            np.save(dst/'rgb.npy',rgb)
            save(dst/'check.json',dict(mode=name,key=k,rgb=digest(rgb),latent=digest(out),seconds=dt,
                state=sha(state/'state.pt'),weight=float(w.mean()),footprint=float(h.sum()),
                code=sha(Path(__file__)),guide=sha(Path(__file__).with_name('guidance.py'))))
            print('diagnostic',k,name,round(float(w.mean()),4),round(dt,3),flush=True)
