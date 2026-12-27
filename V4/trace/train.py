"""Prepare causal inputs for the second round. No optimizer, no future packets."""
from pathlib import Path
from unittest.mock import patch
import torch
from V3.common import sha,stamp,save,digest,read
from .worker import RUN
from . import probe
from .prior import priors

@torch.no_grad()
def run(model,scope='curves'):
    call=model.ctx.driver.predict
    cache={}
    def capture(*args,**kwargs):
        cache['shot']=call(*args,**kwargs)
        return cache['shot']
    keys=[*probe.LARGE,*(k for k in model.cases if k not in probe.LARGE and k.startswith('curve-'))]
    if scope=='original':keys=[k for k in model.cases if not k.startswith('curve-')]
    for k in keys:
        t=stamp()
        dst=RUN/'aux'/k
        if (dst/'state.json').exists():
            assert sha(dst/'state.pt')==read(dst/'state.json')['sha256']
            continue
        dst.mkdir(exist_ok=True,parents=True)
        if k in probe.LARGE:
            f=RUN/'wan'/k/'state.pt'
            assert sha(f)==read(f.with_name('probe.json'))['state_sha']
            data=torch.load(f,weights_only=True,map_location='cuda')
            shot=call(model.cases[k],seed=17)
            ref=read(probe.PREV/'region'/k/'result.json')
            assert digest(shot.feature)==ref['trace']['shared']['feature_used']
            assert digest(shot.depth_m)==ref['trace']['shared']['depth_sha256']
            assert digest(data['z'])==ref['trace']['source_sha256']
        else:
            with patch.object(model.ctx.driver,'predict',capture):
                data,ref=probe.observe(model,k)
            shot=cache.pop('shot')
        data.update(priors(model.ctx.engine,shot,data['z']))
        data['arrivals']=bool(ref['trace']['shared']['retrieval'].get('arrivals'))
        torch.save({name:x.cpu() if torch.is_tensor(x) else x for name,x in data.items()},dst/'state.pt')
        save(dst/'state.json',dict(sha256=sha(dst/'state.pt'),key=k,script=sha(Path(__file__)),
               prior=sha(Path(__file__).with_name('prior.py')),input=ref['input_sha256'],
               region=ref['rgb_sha256'],shared=ref['trace']['shared']['feature_used']))
        print('prior',k,round(stamp()-t,3),flush=True)
