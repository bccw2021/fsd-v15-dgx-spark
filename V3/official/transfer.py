"""Causal replay: the unaltered V3 runner produces all 47 frozen artifacts.

Intercept the pre-UVE Wan latent in memory. Preserve the UVE-conditioned
FlashRender evaluation. The readout can also access the clean video encoding.
"""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from V3.common import ROOT,stamp,read,save,digest,sha
from V3.reentry import anchor,predict
from V3.drive import replay_cases
from V3.continuity import source
from V3.memory.gate import flatten,masks
from V3.codec import decode

HERE=Path(__file__).parent
RUN=ROOT/'runs/v3-official-20261214'
FROZEN=RUN/'frozen'
OLD=ROOT/'runs/v3-reentry-20261214'
def replay(ctx,arm,key,rule):
    cache={}
    old=source.encode
    def encode(vae,clip):
        z=old(vae,clip)
        cache['clean']=z
        return z
    def readout(net,z,orig,regions,pose,area,info):
        out,a=anchor.readout(net,z,orig,regions,pose,area,info)
        if a is None:return out,a
        assert digest(cache['clean'])==info['source_initial_sha']
        cache.update(raw=orig)
        y,weight=rule(a,cache['clean'],z,orig,regions,pose,area,info)
        assert y.shape==(2,16,32,56) and weight.shape==a.shape
        return torch.cat([orig[:,:,:1],y.transpose(0,1)[None].to(orig)],2),weight
    mod=SimpleNamespace(condition=anchor.condition,sample=anchor.sample,readout=readout,count=anchor.count)
    row=next(x for x in replay_cases() if x['key']==key)
    prior=read(OLD/'anchor'/key/'result.json')
    code=predict.seal('anchor',anchor)
    assert code==prior['code']
    code.update({'V3/official/'+n:sha(HERE/n) for n in ['experiment.py','worker.py','upstream.py','run.sh','transfer.py','PLAN.md',arm+'.py']})
    with patch.object(source,'encode',encode),patch.object(predict,'RUN',FROZEN):
        steps=predict.predict(ctx.e,ctx.d,row,ctx.net,code,prior['tuning'],arm,ctx.extra,mod)
    out=FROZEN/arm/key
    meta=read(out/'result.json')
    for field in ('input_sha256','wide_sha256','draft_sha256','history','seed'):
        assert meta[field]==prior[field],field
    for field in ('source_sha256','noise_sha256','clip_sha256','camera_hashes','prior_latent_sha','target_c2w_m'):
        assert meta['trace'][field]==prior['trace'][field],field
    extra={}
    if steps==2:
        assert meta['rgb_sha256']==prior['rgb_sha256']
    elif 'raw' in cache and arm=='clean':
        extra['raw']=decode(ctx.e.vae,cache['raw'])
        extra['clean']=decode(ctx.e.vae,cache['clean'])
    shots=list((FROZEN/arm).glob('*/result.json'))
    if len(shots)==47:
        keys=[r['key'] for r in replay_cases()]
        steps={k:read(FROZEN/arm/k/'result.json')['trace']['method']['steps'] for k in keys}
        save(FROZEN/(arm+'-complete.json'),dict(keys=keys,code=code,tuning=prior['tuning'],arm=arm,steps=steps,peak_bytes=torch.cuda.max_memory_allocated()))
    return np.load(out/'rgb.npy'),extra,dict(stage='causal V3',noncausal=False,seed=17,seconds=meta['seconds'],
        input_sha256=meta['input_sha256'],target_c2w_m=meta['trace']['target_c2w_m'],frozen_sha=sha(out/'result.json'))
