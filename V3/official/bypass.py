"""Diagnosis only. Feed the native uncorrected video to V3's denoiser.
Keep Depth Pro 2 geometry, camera adapter, local readout, noise and schedules fixed.
Never eligible for release: this control intentionally changes small-turn outputs.
"""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from V3.common import digest,read,sha
from V3.drive import replay_cases
from V3.continuity import source
from V3.reentry import predict,anchor
from .experiment import RUN,A
dependencies=[]

def infer(ctx,arm,key):
    row=next(r for r in replay_cases() if r['key']==key)
    prior=read(A/key/'result.json')
    code=predict.seal('anchor',anchor)
    assert prior['code']==code
    here=Path(__file__).parent
    code.update({'V3/official/'+n:sha(here/n) for n in ['experiment.py','worker.py','upstream.py','run.sh','PLAN.md','bypass.py']})
    orig=source.encode
    memo={}
    def grab(vae,clip):
        z=orig(vae,clip)
        memo['clean']=z
        return z
    def sample(engine,noise,condition,clip,controls,n):
        assert digest(condition)==prior['trace']['source_sha256']
        clean=memo['clean']
        assert digest(clean)==prior['trace']['shared']['source_initial_sha']
        assert digest(clean)!=digest(condition)
        return anchor.sample(engine,noise,clean,clip,controls,n)
    def condition(*args):
        z,info,*rest=anchor.condition(*args)
        info['ablation']='source_initial_sha used for denoising only; corrected source retained at readout'
        return z,info,*rest
    mod=SimpleNamespace(condition=condition,sample=sample,readout=anchor.readout,count=anchor.count)
    root=RUN/'diagnostics'
    with patch.object(source,'encode',grab),patch.object(predict,'RUN',root):
        steps=predict.predict(ctx.e,ctx.d,row,ctx.net,code,prior['tuning'],arm,ctx.extra,mod)
    p=root/arm/key
    meta=read(p/'result.json')
    for f in ('tuning','history','input_sha256','wide_sha256','draft_sha256','seed'):assert meta[f]==prior[f],f
    for f in ('camera_hashes','source_sha256','noise_sha256','clip_sha256','target_c2w_m','method'):
        assert meta['trace'][f]==prior['trace'][f],f
    assert meta['trace']['prior_latent_sha']!=prior['trace']['prior_latent_sha']
    return np.load(p/'rgb.npy'),{},dict(stage='causal V3',noncausal=False,seed=17,steps=steps,diagnostic_sha=sha(p/'result.json'),
           denoiser_source=meta['trace']['shared']['source_initial_sha'],readout_source=meta['trace']['source_sha256'],
           seconds=meta['seconds'],input_sha256=meta['input_sha256'],target_c2w_m=meta['trace']['target_c2w_m'])
