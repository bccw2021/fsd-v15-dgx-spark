"""One-request inference and 47-window regeneration. Never opens development or target packets."""
import os
import re
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from V3.common import ROOT, read, save, sha, stamp, digest
from V3.drive import replay_cases
from V3.memory import gate
from V3.occlusion import layers
from V3.flash import ADAPTER
from V4.predict import sources, OLD
from V4 import draft
from V4.region import predict as impl
from V4.region.replay import _LOCK
from .worker import RUN
from .prior import priors
from .target import integrate


def code_files(mode):
    code=sources(False)
    names=['PLAN.md','plans2.md','worker.py','run.sh','predict.py','target.py','guidance.py','prior.py']
    if mode not in ('balance','project','detail'):names.extend(['refine.py','plans3.md'])
    deps=[Path(__file__).with_name(n) for n in names]
    deps.extend(ROOT/'V4/region'/n for n in ('predict.py','control.py','worker.py','replay.py'))
    deps.extend([gate.CKPT,ADAPTER,impl.WEIGHT,ROOT/'V3/memory/gate.py',ROOT/'V3/occlusion/layers.py'])
    return {**code,**{str(p.relative_to(ROOT)):sha(p) for p in deps}}


@torch.no_grad()
def forecast(model,source,mode):
    from .refine import texture
    # All bindings are request-local. Project exactly once with the original
    # geometry. Save the moving-foreground channel *before* draft.build discards it.
    buf={}
    mix=layers.order_mix
    replay=draft.replay
    sample=impl.sample

    def track(raw,items):
        result=mix(raw,items)
        buf['area']=result[1]
        return result

    def prepare(ctx,shot):
        result=replay(ctx,shot)
        z,shared=result[:2]
        buf.update(priors(ctx.engine,shot,z))
        buf.update(corners=texture(shot.rgb),fx=float(shot.K[0,0]))
        buf['pose']=torch.as_tensor(shot.poses_m,device=z.device,dtype=torch.float64)
        buf['arrivals']=bool(shared['retrieval'].get('arrivals'))
        return result

    def sample_target(e,net,noise,z,clip,camera,steps,masks,spatial):
        base,method,stages=sample(e,net,noise,z,clip,camera,steps,masks,spatial)
        buf.setdefault('area',torch.zeros_like(stages[-1][1]))
        buf.update(z=z,pred=base,void=masks['void'],gates=stages[-1][1])
        result,w,h=integrate(model.gate,buf,mode)
        assert torch.equal(result[:,:,:1],base[:,:,:1]) and torch.isfinite(result).all()
        buf.update(weight=w,footprint=h,output=result)
        return result,method,stages

    with _LOCK, patch.object(layers,'order_mix',track),patch.object(draft,'replay',prepare), \
         patch.object(impl,'sample',sample_target):
        meta,driver,files,masks=impl.predict(model.ctx,model.net,source)
    trace=meta['trace']
    trace['regional_control']=trace.pop('control')
    control=dict(mode=mode,order='last target integration before direct Wan decode',
                 arrivals=buf['arrivals'],base_latent=digest(buf['pred']),
                 current_sha=digest(buf['output'][:,:,:1]),current_before=digest(buf['pred'][:,:,:1]),
                 native_sha=digest(buf['z']),output=digest(buf['output']),
                 static_void=digest(buf['void']),weight_mean=float(buf['weight'].mean()),
                 area_sum=float(buf['area'].sum()),changes=int((buf['output']!=buf['pred']).sum()))
    control.update(corners=buf['corners'],fx=buf['fx'],route=buf.get('route',mode),gain=buf.get('gain',1.))
    trace['control']=control
    assert control['output']==trace['latent_sha256'] and control['native_sha']==trace['source_sha256']
    fields={k:buf[k].cpu().numpy() for k in ('footprint','weight','area','residual','visibility')}
    return meta,driver,files['rgb'],fields,masks


def one(model,row,mode,code):
    key=row['key']
    dst=RUN/mode/key
    if dst.is_dir():
        meta=read(dst/'result.json')
        assert meta['code']==code and digest(np.load(dst/'rgb.npy'))==meta['rgb_sha256']
        assert sha(dst/'driver.json')==meta['driver_sha256'] and sha(dst/'signals.npz')==meta['signals_sha256']
        return
    meta,driver,rgb,fields,masks=forecast(model,row['source'],mode)
    # Reference *hashes* are checked after finishing the forecast only.
    old=read(OLD/key/'result.json')
    assert meta['key']==key and meta['cutoff']==row['anchor']
    for k in ('draft_sha256','input_sha256','wide_sha256','history'):assert meta[k]==old[k]
    for k in ('camera_hashes','method','target_c2w_m','noise_sha256','clip_sha256'):
        assert meta['trace'][k]==old['trace'][k]
    assert meta['trace']['source_sha256']==old['trace']['shared']['source_initial_sha']
    with np.load(OLD/key/'masks.npz') as f:
        for k,v in masks.items():assert np.array_equal(v.cpu().numpy(),f[k])
    meta.update(arm=mode,route=row['route'],code=code)
    dst.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        p=Path(tmp)/key
        p.mkdir()
        save(p/'driver.json',driver)
        np.save(p/'rgb.npy',rgb)
        np.savez_compressed(p/'signals.npz',**fields)
        meta.update(driver_sha256=sha(p/'driver.json'),signals_sha256=sha(p/'signals.npz'))
        save(p/'result.json',meta)
        os.rename(p,dst)
    print(mode,key,round(meta['seconds']['total'],3),'s',flush=True)


def run(model,mode):
    if not re.fullmatch('[a-z][a-z0-9_]*',mode):raise ValueError(mode)
    code=code_files(mode)
    rows=replay_cases()
    assert len(rows)==47 and not (RUN/(mode+'-47.json')).exists()
    for row in sorted(rows,key=lambda r:not r['key'].startswith('curve-')):
        one(model,row,mode,code)
    assert code==code_files(mode)
    save(RUN/(mode+'-47.json'),dict(arm=mode,code=code,keys=[r['key'] for r in rows],
             records={r['key']:sha(RUN/mode/r['key']/'result.json') for r in rows}))
