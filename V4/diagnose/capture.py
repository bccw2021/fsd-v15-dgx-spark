"""One causal Stream pass, one isolated native-source decoding. No future assets."""
import importlib, os, tempfile, re
from contextlib import nullcontext
from unittest.mock import patch
from pathlib import Path
import numpy as np
import torch
from V3.common import read, save, sha, digest, stamp, ROOT
from V3 import codec, bridge
from V3.drive import replay_cases
from V4.stream.history import slots
from V4.stream.engine import forecast
from V4 import draft
from .worker import RUN

SEALED=ROOT/'runs/v4-stream-20261221/fast'
def files(arm):
    return {p.name:sha(p) for p in [Path(__file__),*([Path(__file__).with_name('adjust.py')] if arm!='baseline' else [])]}

def compare(m,d,arm):
    folder=SEALED/m['key']
    ref=read(folder/'result.json')
    drv=read(folder/'driver.json')
    for k in ('key','cutoff','history','input_sha256','wide_sha256','steps','seed','target_c2w_m'):
        assert m[k]==ref[k],k
    for k in ('noise_sha256','camera_hashes','clip_sha256','target_c2w_m'):
        assert m['trace'][k]==ref['trace'][k],k
    for k in ('depth_sha256','shared_sha256','feature_used','same_storage'):
        assert m['trace']['shared'][k]==ref['trace']['shared'][k],k
    assert set(d)==set(drv)
    for k in drv:
        if k not in ('at','shared'):assert d[k]==drv[k],k
    assert d['shared']['sha256']==drv['shared']['sha256']==m['trace']['shared']['shared_sha256']
    if arm=='baseline':
        for k in ('source_sha256','latent_sha256','control','regional_control'):
            assert m['trace'][k]==ref['trace'][k],k
        for k in ('draft_sha256','rgb_sha256'):assert m[k]==ref[k],k
    return sha(folder/'result.json')

@torch.no_grad()
def one(model,r,arm,code,folder):
    key=r['key']
    dest=folder/key
    if dest.exists():
        m=read(dest/'result.json')
        assert m['code41']==code and m['key']==key and m['arm41']==arm
        for k,v in m['files41'].items():assert sha(dest/k)==v
        return
    buf,details={},{}
    original=draft.replay
    old_grid=bridge.observation_grid
    def watch(ctx,shot):
        buf['shot']=shot
        out=original(ctx,shot)
        buf['source']=out[0]
        return out
    def grid(*args):
        out=old_grid(*args)
        buf['grid']=out
        return out
    extension=nullcontext() if arm=='baseline' else importlib.import_module('V4.diagnose.adjust').apply(arm,details)
    with patch.object(draft,'replay',watch),patch.object(bridge,'observation_grid',grid),extension:
        m,d,rgb,fields,masks,proposal=forecast(model,key)
    # Decode the actual source latent only AFTER inference. Never re-encode its rounded proxy.
    t=stamp()
    wan=codec.decode(model.ctx.engine.vae,buf['source'])
    extra=stamp()-t
    assert digest(buf['source'])==m['trace']['source_sha256']
    assert m['cutoff']==r['anchor']==max(m['history']) and digest(proposal[0])==m['input_sha256']
    ref=compare(m,d,arm)
    if arm=='baseline':
        for k,x in [('draft',proposal),('rgb',rgb)]:assert np.array_equal(x,np.load(SEALED/key/(k+'.npy')))
    shot=buf['shot']
    grid,conf,valid=buf['grid']
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        p=Path(tmp)/key
        p.mkdir()
        for n,x in [('wan',wan),('rgb',rgb),('draft',proposal)]:
            assert x.shape==(9,256,448,3) and x.dtype==np.uint8
            np.save(p/(n+'.npy'),x)
        save(p/'driver.json',d)
        arrays=dict(K=shot.K,pose=shot.poses_m,times=shot.history_times_s,velocity=shot.history_speed_mps,
                    depth=shot.depth_m.cpu().numpy(),grid=grid.cpu().numpy(),trust=conf.cpu().numpy(),
                    valid=valid.cpu().numpy(),**{k:v.cpu().numpy() for k,v in masks.items()})
        np.savez(p/'projection.npz',**arrays)
        m.update(arm41=arm,route=r['route'],source_record=ref,code41=code,wan_sha256=digest(wan),
                 separate_decode_s=extra,intervention=details,files41={f.name:sha(f) for f in p.iterdir()})
        save(p/'result.json',m)
        os.rename(p,dest)
    print(arm,key,round(m['seconds']['total'],4),round(extra,4),details.get('applied'),flush=True)

@torch.no_grad()
def run(model,arm='baseline',scope='one'):
    assert re.fullmatch('[a-z0-9_]+',arm)
    folder=RUN/arm
    folder.mkdir(exist_ok=True)
    slots(model)
    rows=sorted(replay_cases(),key=lambda x:x['key']!='curve-15')
    assert len(rows)==47 and rows[0]['key']=='curve-15'
    if scope=='one':rows=rows[:1]
    elif scope=='probe':rows=[r for r in rows if r['key'] in ('curve-15','curve-14','curve-18','curve-22','curve-05','tr2','curve-02')]
    else:assert scope=='all'
    code=files(arm)
    for row in rows:one(model,row,arm,code,folder)
    assert code==files(arm)
    if scope=='all':
        save(folder/'index.json',dict(records={r['key']:sha(folder/r['key']/'result.json') for r in rows},code41=code))
