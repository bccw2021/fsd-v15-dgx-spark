"""Replay one observed-only motion policy at a time. No reference images loaded here."""
import os
import re
import tempfile
import importlib
from pathlib import Path
from contextlib import nullcontext
from unittest.mock import patch
import numpy as np
import torch
from V3.common import ROOT,read,save,sha,digest
from V3.drive import replay_cases
from V3.occlusion import stationary
from V4 import draft
from V4.trace import predict as base
from V4.trace.probe import LARGE
from V4.trace.worker import RUN as PREV
from . import motion
from .worker import RUN

def settings(name):
    if name in ('crossing','expand','control'):
        return (dict(crossing=motion.crossing_policy,expand=motion.policy,control=stationary.policy)[name],None,[])
    mod=importlib.import_module('V4.recover.'+name)
    return mod.policy,mod.fast,[name+'.py',*mod.deps]

def files(name):
    _,_,ext=settings(name)
    names=['PLAN.md','worker.py','run.sh','motion.py','predict.py',*ext]
    code=base.code_files('adaptive')
    for n in names:
        p=Path(__file__).with_name(n)
        code[str(p.relative_to(ROOT))]=sha(p)
    return code

def generate(model,name,source):
    policy,speed,_=settings(name)
    inputs={}
    orig=draft.replay
    def capture(*args,**kw):
        result=orig(*args,**kw)
        inputs['draft']=result[2]
        return result
    with patch.object(stationary,'policy',policy),patch.object(draft,'replay',capture), \
         (speed(model) if speed else nullcontext()):
        m,driver,rgb,fields,masks=base.forecast(model,source,'adaptive')
    proposal=((inputs['draft'].permute(0,2,3,1)+1)*127.5).round().byte().cpu().numpy()
    assert digest(proposal)==m['draft_sha256']
    assert m['trace']['source_sha256']==m['trace']['shared']['source_initial_sha']
    return m,driver,rgb,fields,masks,proposal

def one(model,row,name,code):
    key=row['key']
    dst=RUN/name/key
    if dst.exists():
        m=read(dst/'result.json')
        assert m['code']==code and digest(np.load(dst/'rgb.npy'))==m['rgb_sha256']
        assert sha(dst/'driver.json')==m['driver_sha256'] and digest(np.load(dst/'draft.npy'))==m['draft_sha256']
        return
    meta,d,rgb,fields,masks,proposal=generate(model,name,row['source'])
    old=read(PREV/'adaptive'/key/'result.json')
    assert meta['key']==key and meta['cutoff']==row['anchor']
    for k in ('input_sha256','wide_sha256','history','steps','seed'):assert meta[k]==old[k],k
    for k in ('camera_hashes','target_c2w_m','noise_sha256','clip_sha256'):
        assert meta['trace'][k]==old['trace'][k],k
    assert meta['trace']['method']['times']==old['trace']['method']['times']
    with np.load(base.OLD/key/'masks.npz') as f:
        for k,v in masks.items():assert np.array_equal(v.cpu().numpy(),f[k])
    meta.update(arm=name,route=row['route'],code=code)
    dst.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        p=Path(tmp)/key
        p.mkdir()
        save(p/'driver.json',d)
        np.save(p/'rgb.npy',rgb)
        np.save(p/'draft.npy',proposal)
        np.savez_compressed(p/'signals.npz',**fields)
        meta.update(driver_sha256=sha(p/'driver.json'),signals_sha256=sha(p/'signals.npz'))
        save(p/'result.json',meta)
        os.rename(p,dst)
    print(name,key,'draft',meta['draft_sha256']!=old['draft_sha256'],'changed',meta['rgb_sha256']!=old['rgb_sha256'],
          round(meta['seconds']['total'],3),round(meta['seconds']['flashrender'],3),flush=True)

def run(model,name,scope='partial'):
    assert re.fullmatch('[a-z][a-z0-9_]*',name) and scope in ('partial','full','two')
    code=files(name)
    rows=replay_cases()
    if scope=='partial':rows=[r for r in rows if r['key'] in LARGE]
    if scope=='two':rows=[r for r in rows if r['key'] in ('curve-05','curve-07')]
    assert len(rows)==dict(full=47,partial=7,two=2)[scope]
    dest=RUN/(name+'-'+str(len(rows))+'.json')
    assert not dest.exists()
    for row in sorted(rows,key=lambda r:r['key'] not in ('curve-05','curve-07')):
        one(model,row,name,code)
    assert files(name)==code
    save(dest,dict(arm=name,keys=[r['key'] for r in rows],code=code,
          records={r['key']:sha(RUN/name/r['key']/'result.json') for r in rows}))
