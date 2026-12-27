"""Cache only observed history and frozen no-control states of the 32 development examples."""
from unittest.mock import patch
from pathlib import Path
import os
import numpy as np
import torch
from V3.common import ROOT,save,read,sha,digest,stamp
from V3.memory import train as history
from V3.memory.paths import RUN as MEM
from V3.continuity import rotary
from V3.reentry import anchor
from V3.turn.adapter import bind
from V4 import draft
from .worker import RUN

DATA=RUN/'states'
HOLD={'2018-07-11','2018-11-16'}
def split():
    idx={r['key']:r for r in read(MEM/'data/index.json')}
    req=read(MEM/'data/requests.json')
    assert len(idx)==32 and set(idx)==set(req)
    train=sorted(k for k,r in idx.items() if r['day'] not in HOLD)
    dev=sorted(set(idx)-set(train))
    assert len(train)==26 and len(dev)==6
    compare=[r for r in read(ROOT/'runs/v2-camera-wide-20261213/wide/index.json') if r['split']!='train']
    assert sum(r['split']=='replay' for r in compare)==47
    for name in ('route','day','video_sha256'):
        a,b=({idx[k][name] for k in subset} for subset in (train,dev))
        c={r[name] for r in compare}
        assert not a&b and not (a|b)&c
    np.random.default_rng(17).shuffle(train)
    return idx,req,train,dev

def step(engine,x,z,clip,camera,sched,i):
    times=sched.timesteps.to(z.device)
    a=times[i:i+1]
    b=times[i+1:i+2] if i+1<len(times) else torch.zeros_like(a)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        v,_=rotary.model_fn_wan_video(dit=engine.dit,latents=x,timestep=a,timestep_r=b,
                    context=engine.context,clip_feature=clip,y=z,**camera)
    return v

@torch.no_grad()
def pack(ctx,r,q):
    assert q['base'] is None and q['key']==r['key'] and q['route']==r['route']
    assert r['split']==q['split']=='train' and r['video_sha256']==q['video_sha256']
    extra={}
    def build(*args,**kwargs):
        z,info,clip,masks,elapsed,ids,spatial=draft.build(*args,**kwargs)
        extra.update(visual=spatial[0],geo=spatial[1])
        return z,info,clip,masks,elapsed,ids
    e=ctx.engine
    with patch.object(history,'build',build):
        z,camera,clip,x,masks,evidence,shot=history.observe(e,ctx.driver,dict(q,rgb_sha256=r['rgb_sha256']),False)
    steps=anchor.count(shot.poses_m)
    bind(e.dit,masks)
    sched=rotary.scheduler()
    sched.set_timesteps(steps,shift=5)
    with rotary.fixed_conditions(e.dit),rotary.reusable(e.dit,'fused',{}):
        for i,t in enumerate(sched.timesteps):
            v=step(e,x,z,clip,camera,sched,i)
            if i==steps-2:extra.update(x=x,v=v)
            x=sched.step(v,t,x)
    assert digest(z)==evidence['source']
    e.dit.control_adapter.regions=None
    return dict(z=z,camera=camera,clip=clip,masks=masks,steps=steps,zero=x,**extra),evidence

def run(ctx,task):
    idx,req,train,dev=split()
    DATA.mkdir(exist_ok=True)
    files={}
    inputs={p:sha(MEM/p) for p in ('data/index.json','data/requests.json','history/train.json')}
    script=sha(Path(__file__))
    for k in train+dev:
        start=stamp()
        f=DATA/(k+'.pt')
        meta=DATA/(k+'.json')
        if not meta.exists():
            state,evidence=pack(ctx,idx[k],req[k])
            torch.save(state,f.with_suffix('.tmp'))
            os.replace(f.with_suffix('.tmp'),f)
            save(meta,dict(key=k,route=idx[k]['route'],day=idx[k]['day'],sha256=sha(f),inputs=inputs,
                  stage='fit' if k in train else 'dev',code=script,steps=state['steps'],
                  seconds=stamp()-start,evidence=evidence,zero=digest(state['zero'])))
        m=read(meta)
        assert m['code']==script and m['inputs']==inputs and m['sha256']==sha(f)
        files[k]=sha(meta)
        print('states',k,m['steps'],round(m['seconds'],2),flush=True)
    save(DATA/'index.json',dict(files=files,inputs=inputs,train=train,dev=dev))
