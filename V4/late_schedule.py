"""Isolate the step at which V4 changes the target pose embedding."""
import os,tempfile
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from V3.continuity import rotary
from V3.turn.adapter import Camera
from .predict import RUN,OLD,stamp,read,save,sha,digest,anchor,generate

def final_only(e,noise,z,clip,controls,steps,log):
    if steps not in (2,4):raise ValueError(steps)
    sched=rotary.scheduler()
    sched.set_timesteps(steps,shift=5)
    times=sched.timesteps.to(noise.device)
    cam=e.dit.control_adapter
    x=noise
    records=[]
    assert cam.last is None
    for begin,end,active in [(0,steps-1,False),(steps-1,steps,True)]:
        # Clearing just the absolute camera embedding would leave stale
        # per-block sine/cosine matrices and phase projections.
        rec={}
        bypass=nullcontext() if active else patch.object(cam,'forward',Camera.forward.__get__(cam))
        with bypass,rotary.fixed_conditions(e.dit) as memo,rotary.reusable(e.dit,'fused',rec):
            for i in range(begin,end):
                a=times[i:i+1]
                b=times[i+1:i+2] if i+1<steps else torch.zeros_like(a)
                with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
                    v,_=rotary.model_fn_wan_video(dit=e.dit,latents=x,timestep=a,timestep_r=b,
                        context=e.context,clip_feature=clip,y=z,**controls)
                x=sched.step(v,sched.timesteps[i],x)
                assert (cam.last is not None)==active
                log['active_by_step'].append(cam.last is not None)
            count=len(memo)
            assert count==4+len(e.dit.blocks)*6
        assert rec['blocks']==30
        records.append(rec)
        log['cache_steps'].append(end-begin)
    assert records[0]==records[1]
    return x,dict(steps=steps,times=sched.timesteps.tolist(),static_modules=count,
                  cache_scope='one forecast',**records[-1])

def predict(ctx,shot):
    log=dict(active_by_step=[],cache_steps=[])
    def sample(*args):
        return final_only(*args,log=log)
    with patch.object(anchor,'sample',sample):
        result=generate(ctx,shot)
    result[1]['control'].update(log)
    return result

@torch.no_grad()
def one(ctx,row,code):
    key=row['key']
    dst=RUN/'late'/key
    if dst.exists():
        m=read(dst/'result.json')
        assert m['code']==code and m['rgb_sha256']==digest(np.load(dst/'rgb.npy'))
        assert m['driver_sha256']==sha(dst/'driver.json')
        return
    start=stamp()
    shot=ctx.driver.predict(row['source'],seed=17)
    t1=stamp()
    rgb,trace,seconds,proposal,masks,gate,end=predict(ctx,shot)
    seconds.update(total=end-start+seconds['detector_cpu'],observed_pipeline=end-start,observation_uve_drive=t1-start)
    ref=read(RUN/'v4'/key/'result.json')
    assert ref['history']==shot.driver['history_ids'] and row['anchor']==shot.driver['cutoff_frame']
    assert ref['input_sha256']==digest(shot.rgb) and ref['draft_sha256']==digest(proposal)
    for f in ('source_sha256','camera_hashes','target_c2w_m','noise_sha256','clip_sha256','method'):
        assert ref['trace'][f]==trace[f],f
    ctrl=trace['control']
    assert ctrl['changed']>0 and ctrl['delta_sha']==ref['trace']['control']['delta_sha']
    assert np.array_equal(gate,np.load(RUN/'v4'/key/'gate.npy'))
    with np.load(OLD/key/'masks.npz') as old:
        assert all(np.array_equal(mask.cpu().numpy(),old[n]) for n,mask in masks.items())
    meta=dict(code=code,key=key,arm='late',route=row['route'],cutoff=row['anchor'],steps=trace['method']['steps'],
              stage='causal V4',noncausal=False,seed=17,input_sha256=digest(shot.rgb),wide_sha256=digest(shot.wide_rgb),
              rgb_sha256=digest(rgb),draft_sha256=digest(proposal),target_c2w_m=trace['target_c2w_m'],
              seconds=seconds,trace=trace,history=shot.driver['history_ids'])
    dst.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        p=Path(tmp)/key
        p.mkdir()
        save(p/'driver.json',shot.driver)
        meta['driver_sha256']=sha(p/'driver.json')
        np.save(p/'rgb.npy',rgb)
        np.save(p/'gate.npy',gate)
        save(p/'result.json',meta)
        os.rename(p,dst)
    print('late',key,round(seconds['total'],3),ctrl['active_by_step'],flush=True)
