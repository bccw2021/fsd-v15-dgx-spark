"""Forecast without the loss pipeline, training clips or original predictions."""
from pathlib import Path
import os,tempfile
import torch
from torch.nn import functional as F
import numpy as np
from V3 import flash,codec
from V3.common import ROOT,read,save,sha,digest,stamp
from V3.drive import replay_cases
from V3.reentry import anchor
from V3.continuity import rotary
from V3.turn.adapter import bind
from V4 import draft
from V4.predict import sources,OLD
from .control import RegionControl,advance,stats
from .worker import RUN

WEIGHT=RUN/'fit/control.pt'

def load():
    summary=read(WEIGHT.parent/'summary.json')
    if sha(WEIGHT)!=summary['sha256']:raise ValueError('control file mismatch')
    state=torch.load(WEIGHT,map_location='cpu',weights_only=True)
    if state['step']!=26 or state['epoch']!=1:raise ValueError('incomplete fit')
    cfg=state['config']
    if cfg['model']!='V4.region' or sha(Path(__file__).with_name('control.py'))!=cfg['files']['V4/region/control.py']:
        raise ValueError('controller definition')
    module=RegionControl()
    module.load_state_dict(state['model'],strict=True)
    return module.cuda().requires_grad_(False).eval()

def sample(e,net,noise,z,clip,camera,steps,masks,spatial):
    assert steps in (2,4)
    ctx=net.condition(*spatial,masks)
    bind(e.dit,masks)
    sched=flash.scheduler()
    sched.set_timesteps(steps,shift=5)
    ticks=sched.timesteps.to(noise.device)
    x=noise
    record={}
    pairs=[]
    try:
        # Only camera, phase, image and text are static. No velocity or gate caching.
        with rotary.fixed_conditions(e.dit) as memo,rotary.reusable(e.dit,'fused',record):
            for i,t in enumerate(sched.timesteps):
                a=ticks[i:i+1]
                b=ticks[i+1:i+2] if i<steps-1 else torch.zeros_like(a)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    v,_=rotary.model_fn_wan_video(dit=e.dit,latents=x,timestep=a,timestep_r=b,
                              context=e.context,clip_feature=clip,y=z,**camera)
                if i<steps-2:
                    x=sched.step(v,t,x)
                else:
                    x,pair=advance(net,ctx,z,x,v,sched,i)
                    pairs.append(pair)
            count=len(memo)
            assert count==4+len(e.dit.blocks)*6
    finally:
        e.dit.control_adapter.regions=None
    assert record['blocks']==30
    method=dict(steps=steps,times=sched.timesteps.tolist(),static_modules=count,cache_scope='one forecast',**record)
    return x,method,pairs

@torch.no_grad()
def predict(ctx,net,source):
    start=stamp()
    shot=ctx.driver.predict(source,seed=17)
    t0=stamp()
    e=ctx.engine
    z,shared,images,masks,lookup,ids,spatial=draft.replay(ctx,shot)
    t1=stamp()
    pose=shot.poses_m
    controls=flash.camera_inputs(shot.K,pose,pose)
    first=torch.as_tensor(shot.rgb,device='cuda').permute(2,0,1)[None].float()/127.5-1
    clip=e.image.encode_image([first])
    noise=torch.randn(flash.SHAPE,generator=torch.Generator('cpu').manual_seed(17)).to('cuda',torch.bfloat16)
    steps=anchor.count(pose)
    t2=stamp()
    result,method,pairs=sample(e,net,noise,z,clip,controls,steps,masks,spatial)
    t3=stamp()
    rgb=codec.decode(e.vae,result)
    end=stamp()
    assert rgb.shape==(9,256,448,3) and digest(z)==shared['source_initial_sha']
    stages=[stats(row) for row in pairs]
    delta,dense,valid=pairs[-1]
    gate=F.avg_pool2d(dense,2)
    control=dict(**stages[-1],visual_shape=list(spatial[0].shape),geometry_shape=list(spatial[1].shape),
                 target_shape=list(delta.shape),delta_sha=digest(delta),stages=stages,
                 active_by_step=[False]*(steps-2)+[True,True],domain='future flow velocity',
                 hashes=[dict(delta=digest(c),gate=digest(g),permitted=digest(a)) for c,g,a in pairs])
    trace=dict(source_sha256=digest(z),shared=shared,method=method,control=control,
               clip_sha256=digest(clip),noise_sha256=digest(noise),camera_hashes={k:digest(v) for k,v in controls.items()},
               target_c2w_m=pose.tolist(),latent_sha256=digest(result),direct_decode=True)
    det=shared['retrieval']['tracking']['seconds']
    seconds=dict(source=t1-t0,camera_clip_noise=t2-t1,flashrender=t3-t2,wan_decode=end-t3,detector_cpu=det,lookup_s=lookup,
                 total=end-start+det,observed_pipeline=end-start,observation_uve_drive=t0-start)
    proposal=((images.permute(0,2,3,1)+1)*127.5).round().byte().cpu().numpy()
    meta=dict(key=shot.driver['key'],arm='region',cutoff=shot.driver['cutoff_frame'],steps=steps,
              stage='causal V4',noncausal=False,seed=17,input_sha256=digest(shot.rgb),wide_sha256=digest(shot.wide_rgb),
              rgb_sha256=digest(rgb),draft_sha256=digest(proposal),target_c2w_m=pose.tolist(),
              seconds=seconds,trace=trace,history=shot.driver['history_ids'])
    files=dict(rgb=rgb,gate=gate.cpu().numpy(),gate8=dense.cpu().numpy(),mask8=valid.cpu().numpy(),
               velocity=torch.stack([p[0] for p in pairs]).cpu().numpy(),early_gate=pairs[0][1].cpu().numpy(),
               early_allowed=pairs[0][2].cpu().numpy())
    return meta,shot.driver,files,masks

def one(ctx,net,row,code):
    key=row['key']
    dst=RUN/'region'/key
    if dst.exists():
        m=read(dst/'result.json')
        assert m['code']==code and m['rgb_sha256']==digest(np.load(dst/'rgb.npy'))
        assert m['driver_sha256']==sha(dst/'driver.json')
        return
    meta,driver,files,masks=predict(ctx,net,row['source'])
    # No reference or target packets have been loaded by the model.
    ref=read(OLD/key/'result.json')
    assert meta['key']==key and meta['cutoff']==row['anchor']
    for n in ('input_sha256','wide_sha256','draft_sha256','history'):
        assert meta[n]==ref[n],n
    for n in ('camera_hashes','target_c2w_m','noise_sha256','clip_sha256','method'):
        assert meta['trace'][n]==ref['trace'][n],n
    with np.load(OLD/key/'masks.npz') as old:
        assert all(np.array_equal(mask.cpu().numpy(),old[n]) for n,mask in masks.items())
    meta.update(code=code,route=row['route'])
    dst.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        p=Path(tmp)/key
        p.mkdir()
        save(p/'driver.json',driver)
        meta['driver_sha256']=sha(p/'driver.json')
        for name,array in files.items():np.save(p/(name+'.npy'),array)
        save(p/'result.json',meta)
        os.rename(p,dst)
    print('region',key,round(meta['seconds']['total'],3),meta['trace']['control']['changed'],flush=True)

def run(ctx,task):
    torch.manual_seed(17)
    net=load()
    code=sources(False)
    paths=[Path(__file__).with_name(n) for n in ['PLAN.md','__init__.py','worker.py','run.sh','control.py','predict.py','train.py','cache.py','supervision.py']]
    for p in [*paths,WEIGHT,WEIGHT.parent/'config.json',RUN/'dev.json']:
        code[str(p.relative_to(ROOT))]=sha(p)
    rows=replay_cases()
    assert len(rows)==47
    for row in rows:one(ctx,net,row,code)
    save(RUN/'region-47.json',dict(arm='region',keys=[r['key'] for r in rows],code=code,
            records={r['key']:sha(RUN/'region'/r['key']/'result.json') for r in rows}))
