"""Re-run one front-camera sequence. No labels enter this module."""
import os,tempfile
from pathlib import Path
import numpy as np
import torch
from V3.common import ROOT,sha,digest,save,read,stamp
from V3 import flash,codec
from V3.drive import replay_cases
from V3.reentry import anchor
from V3.memory.paths import RUN as MEMORY
from V3.visibility import track_head
from . import control,draft

RUN=ROOT/'runs/v4-control-20261214'
OLD=ROOT/'runs/v3-reentry-20261214/anchor'
FIT=RUN/'fit/control.pt'

def sources(fitted):
    deps=read(OLD/'curve-01/result.json')['code']
    assert all(sha(ROOT/path)==value for path,value in deps.items())
    extra=[ROOT/'V4'/n for n in ['__init__.py','PLAN.md','worker.py','control.py','draft.py','predict.py','run.sh']]
    extra.extend([ROOT/'V3'/n for n in ('kernel.py','drive.py','codec.py','turn/adapter.py','flash.py','bridge.py')])
    extra.extend([MEMORY/'fit/adapter.pt',track_head.CKPT])
    if fitted:extra.extend([FIT,ROOT/'V4/train.py'])
    return {**deps,**{str(f.relative_to(ROOT)):sha(f) for f in extra}}

@torch.no_grad()
def generate(ctx,shot):
    t=stamp()
    e=ctx.engine
    z,shared,draft_rgb,masks,lookup,ids,spatial=draft.replay(ctx,shot)
    t1=stamp()
    pose=shot.poses_m
    ctrls=flash.camera_inputs(shot.K,pose,pose)
    cam=control.prepare(e,spatial,masks)
    first=torch.as_tensor(shot.rgb,device='cuda').permute(2,0,1)[None].float()/127.5-1
    clip=e.image.encode_image([first])
    noise=torch.randn(flash.SHAPE,generator=torch.Generator('cpu').manual_seed(17)).to('cuda',torch.bfloat16)
    steps=anchor.count(pose)
    t2=stamp()
    try:
        result,method=anchor.sample(e,noise,z,clip,ctrls,steps)
        t3=stamp()
        rgb=codec.decode(e.vae,result)
        end=stamp()
        delta,gate,changed=cam.last
        evidence=dict(delta_sha=digest(delta),rms=float(delta.square().mean().sqrt()),maximum=float(delta.abs().max()),
                      changed=int(changed),gate_mean=float(gate.mean()),visual_shape=list(spatial[0].shape),
                      geometry_shape=list(spatial[1].shape),target_shape=list(delta.shape))
    finally:
        control.release(cam)
    assert rgb.shape==(9,256,448,3) and digest(z)==shared['source_initial_sha']
    trace=dict(source_sha256=digest(z),shared=shared,method=method,control=evidence,
               clip_sha256=digest(clip),noise_sha256=digest(noise),camera_hashes={k:digest(v) for k,v in ctrls.items()},
               target_c2w_m=pose.tolist(),latent_sha256=digest(result),direct_decode=True)
    seconds=dict(source=t1-t,camera_clip_noise=t2-t1,flashrender=t3-t2,wan_decode=end-t3,
                 detector_cpu=shared['retrieval']['tracking']['seconds'],lookup_s=lookup)
    return rgb,trace,seconds,((draft_rgb.permute(0,2,3,1)+1)*127.5).round().byte().cpu().numpy(),masks,gate.cpu().numpy(),end

@torch.no_grad()
def one(ctx,row,arm,code):
    key=row['key']
    dst=RUN/arm/key
    if dst.exists():
        m=read(dst/'result.json')
        assert m['code']==code and m['rgb_sha256']==digest(np.load(dst/'rgb.npy'))
        assert m['driver_sha256']==sha(dst/'driver.json')
        return
    start=stamp()
    shot=ctx.driver.predict(row['source'],seed=17)
    t1=stamp()
    rgb,trace,seconds,proposal,masks,gate,end=generate(ctx,shot)
    seconds.update(total=end-start+seconds['detector_cpu'],observed_pipeline=end-start,observation_uve_drive=t1-start)
    # Paired provenance checks begin after prediction and decoding.
    ref=read(OLD/key/'result.json')
    assert ref['history']==shot.driver['history_ids'] and row['anchor']==shot.driver['cutoff_frame']
    assert ref['input_sha256']==digest(shot.rgb) and ref['draft_sha256']==digest(proposal)
    assert ref['trace']['shared']['source_initial_sha']==trace['source_sha256']
    for f in ('camera_hashes','target_c2w_m','noise_sha256','clip_sha256','method'):
        assert ref['trace'][f]==trace[f],f
    with np.load(OLD/key/'masks.npz') as old:
        assert all(np.array_equal(mask.cpu().numpy(),old[n]) for n,mask in masks.items())
    assert (trace['control']['changed']==0)==(arm!='v4')
    meta=dict(code=code,key=key,arm=arm,route=row['route'],cutoff=row['anchor'],steps=trace['method']['steps'],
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
    print(arm,key,round(seconds['total'],3),trace['control']['changed'],flush=True)

def run(ctx,task):
    assert task in ('zero','v4','smoke')
    torch.manual_seed(17)
    cam=control.install(ctx.engine)
    cam.extra.expand.weight.requires_grad_(False)
    if task=='v4':
        summary=read(RUN/'fit/summary.json')
        assert sha(FIT)==summary['sha256']
        state=torch.load(FIT,map_location='cpu',weights_only=True)
        assert state['step']==32 and state['epoch']==1
        cam.extra.load_state_dict(state['model'],strict=True)
    else:
        with torch.no_grad():cam.extra.expand.weight.zero_()
    cam.requires_grad_(False).eval()
    code=sources(task=='v4')
    rows=replay_cases()
    if task=='smoke':rows=[r for r in rows if r['key'] in ('tr2','curve-01')]
    for row in rows:one(ctx,row,task,code)
    keys=[r['key'] for r in rows]
    assert len(set(keys))==len(rows)
    save(RUN/f'{task}-{len(keys)}.json',dict(arm=task,keys=keys,code=code,records={k:sha(RUN/task/k/'result.json') for k in keys}))
