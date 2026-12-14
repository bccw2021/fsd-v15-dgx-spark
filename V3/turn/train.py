"""One pass over real, disjoint clips. Only FlashRender control_adapter.rank is fitted."""
import sys, os, json, math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F
from V3.common import ROOT,digest,read,save,sha,stamp
from V3.train import splits,BASE,WIDE
from V3 import flash,codec
from V3.kernel import model_fn_wan_video
from V3.revision.fast import fixed_conditions
from .paths import RUN
from .source import build
from .adapter import install,bind,side_rays,CONTRACT,RANK,WEIGHT

DIR=RUN/'fit'
FILES=['train.py','adapter.py','retrieve.py','source.py','requests.py','FIT.md','PLAN.md','paths.py','run.sh','launch.py']


@torch.no_grad()
def condition(engine,driver,spec,row,rec):
    key=spec['key']
    assert rec['split']==spec['split']==row['split'] and spec['route']==row['route']==rec['route']
    assert rec['wide_sha256']==row['sha256']==sha(WIDE/(key+'.npz'))
    assert rec['video_sha256']==row['video_sha256'] and rec['key']==key
    times=np.asarray(rec['times_s'])
    for name in ['speed_time_s','steer_time_s']:
        age=times-np.array(rec[name])
        assert (age>=0).all() and (age<=.1).all()
    with np.load(WIDE/(key+'.npz')) as f:
        assert np.array_equal(f['ids'],rec['ids'][-4:]) and np.array_equal(f['times'],times[-4:])
        K=f['K']
        wide=f['rgb']
    history=wide[:,:,192:-192].copy()
    driver.encoder.reset(key)
    for rgb,when in zip(history,times[-4:],strict=True):
        sample=driver.encoder.step(rgb,float(when),key,float(K[0,0]))
    last=sample['features'][None]
    poses=np.asarray(rec['poses_m'],dtype=np.float64)
    shot=SimpleNamespace(history_times_s=times[-4:],history_speed_mps=rec['speed_mps'][-4:],
        history_rgb=history,history_wide_rgb=wide,K=K,feature=last,history_feature=last,depth_m=sample['depth_m'],
        poses_m=poses,driver=dict(shared=dict(call=4,sha256=digest(last))))
    z,info,_,masks,_=build(engine,driver,shot,'search')
    controls=flash.camera_inputs(K,poses,poses)
    first=torch.as_tensor(history[-1],device='cuda').permute(2,0,1)[None].float()/127.5-1
    clip=engine.image.encode_image([first])
    noise=torch.randn(flash.SHAPE,generator=torch.Generator(device='cpu').manual_seed(17)).to('cuda',torch.bfloat16)
    evidence=dict(key=key,route=spec['route'],split=spec['split'],source_sha=digest(z),noise_sha=digest(noise),
        angle_deg=rec['yaw_right_deg'][-1],counts=info['mask_counts'],wide=rec['wide_sha256'],camera=digest(poses),
        history_ids=rec['ids'],cutoff=times[-1],features=info['feature_used'])
    return z,controls,clip,noise,masks,evidence,history


@torch.no_grad()
def label(engine,spec,row,history):
    p=BASE/(spec['key']+'.npz')
    assert sha(p)==spec['sha256']==row['packet_sha256']
    with np.load(p) as f:
        assert np.array_equal(history,f['history'])
        assert np.array_equal(f['target_ids'],f['ids'][-1]+np.arange(0,17,2))
        assert f['target_times'][0]==f['times'][-1] and (abs(np.diff(f['target_times'])-.1)<.01).all()
        truth=f['target']
        assert np.array_equal(truth[0],history[-1])
    im=torch.as_tensor(truth,device='cuda').permute(0,3,1,2).float()/127.5-1
    return im[1:],codec.encode(engine.vae,im),digest(truth)


def forecast(engine,z,controls,clip,noise,masks):
    bind(engine.dit,masks)
    schedule=flash.scheduler()
    ticks=schedule.timesteps.to(noise.device)
    def step(x,i):
        a=ticks[i:i+1]
        b=ticks[i+1:i+2] if i<3 else torch.zeros_like(a)
        with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
            v,_=model_fn_wan_video(dit=engine.dit,latents=x,timestep=a,timestep_r=b,
                    context=engine.context,clip_feature=clip,y=z,**controls)
        return schedule.step(v,schedule.timesteps[i],x)
    # The last step needs a fresh differentiable camera projection. Never reuse detached memo there.
    with torch.no_grad(),fixed_conditions(engine.dit):
        x=noise
        for i in range(3):x=step(x,i)
    return step(x,3)


def objectives(engine,output,truth,target,masks,controls):
    future=engine.vae.single_decode(output.contiguous().bfloat16(),'cuda')[0,:,1:].transpose(0,1).float()
    side=side_rays(controls['control_camera_latents_input'])
    outside=masks['outside']
    # Distinguish missing, recovered and observed road pixels. No target-derived weights.
    w=(1.+side.float()*2+outside.float()*4+masks['void'].float()*3)[:,None]
    error=future-truth
    rgb=error.abs().mean(1,keepdim=True)
    color=(rgb*w).sum()/w.sum()
    gx=error.diff(dim=3).abs().mean(1,keepdim=True)
    gy=error.diff(dim=2).abs().mean(1,keepdim=True)
    wx=w[:,:,:,:-1]
    wy=w[:,:,:-1]
    detail=.5*((gx*wx).sum()/wx.sum()+(gy*wy).sum()/wy.sum())
    wz=F.avg_pool2d(w,8).reshape(2,4,32,56).mean(1)
    latent=(output[0,:,1:].float()-target[0,:,1:].float()).abs().mean(0)
    reconstruction=(latent*wz).sum()/wz.sum()
    loss=color+.5*detail+.15*reconstruction
    def region(m):
        return float(rgb[:,0][m].mean().detach()*127.5) if m.any() else None
    return loss,dict(loss=float(loss.detach()),color=float(color.detach()),gradient=float(detail.detach()),
         latent=float(reconstruction.detach()),mae=float(rgb.mean().detach()*127.5),
         outside_mae=region(outside),side_mae=region(side),output_sha=digest(output))


def batch(engine,driver,spec,row,rec):
    z,c,clip,noise,m,evidence,obs=condition(engine,driver,spec,row,rec)
    output=forecast(engine,z,c,clip,noise,m)
    # Open labels only after the entire prediction. No pose arrays are used.
    truth,target,sha_target=label(engine,spec,row,obs)
    loss,stats=objectives(engine,output,truth,target,m,c)
    return loss,dict(**evidence,**stats,truth_sha=sha_target)


def snapshot(path,rank,opt,cfg,step,history):
    tmp=path.with_suffix('.tmp')
    torch.save(dict(config=cfg,model=rank.state_dict(),optimizer=opt.state_dict(),epoch=int(step==64),
                    step=step,history=history,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),tmp)
    os.replace(tmp,path)


@torch.no_grad()
def evaluate(engine,driver,items,wide,requests,tag):
    out=[]
    for i,spec in enumerate(items,1):
        k=spec['key']
        _,r=batch(engine,driver,spec,wide[k],requests[k])
        out.append(r)
        if i%4==0: print(tag,i,'MAE',round(float(np.mean([w['mae'] for w in out])),3))
    save(DIR/(tag+'.json'),out)
    return out


def run(engine,driver,stage):
    assert stage=='train' and torch.is_grad_enabled()
    start=stamp()
    DIR.mkdir(exist_ok=True)
    torch.manual_seed(17)
    shots,wide,sets=splits()
    requests=read(RUN/'requests.json')
    assert len(requests)==80 and set(requests)=={s['key'] for s in shots}
    fit=[s for s in shots if s['split']=='train']
    dev=[s for s in shots if s['split']=='dev']
    order=np.random.default_rng(17).permutation(len(fit))
    fit=[fit[j] for j in order]
    assert len(fit)==64 and len(dev)==16
    rank=install(engine.dit)
    assert {id(p) for p in rank.parameters()}=={id(p) for p in engine.dit.parameters() if p.requires_grad}
    assert not any(p.requires_grad for m in (driver.encoder.model,engine.vae,engine.image) for p in m.parameters())
    cfg=dict(contract=CONTRACT,rank=RANK,parameters=sum(p.numel() for p in rank.parameters()),
        tuned=[n for n,p in engine.dit.named_parameters() if p.requires_grad],epochs=1,steps=64,seed=17,batch=1,
        train_order=[s['key'] for s in fit],dev=[s['key'] for s in dev],groups=sets,lr=.001,weight_decay=.01,
        optimizer='AdamW',clip=1.,request_sha=sha(RUN/'requests.json'),checkpoint=flash.WEIGHTS,
        adapter_base=engine.identity['projection_sha256'],vendor=engine.identity['upstream'],
        sources={f:sha(Path(__file__).parent/f) for f in FILES},precision='bf16 autocast, fp32 rank',
        selection='fixed final epoch',loss='weighted post-Wan L1 + 0.5 signed spatial differences L1 + 0.15 latent L1')
    optim=torch.optim.AdamW(rank.parameters(),lr=.001,weight_decay=.01)
    print('rank trainable',cfg['parameters'],cfg['tuned'])
    resume=DIR/'resume.pt'
    rows=[]
    if resume.exists():
        checkpoint=torch.load(resume,map_location='cpu',weights_only=True)
        assert checkpoint['config']==cfg
        rank.load_state_dict(checkpoint['model'])
        optim.load_state_dict(checkpoint['optimizer'])
        rows=checkpoint['history']
        assert len(rows)==checkpoint['step']
        torch.set_rng_state(checkpoint['rng'])
        torch.cuda.set_rng_state(checkpoint['cuda_rng'])
        print('resume',len(rows))
    else:
        assert not WEIGHT.exists() and not torch.count_nonzero(rank.up.weight)
        save(DIR/'config.json',cfg)
        snapshot(resume,rank,optim,cfg,0,[])
    for i,spec in enumerate(fit,1):
        if i<=len(rows):continue
        t=stamp()
        k=spec['key']
        optim.zero_grad(set_to_none=True)
        loss,r=batch(engine,driver,spec,wide[k],requests[k])
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(rank.parameters(),1.,error_if_nonfinite=True)
        assert torch.isfinite(loss) and all(p.grad is not None for p in rank.parameters())
        optim.step()
        assert all(torch.isfinite(p).all() for p in rank.parameters())
        r.update(step=i,grad_norm=float(norm),seconds=stamp()-t,peak_gib=torch.cuda.max_memory_allocated()/2**30,
                 update_rms=float(rank.up.weight.detach().square().mean().sqrt()))
        rows.append(r)
        print('fit',i,k,round(r['loss'],5),'grad',round(r['grad_norm'],5),'rms',round(r['update_rms'],6),
              round(r['seconds'],2),'s',round(r['peak_gib'],2),'GiB',flush=True)
        if i%4==0 or i==1:
            snapshot(resume,rank,optim,cfg,i,rows)
            save(DIR/'steps.json',rows)
        del loss
        engine.vae.model.clear_cache()
    assert len(rows)==64 and torch.count_nonzero(rank.up.weight)>0
    assert cfg['sources']=={f:sha(Path(__file__).parent/f) for f in FILES}
    if not WEIGHT.exists():snapshot(WEIGHT,rank,optim,cfg,64,rows)
    stored=torch.load(WEIGHT,map_location='cpu',weights_only=True)
    rank.requires_grad_(False).eval()
    assert all(torch.equal(v.cpu(),stored['model'][n]) for n,v in rank.state_dict().items())
    assert not any(p.requires_grad or p.grad is not None for n,p in engine.dit.named_parameters() if 'control_adapter.rank.' not in n)
    optim.zero_grad(set_to_none=True)
    with torch.no_grad():
        rank.up.weight.zero_()
        before=evaluate(engine,driver,dev,wide,requests,'before')
        rank.load_state_dict(stored['model'])
        after=evaluate(engine,driver,dev,wide,requests,'after')
    for a,b in zip(before,after):
        assert all(a[n]==b[n] for n in ('source_sha','noise_sha','truth_sha','camera','features','counts','key'))
    summary=dict(seconds=stamp()-start,sha256=sha(WEIGHT),ntrain=len(rows),ndev=len(before),
        changed_dev=sum(a['output_sha']!=b['output_sha'] for a,b in zip(before,after)),
        train_pairs=[[r['key'],r['truth_sha']] for r in rows],
        frozen_verified=True,peak_gib=torch.cuda.max_memory_allocated()/2**30)
    for name,data in [('before',before),('after',after)]:
        summary[name]={m:float(np.mean([v[m] for v in data if v[m] is not None]))
                       for m in ('loss','color','gradient','latent','mae','outside_mae','side_mae')}
    save(DIR/'summary.json',summary)
    print('dev',summary['before'],summary['after'])
