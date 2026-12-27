"""Train only the target-side controller. Labels are read after generating nine frames."""
from unittest.mock import patch
import numpy as np
import torch
from V3.common import ROOT,digest,read,save,sha,stamp
from V3.memory.paths import RUN as MEMORY
from V3.memory import train as reference
from V3.memory.loss import compute
from V3.turn.train import forecast
from . import control,draft
from .predict import RUN,FIT,sources

def batch(ctx,req,record):
    engine=ctx.engine
    assert req['base'] is None and req['key']==record['key'] and req['route']==record['route']
    held={}
    def build(*args,**kwargs):
        z,info,clip,masks,elapsed,ids,spatial=draft.build(*args,**kwargs)
        held.update(spatial=spatial,visual=info['visual_sha256'],geometry=info['geometry_sha256'])
        return z,info,clip,masks,elapsed,ids
    # The existing loader opens only historical fields of the selected packet.
    with patch.object(reference,'build',build):
        z,controls,clip,noise,masks,evidence,shot=reference.observe(
            engine,ctx.driver,dict(req,rgb_sha256=record['rgb_sha256']),False)
    cam=control.prepare(engine,held['spatial'],masks)
    try:
        pred=forecast(engine,z,controls,clip,noise,masks)
        video=engine.vae.single_decode(pred.contiguous().bfloat16(),'cuda')[0].transpose(0,1).float()
        assert digest(z)==evidence['source']
        delta,weight,changed=cam.last
    finally:
        control.release(cam)
    # The target video, measured rotation and vehicle regions are loss-only.
    truth,label,vehicles,actual=reference.labels(engine,shot,record,False)
    yaw=np.arctan2(shot.poses_m[1:,0,2],shot.poses_m[1:,2,2])
    loss,parts=compute(video,truth,pred,label,masks,controls,vehicles,video.new_tensor(shot.K),
                       video.new_tensor(yaw),actual)
    return loss,dict(**evidence,**parts,route=record['route'],truth=record['target_sha256'],
        output=digest(pred),visual_sha=held['visual'],geometry_sha=held['geometry'],gate_mean=float(weight.mean()),
        delta_rms=float(delta.square().mean().sqrt()),changed=int(changed))

def configuration(net,rows):
    ordered=sorted(rows)
    np.random.default_rng(17).shuffle(ordered)
    files=sources(False)
    for name in ('V4/train.py','V3/memory/train.py','V3/memory/loss.py','V3/turn/train.py','V3/memory/motion.py'):
        files[name]=sha(ROOT/name)
    return dict(architecture='v4-target-geometry-32',seed=17,order=ordered,steps=len(rows),epochs=1,batch=1,
        lr=.0005,optimizer='AdamW',weight_decay=.01,clip_norm=1.,precision='FP32 controller, BF16 FlashRender',
        weights=dict(color=1.,spatial=.5,latent=.15,geometry=.6,vehicle=.6,vehicle_edge=.9),
        fixed_final=True,parameters=sum(p.numel() for p in net.parameters()),
        names=[n for n,_ in net.named_parameters()],trainable='control_adapter.extra',files=files,
        requests='frozen CAN joint camera prediction, base=None',steps_with_gradient=[4],
        inputs={n:sha(MEMORY/n) for n in ['data/index.json','data/requests.json','history/train.json','vehicles/train.json']})

def run(ctx,task):
    assert task=='fit' and torch.is_grad_enabled()
    engine=ctx.engine
    torch.manual_seed(17)
    start=stamp()
    torch.cuda.reset_peak_memory_stats()
    cam=control.install(engine)
    engine.dit.eval().requires_grad_(False)
    net=cam.extra.train().requires_grad_(True)
    assert {id(p) for p in net.parameters()}=={id(p) for p in engine.dit.parameters() if p.requires_grad}
    for frozen in (engine.image,engine.vae,ctx.driver.encoder.model,cam.rank,cam.base,ctx.tracks):
        assert not any(p.requires_grad for p in frozen.parameters())
    rows={r['key']:r for r in read(MEMORY/'data/index.json')}
    requests=read(MEMORY/'data/requests.json')
    assert rows.keys()==requests.keys() and len(rows)==32 and all(
        r['split']==requests[k]['split']=='train' and r['video_sha256']==requests[k]['video_sha256']
        for k,r in rows.items())
    others=read(ROOT/'runs/v2-camera-wide-20261213/wide/index.json')
    for field in ('route','day','video_sha256'):
        assert not {r[field] for r in rows.values()}&{r[field] for r in others if r['split']!='train'}
    cfg=configuration(net,rows)
    d=FIT.parent
    d.mkdir(exist_ok=True)
    resume=d/'resume.pt'
    opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    history=[]
    assert not FIT.exists()
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=True)
        assert state['config']==cfg
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        torch.cuda.set_rng_state(state['cuda_rng'])
        history=state['history']
        assert len(history)==state['step']
    else:
        save(d/'config.json',cfg)
        reference.snapshot(resume,net,opt,cfg,history)
    initial={n:x.detach().clone() for n,x in net.named_parameters()}
    for step,key in enumerate(cfg['order'],1):
        if step<=len(history):continue
        before=stamp()
        opt.zero_grad(set_to_none=True)
        loss,row=batch(ctx,requests[key],rows[key])
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),cfg['clip_norm'],error_if_nonfinite=True)
        assert torch.isfinite(loss) and float(norm)>0 and all(p.grad is not None for p in net.parameters())
        assert all(p.grad is None for p in engine.dit.parameters() if not p.requires_grad)
        opt.step()
        assert all(torch.isfinite(p).all() for p in net.parameters())
        row.update(step=step,grad_norm=float(norm),seconds=stamp()-before,peak_gib=torch.cuda.max_memory_allocated()/2**30)
        history.append(row)
        reference.snapshot(resume,net,opt,cfg,history)
        save(d/'steps.json',history)
        print('fit',step,key,'loss',round(row['loss'],6),'grad',round(float(norm),5),'rms',round(row['delta_rms'],6),round(row['seconds'],2),'s',flush=True)
        del loss
        engine.vae.model.clear_cache()
    assert configuration(net,rows)==cfg and len(history)==32 and history[0]['changed']==0
    assert all(r['changed']>0 for r in history[1:])
    reference.snapshot(FIT,net,opt,cfg,history)
    state=torch.load(FIT,map_location='cpu',weights_only=True)
    assert state['history']==history and state['epoch']==1 and state['step']==32
    assert all(torch.equal(x.cpu(),state['model'][k]) for k,x in net.state_dict().items())
    diff={n:float((initial[n]-t.detach()).abs().max()) for n,t in net.named_parameters()}
    opt.zero_grad(set_to_none=True)
    net.eval().requires_grad_(False)
    save(d/'summary.json',dict(steps=32,windows=32,routes=len({r['route'] for r in rows.values()}),
        parameters=cfg['parameters'],sha256=sha(FIT),peak_gib=max(r['peak_gib'] for r in history),
        vehicle_steps=sum(r['vehicle_pixels']>0 for r in history),
        geometry_steps=sum(r['background_support']>0 for r in history),seconds=sum(r['seconds'] for r in history),
        launch_seconds=stamp()-start,delta_since_launch=diff))
