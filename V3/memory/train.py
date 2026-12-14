"""Continue fitting only the camera adapter. Geometry and traffic labels are loss-only."""
from types import SimpleNamespace
from pathlib import Path
import json,os
import numpy as np
import torch
from V3.common import ROOT,sha,digest,read,save,stamp
from V3 import codec,flash
from V3.turn.adapter import install,CONTRACT
from V3.turn.frozen import read_weights,EXPECTED
from V3.turn.train import forecast
from .paths import RUN
from .source import build
from .loss import compute

DIR=RUN/'fit'
CODE=('loss.py','train.py','bank.py','motion.py','source.py','paths.py','PLAN.md','run.sh','launch.py')
def mirror(poses):
    m=np.diag([-1.,1.,1.,1.])
    return m@poses@m

@torch.no_grad()
def observe(engine,driver,rec,flip):
    key=rec['key']
    assert rec['split']=='train'
    t=np.asarray(rec['times_s'])
    for field in ('steer_time_s','speed_time_s'):
        age=t-np.asarray(rec[field])
        assert np.all((age>=0)&(age<=.1))
    with np.load(RUN/'data'/(key+'.npz'),allow_pickle=False) as packet:
        wide=packet['wide']
        k=packet['K']
        assert np.array_equal(packet['ids'],rec['ids'][-4:]) and np.array_equal(packet['times'],t[-4:])
    assert digest(wide)==rec['rgb_sha256']
    poses=np.array(rec['poses_m'],dtype=np.float64)
    if flip:
        wide=wide[:,:,::-1].copy()
        poses=mirror(poses)
        assert k[0,2]==223.5
    hist=wide[:,:,192:-192].copy()
    driver.encoder.reset(key)
    for rgb,ts in zip(hist,t[-4:],strict=True):
        last=driver.encoder.step(rgb,float(ts),key,float(k[0,0]))
    f=last['features'][None]
    shot=SimpleNamespace(driver=dict(shared=dict(sha256=digest(f),call=4),key=key,cutoff_frame=rec['anchor']),
        K=k,poses_m=poses,depth_m=last['depth_m'],feature=f,history_feature=f,history_rgb=hist,
        history_wide_rgb=wide,history_times_s=t[-4:],history_speed_mps=rec['speed_mps'][-4:])
    z,info,draft,regions,_,_=build(engine,driver,shot,'track',flip=flip)
    controls=flash.camera_inputs(k,poses,poses)
    clip=engine.image.encode_image([draft[:1]])
    noise=torch.randn(flash.SHAPE,generator=torch.Generator('cpu').manual_seed(17)).to('cuda',torch.bfloat16)
    audit=dict(key=key,flip=flip,split='train',source=digest(z),noise=digest(noise),feature=info['feature_used'],
               motion=len(info['retrieval']['tracking']['proposals']),bank=info['retrieval']['bank']['hits'],
               history_sha=info['retrieval']['bank']['sha256'],camera=digest(poses),cutoff_frame=rec['anchor'])
    return z,controls,clip,noise,regions,audit,shot

@torch.no_grad()
def labels(engine,shot,row,flip):
    key=row['key']
    file=RUN/'data'/(key+'.npz')
    assert sha(file)==row['sha256']
    with np.load(file,allow_pickle=False) as f:
        truth=f['target']
        assert np.array_equal(f['target_ids'],shot.driver['cutoff_frame']+np.arange(0,17,2))
        assert f['target_times'][0]==shot.history_times_s[-1] and (abs(np.diff(f['target_times'])-.1)<.01).all()
    assert digest(truth)==row['target_sha256']
    with np.load(RUN/'vehicles'/(key+'.npz')) as f:mask=f['mask']
    evidence=read(RUN/'vehicles'/(key+'.json'))['stats']
    assert evidence['target_sha256']==row['target_sha256'] and digest(mask)==evidence['mask_sha256']
    # Suppress moving objects in pairwise geometry, including the actual cutoff boxes.
    current=np.zeros((1,256,448),bool)
    for l,t,r,b,_ in read(RUN/'vehicles'/('cutoff-'+key+'.json'))['boxes']:
        current[0,int(t):int(np.ceil(b)),max(0,int(l)-192):max(0,int(np.ceil(r))-192)]=True
    car=np.concatenate([current,mask])
    if flip:truth=truth[:,:,::-1].copy();car=car[:,:,::-1].copy()
    assert np.array_equal(truth[0],shot.history_rgb[-1])
    rgb=torch.as_tensor(truth,device='cuda').permute(0,3,1,2).float()/127.5-1
    roi=torch.as_tensor(car,device='cuda')[:,None].float()
    actual=np.deg2rad(row['real_yaw_right_deg'])*(-1 if flip else 1)
    return rgb,codec.encode(engine.vae,rgb),roi,rgb.new_tensor(actual)

def batch(engine,driver,rec,row,flip):
    z,controls,clip,noise,masks,audit,shot=observe(engine,driver,dict(rec,rgb_sha256=row['rgb_sha256']),flip)
    output=forecast(engine,z,controls,clip,noise,masks)
    pred=engine.vae.single_decode(output.contiguous().bfloat16(),'cuda')[0].transpose(0,1).float()
    # Recorded yaw, images and car supervision first enter computation here, after generation.
    truth,target,cars,actual=labels(engine,shot,row,flip)
    yaw=np.arctan2(shot.poses_m[1:,0,2],shot.poses_m[1:,2,2])
    # Preserve pre-decode training features for a separate, frozen-readout diagnostic.
    cache=DIR/'latents'
    cache.mkdir(exist_ok=True)
    item=cache/(rec['key']+('-flip' if flip else '')+'.npz')
    if not item.exists():
        with item.with_suffix('.tmp').open('wb') as f:
            np.savez(f,source=z.float().cpu().numpy(),prediction=output.detach().float().cpu().numpy(),
                    target=target.float().cpu().numpy(),mask=cars.cpu().numpy().astype(bool),
                    missing=masks['void'].cpu().numpy(),poses=shot.poses_m)
        item.with_suffix('.tmp').replace(item)
    loss,parts=compute(pred,truth,output,target,masks,controls,cars,pred.new_tensor(shot.K),pred.new_tensor(yaw),actual)
    return loss,dict(**audit,**parts,truth=row['target_sha256'],output=digest(output))

def snapshot(path,rank,opt,cfg,rows):
    temp=path.with_suffix('.tmp')
    torch.save(dict(model=rank.state_dict(),config=cfg,optimizer=opt.state_dict(),epoch=int(len(rows)==cfg['steps']),
        step=len(rows),history=json.loads(json.dumps(rows,allow_nan=False)),rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state()),temp)
    os.replace(temp,path)

def run(engine,driver,stage):
    assert stage=='train' and torch.is_grad_enabled()
    torch.manual_seed(17)
    start=stamp()
    DIR.mkdir(exist_ok=True)
    rows=read(RUN/'data/index.json')
    requests=read(RUN/'data/requests.json')
    idx={r['key']:r for r in rows}
    assert len(rows)==len(idx)==len(requests)==32 and idx.keys()==requests.keys()
    assert all(r['split']=='train' and r['video_sha256']==requests[r['key']]['video_sha256'] for r in rows)
    for field in ('day','video_sha256','route'):
        other=read(ROOT/'runs/v2-camera-wide-20261213/wide/index.json')
        assert not {r[field] for r in rows}&{r[field] for r in other if r['split']!='train'}
    order=[[r['key'],False] for r in rows]+[[r['key'],True] for r in rows if r['angle_deg']< -13.61]
    assert len(order)==50
    np.random.default_rng(17).shuffle(order)
    rank=install(engine.dit)
    rank.load_state_dict(read_weights())
    rank.train().requires_grad_(True)
    assert {id(p) for p in rank.parameters()}=={id(p) for p in engine.dit.parameters() if p.requires_grad}
    for module in (engine.vae,engine.image,driver.encoder.model):
        assert not any(p.requires_grad for p in module.parameters())
    cfg=dict(contract=CONTRACT,parameters=sum(p.numel() for p in rank.parameters()),seed=17,checkpoint=flash.WEIGHTS,
        weights_sha256=EXPECTED,parent_steps=64,steps=len(order),order=order,batch=1,epochs=1,optimizer='AdamW',
        optimizer_restart=True,lr=.00035,weight_decay=.01,max_norm=1.,precision='fp32 rank, bf16 backbone',
        fixed_final=True,model=engine.identity['projection_sha256'],
        weights=dict(color=1.,spatial=.5,latent=.15,geometry=.6,vehicle=.6,vehicle_edge=.9),
        updated=[n for n,p in engine.dit.named_parameters() if p.requires_grad],
        files={n:sha(Path(__file__).parent/n) for n in CODE},
        inputs={n:sha(RUN/n) for n in ['data/index.json','data/requests.json','history/train.json','vehicles/train.json']})
    opt=torch.optim.AdamW(rank.parameters(),lr=cfg['lr'],weight_decay=.01)
    resume=DIR/'resume.pt'
    done=[]
    target=DIR/'adapter.pt'
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=True)
        assert state['config']==cfg
        rank.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng']);torch.cuda.set_rng_state(state['cuda_rng'])
        done=state['history']
        assert len(done)==state['step']
        print('resuming',len(done))
    else:
        assert not target.exists()
        save(DIR/'config.json',cfg)
        snapshot(resume,rank,opt,cfg,done)
    for i,(key,flip) in enumerate(order,1):
        if i<=len(done):continue
        t=stamp()
        opt.zero_grad(set_to_none=True)
        loss,result=batch(engine,driver,requests[key],idx[key],flip)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(rank.parameters(),1.,error_if_nonfinite=True)
        assert torch.isfinite(loss) and all(p.grad is not None for p in rank.parameters())
        opt.step()
        assert all(torch.isfinite(p).all() for p in rank.parameters())
        result.update(step=i,grad_norm=float(norm),seconds=stamp()-t,peak_gib=torch.cuda.max_memory_allocated()/2**30)
        done.append(result)
        snapshot(resume,rank,opt,cfg,done)
        save(DIR/'steps.json',done)
        print('fit',i,key,'flip',flip,'loss',round(result['loss'],5),'grad',round(float(norm),6),
            'pixels',result['vehicle_pixels'],'geo',round(result['geometry'],5),'seconds',round(result['seconds'],3))
        del loss
        engine.vae.model.clear_cache()
    assert len(done)==50 and all(sha(Path(__file__).parent/n)==h for n,h in cfg['files'].items())
    assert not any(p.grad is not None or p.requires_grad for n,p in engine.dit.named_parameters() if 'control_adapter.rank.' not in n)
    if not target.exists():snapshot(target,rank,opt,cfg,done)
    state=torch.load(target,weights_only=True,map_location='cpu')
    assert state['history']==done and state['epoch']==1
    assert all(torch.equal(x.cpu(),state['model'][n]) for n,x in rank.state_dict().items())
    before=read_weights()
    delta={n:float((x-before[n]).abs().max()) for n,x in state['model'].items()}
    assert max(delta.values())>0
    opt.zero_grad(set_to_none=True)
    rank.requires_grad_(False).eval()
    save(DIR/'summary.json',dict(steps=len(done),windows=len(idx),real_right=14,real_left=18,augmented=18,
        seconds=stamp()-start,sha256=sha(target),peak_gib=max(r['peak_gib'] for r in done),delta_max=delta,
        vehicle_steps=sum(r['vehicle_pixels']>0 for r in done),geometry_steps=sum(r['background_support']>0 for r in done)))
