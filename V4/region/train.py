"""Fit on 26 drives/windows. No future frames loaded until the forecast has been decoded."""
from types import SimpleNamespace
from statistics import mean
import numpy as np
import torch
from V3.common import ROOT,read,save,sha,digest,stamp
from V3.memory import train as history
from V3.memory.loss import compute
from V3.turn.adapter import bind
from V3 import flash
from V4.predict import sources
from .worker import RUN
from .cache import DATA,MEM,split,step
from .control import RegionControl,advance,stats,LIMITS
from .supervision import loss as correspond

FIT=RUN/'fit'
WEIGHT=FIT/'control.pt'
COEF=dict(color=1.,spatial=.5,latent=.15,geometry=.6,vehicle=.6,vehicle_edge=.9,identity=.3,landmark=.3)

def config(net,train,dev):
    files=sources(False)
    for name in ('PLAN.md','run.sh','worker.py','control.py','train.py','cache.py','supervision.py','__init__.py'):
        key='V4/region/'+name
        files[key]=sha(ROOT/key)
    for p in (DATA/'index.json',RUN/'labels/index.json',ROOT/'V3/memory/loss.py',ROOT/'V3/memory/train.py'):
        files[str(p.relative_to(ROOT))]=sha(p)
    return dict(model='V4.region',names=list(net.state_dict()),parameters=sum(p.numel() for p in net.parameters()),
        optimizer='AdamW',lr=.003,decay=.01,clip=1.,batch=1,epochs=1,seed=17,steps=len(train),
        order=train,dev=dev,weights=COEF,files=files,limits=list(LIMITS),start='new parameters',
        trainable='RegionControl only, FP32. Frozen FlashRender BF16.',
        flow='scheduled velocity corrections on last two steps, backpropagate through the final frozen FlashRender call')

def data(k,idx):
    files=read(DATA/'index.json')['files']
    path=DATA/(k+'.pt')
    meta=read(path.with_suffix('.json'))
    assert sha(path.with_suffix('.json'))==files[k] and sha(path)==meta['sha256']
    assert meta['route']==idx[k]['route'] and meta['evidence']['cutoff_frame']==idx[k]['anchor']
    packet=torch.load(path,weights_only=True,map_location='cuda')
    assert digest(packet['z'])==meta['evidence']['source'] and digest(packet['zero'])==meta['zero']
    assert set(packet)=={'x','v','zero','masks','camera','clip','visual','geo','steps','z'}
    return packet,meta

def forecast(e,net,d,mode):
    if mode=='zero':return d['zero'],[]
    stages=[]
    ctl=net.condition(d['visual'],d['geo'],d['masks'])
    sched=flash.scheduler()
    n=d['steps']
    sched.set_timesteps(n,shift=5)
    if mode=='dual':
        x,part=advance(net,ctl,d['z'],d['x'],d['v'],sched,n-2)
        stages.append(stats(part))
    else:
        assert mode=='last'
        x=sched.step(d['v'],sched.timesteps[n-2],d['x'])
    # Final transformer has no trainable weights. Its input derivative carries
    # the effect of the penultimate correction to the decoded image losses.
    bind(e.dit,d['masks'])
    try:
        v=step(e,x,d['z'],d['clip'],d['camera'],sched,n-1)
    finally:
        e.dit.control_adapter.regions=None
    z,part=advance(net,ctl,d['z'],x,v,sched,n-1)
    stages.append(stats(part))
    return z,stages

def batch(ctx,net,k,idx,req,mode):
    e=ctx.engine
    d,meta=data(k,idx)
    r,q=idx[k],req[k]
    assert (meta['stage']=='fit')==torch.is_grad_enabled()
    pred,stages=forecast(e,net,d,mode)
    video=e.vae.single_decode(pred.contiguous().bfloat16(),'cuda')[0].transpose(0,1).float()
    # Loss-only fields follow the completed forecast.
    with np.load(MEM/'data'/(k+'.npz'),allow_pickle=False) as f:
        K=f['K']
        shot=SimpleNamespace(driver=dict(cutoff_frame=r['anchor']),history_times_s=q['times_s'][-4:],
                             history_rgb=f['wide'][:,:,192:-192])
    truth,label,cars,actual=history.labels(e,shot,r,False)
    p=np.asarray(q['poses_m'])
    yaw=np.arctan2(p[1:,0,2],p[1:,2,2])
    base,parts=compute(video,truth,pred,label,d['masks'],d['camera'],cars,video.new_tensor(K),video.new_tensor(yaw),actual)
    identity,landmark,counts=correspond(video,truth,k)
    total=base+COEF['identity']*identity+COEF['landmark']*landmark
    parts.update(loss=float(total.detach()),identity=float(identity.detach()),landmark=float(landmark.detach()))
    return total,dict(key=k,route=r['route'],day=r['day'],cutoff=r['anchor'],mode=mode,stages=stages,
                      steps=d['steps'],target=r['target_sha256'],output=digest(pred),source=meta['evidence']['source'],
                      **parts,**counts)

def fit(ctx,net,idx,req,cfg):
    assert not WEIGHT.exists()
    FIT.mkdir(exist_ok=True)
    opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['decay'])
    resume=FIT/'resume.pt'
    records=[]
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=True)
        assert state['config']==cfg and read(FIT/'config.json')==cfg
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        torch.cuda.set_rng_state(state['cuda_rng'])
        records=state['history']
    else:
        save(FIT/'config.json',cfg)
        history.snapshot(resume,net,opt,cfg,records)
    net.train()
    torch.cuda.reset_peak_memory_stats()
    for n,k in enumerate(cfg['order'],1):
        if n<=len(records):continue
        start=stamp()
        opt.zero_grad(set_to_none=True)
        loss,record=batch(ctx,net,k,idx,req,'dual')
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),cfg['clip'],error_if_nonfinite=True)
        head_grads=[float(h.weight.grad.norm()) for h in net.heads]
        assert torch.isfinite(loss) and norm>0 and min(head_grads)>0
        assert not any(p.grad is not None for p in ctx.engine.dit.parameters())
        opt.step()
        assert all(torch.isfinite(p).all() for p in net.parameters())
        record.update(step=n,grad=float(norm),head_grads=head_grads,seconds=stamp()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30)
        records.append(record)
        history.snapshot(resume,net,opt,cfg,records)
        save(FIT/'steps.json',records)
        del loss
        ctx.engine.vae.model.clear_cache()
        print('train',n,k,'loss',round(record['loss'],5),'stages',[round(s['gate_mean'],4) for s in record['stages']],round(record['seconds'],2),'s',flush=True)
    assert len(records)==cfg['steps'] and cfg==config(net,cfg['order'],cfg['dev'])
    history.snapshot(WEIGHT,net,opt,cfg,records)
    save(FIT/'summary.json',dict(sha256=sha(WEIGHT),steps=len(records),parameters=cfg['parameters'],
         routes=len(set(r['route'] for r in records)),fit_seconds=sum(r['seconds'] for r in records),
         peak_gib=max(r['peak_gib'] for r in records),identity_pairs=sum(r['identity_pairs'] for r in records),
         landmark_pairs=sum(r['landmark_pairs'] for r in records)))

@torch.no_grad()
def validate(ctx,net,idx,req,cfg):
    state=torch.load(WEIGHT,weights_only=True,map_location='cpu')
    assert sha(WEIGHT)==read(FIT/'summary.json')['sha256'] and state['config']==cfg
    net.load_state_dict(state['model'])
    net.requires_grad_(False).eval()
    arms={}
    for mode in ('zero','last','dual'):
        rows=[]
        for k in cfg['dev']:
            _,r=batch(ctx,net,k,idx,req,mode)
            rows.append(r)
            ctx.engine.vae.model.clear_cache()
        routes=sorted({x['route'] for x in rows})
        metrics=[*cfg['weights'],'loss','mae']
        by_trip={p:{m:mean(x[m] for x in rows if x['route']==p) for m in metrics} for p in routes}
        vals={m:mean(v[m] for v in by_trip.values()) for m in metrics}
        arms[mode]=dict(windows=rows,by_trip=by_trip,means=vals)
        print('dev',mode,vals,flush=True)
    save(RUN/'dev.json',dict(fit=sha(WEIGHT),validation=cfg['dev'],arms=arms))

def run(ctx,task):
    torch.manual_seed(17)
    idx,req,train,dev=split()
    assert read(DATA/'index.json')['train']==train
    net=RegionControl().cuda()
    cfg=config(net,train,dev)
    assert all(not p.requires_grad for m in (ctx.engine.dit,ctx.engine.image,ctx.engine.vae,ctx.driver.encoder.model,ctx.tracks) for p in m.parameters())
    if task=='fit':fit(ctx,net,idx,req,cfg)
    else:validate(ctx,net,idx,req,cfg)
