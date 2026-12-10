"""Train a small modulation branch. No teacher latents enter the denoiser."""
from pathlib import Path
import time, random, json, argparse
from .adapt import AdaptEngine, OUT, history
from V2.atlas_views.runtime import torch, np, save, load, sha, read, digest, load_model, path, stamp, RUN
from .align import Calibrated
T=OUT/'training'
TRAIN=['n00','n03','n06','n09','n12','n15']


def atom(obj,p):
    tmp=p.with_suffix('.part')
    torch.save(obj,tmp)
    tmp.replace(p)


@torch.no_grad()
def prepare(engine):
    from miniworld.vae.codec import vae_encode
    labels=read(OUT/'labels/index.json')
    cache=T/'targets';cache.mkdir(parents=True,exist_ok=True)
    for src in TRAIN:
        obs=history(src)
        start,e,f,d=engine.encode(obs)
        for traj in ('pan_left','pan_right'):
            key=src+'-'+traj
            file=OUT/'labels'/(key+'.npz')
            assert sha(file)==labels[key]['sha']
            c,stats=engine.condition(obs,path(traj,61),e,f,d)
            p=cache/(key+'.pt')
            if p.exists():
                obj=load(p)
                assert obj['source']==sha(file) and digest(c)==digest(obj['c'])
            else:
                with np.load(file) as a:
                    y=torch.tensor(a['y'],device='cuda').permute(3,0,1,2)[None].float()/127.5-1
                    mass=torch.tensor(a['m'])
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    z=vae_encode(engine.vae,y).float().cpu()
                assert z.shape==(1,48,16,16,28) and torch.isfinite(z).all()
                assert mass.shape==(2,15,16,28)
                atom(dict(c=c.cpu(),start=start.cpu(),z=z,m=mass,source=sha(file),rays=stats['rays']),p)
            print('target ready',key,round(stats['final_support'],4),flush=True)
            yield key,p


def loss(net,example,seed):
    start,c=[example[k].cuda() for k in ('start','c')]
    generator=torch.Generator(device='cuda').manual_seed(seed)
    noise=torch.randn((1,48,16,16,28),device='cuda',generator=generator)
    noise[:,:,:1]=start
    t=torch.ones(1,16,device='cuda')
    t[:,0]=0.
    with torch.autocast('cuda',dtype=torch.bfloat16):
        pred=net(noise,t,c,temporal_causal=True,chunk_size=2,cond_drop=torch.zeros(1,dtype=torch.bool,device='cuda'))
    # Targets and their masks are read only after the model finishes.
    target=example['z'].cuda()[:,:,1:]-noise[:,:,1:]
    err=(pred[:,:,1:].float()-target).square().mean(1)
    m=example['m'].cuda()
    pair=(err*m).sum((1,2,3))/m.sum((1,2,3))
    return pair.mean(),pair


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume',type=Path)
    args=parser.parse_args()
    T.mkdir(exist_ok=True)
    if (T/'result.json').exists():raise FileExistsError('training already complete')
    engine=AdaptEngine()
    assert engine.provenance['weights']==read(RUN/'environment.json')['weights']
    # A separate training graph has a 16-position RoPE table and the exact same frozen weights.
    graph,_=load_model(16,256,448,checkpointing=False)
    net=graph.net.eval().requires_grad_(False)
    torch.manual_seed(17)
    model=Calibrated(engine.model.net.pose_encoder).cuda()
    net.pose_encoder=model
    delta=model.delta
    assert {id(p) for p in net.parameters() if p.requires_grad}=={id(p) for p in delta.parameters()}
    opt=torch.optim.AdamW(delta.parameters(),lr=1e-4,weight_decay=.01)
    begin=stamp()
    def update(example,i,real=True):
        opt.zero_grad(set_to_none=True)
        l,pair=loss(net,example,17+i)
        l.backward()
        norm=torch.nn.utils.clip_grad_norm_(delta.parameters(),1.,error_if_nonfinite=True)
        assert torch.isfinite(l) and norm>0
        if real:opt.step()
        return dict(loss=l.item(),seen=pair[0].item(),new=pair[1].item(),grad=norm.item())
    pairs={}
    for key,file in prepare(engine):
        pairs[key]=file
        if len(pairs)==1:print('first batch gradient check, no update',update(load(file),0,False),flush=True)
    seconds=stamp()-begin
    order=[]
    for e in range(2):
        keys=list(pairs)
        random.Random(17+e).shuffle(keys)
        order+=keys
    cfg=dict(architecture='451-16-6912, zero output, frozen V2 with 61-view alignment',params=sum(p.numel() for p in delta.parameters()),
             order=order,lr=.0001,weight_decay=.01,clip=1.,batch=1,seed=17,iterations=24,epochs=2,
             time=1.,loss='equal seen/new masked velocity MSE, latent 1..15',precision='bf16 autocast + float32 optimizer',
             training='only delta, no supervised values in model input',optimizer='AdamW',selected='fixed-24',
             cache={k:sha(p) for k,p in pairs.items()},source=sha(OUT/'inputs/manifest.json'),
             protocol=sha(OUT/'ADAPT.md'),files={p:sha(Path(__file__).with_name(p)) for p in ['align.py','train.py','adapt.py','experiment.py','labels.py']},
             weights=engine.provenance['weights'])
    save(T/'environment.json',engine.provenance)
    save(T/'config.json',cfg)
    rows=[]
    if args.resume:
        state=load(args.resume)
        assert state['config']==cfg
        delta.load_state_dict(state['adapter']);opt.load_state_dict(state['optimizer']);rows=state['log']
    before=digest(delta.proj[-1].weight)
    for i,key in enumerate(order,1):
        if i<=len(rows):continue
        now=stamp()
        result=update(load(pairs[key]),i)
        row=dict(step=i,epoch=1+(i-1)//12,key=key,noise_seed=17+i,**result,seconds=stamp()-now)
        rows.append(row)
        print(i,key,round(result['loss'],6),round(row['seconds'],3),flush=True)
        save(T/'log.json',rows)
        if i%12==0:
            atom(dict(adapter=delta.state_dict(),optimizer=opt.state_dict(),config=cfg,log=rows,step=i,epoch=i//12,
                      resume=str(args.resume) if args.resume else None),T/f'step-{i}.pt')
    assert before!=digest(delta.proj[-1].weight)
    state=load(T/'step-24.pt')
    assert all(torch.equal(v.cpu(),state['adapter'][k]) for k,v in delta.state_dict().items())
    save(T/'result.json',dict(config=cfg,checkpoints={p.name:sha(p) for p in T.glob('step-*.pt')},
        preparation_s=seconds,fit_s=sum(r['seconds'] for r in rows),peak_GiB=torch.cuda.max_memory_allocated()/2**30,
        before=before,after=digest(delta.proj[-1].weight),reloaded=True))
if __name__=='__main__':main()
