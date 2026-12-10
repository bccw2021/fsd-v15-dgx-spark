"""Only the new unsupported-view head trains. Raw pixels and labels never condition inference."""
import argparse, random
from pathlib import Path
from .shared import D, OLD, TRAIN, read, sha
from .engine import MemoryEngine, history
from V2.atlas_factor.train import atom
from V2.atlas_views.runtime import torch, np, save, load, stamp, digest, path, load_model

T=D/'training'

@torch.no_grad()
def collect(engine):
    old=read(OLD/'training/config.json')
    assert sha(OLD/'inputs/manifest.json')==old['source']
    pairs={}
    evidence={}
    for src in TRAIN:
        obs=history(src)
        start,e,f,d=engine.encode(obs)
        for traj in ('pan_left','pan_right'):
            key=src+'-'+traj
            c,stats=engine.condition(obs,path(traj,61),e,f,d)
            fp=OLD/'training/targets'/(key+'.pt')
            assert sha(fp)==old['cache'][key]
            bundle=load(fp)
            assert torch.equal(start.cpu(),bundle['start']) and stats['rays']==bundle['rays']
            # Original weighted, fully bounded new-region masks are in index 1.
            mask=bundle['m'][1].cuda() * c[0,1:,-1]
            assert mask.sum()>0 and torch.isfinite(c).all()
            assert torch.equal(c[0,:,720:1104],f[-1:].expand(16,-1,-1,-1))
            pairs[key]=(start,c,bundle['z'],mask)
            evidence[key]=dict(condition=digest(c),start=digest(start),label=old['cache'][key],
                weight=float(mask.sum()),valid=int((mask>0).sum()),maps=engine.store_maps(key),**stats)
            print(key,'new',stats['new'],'history',stats['supported'],'train',int((mask>0).sum()),flush=True)
    return pairs,evidence

def objective(net,pair,seed):
    start,c,target,weight=pair
    g=torch.Generator(device='cuda').manual_seed(seed)
    z=torch.randn((1,48,16,16,28),generator=g,device='cuda')
    z[:,:,:1]=start
    t=torch.ones(1,16,device='cuda')
    t[:,0]=0
    with torch.autocast('cuda',dtype=torch.bfloat16):
        v=net(z,t,c,temporal_causal=True,chunk_size=2,cond_drop=torch.zeros(1,dtype=torch.bool,device='cuda'))
    err=(v[:,:,1:].float()-(target.cuda()[:,:,1:]-z[:,:,1:])).square().mean(1)
    return (err*weight).sum()/weight.sum()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume',type=Path)
    args=parser.parse_args()
    T.mkdir(exist_ok=True)
    if (T/'result.json').exists():raise FileExistsError(T)
    engine=MemoryEngine()
    head=engine.model.net.pose_encoder
    torch.manual_seed(17)
    for m in head.delta.modules():
        if isinstance(m,torch.nn.Linear):m.reset_parameters()
    torch.nn.init.zeros_(head.delta[-1].weight)
    torch.nn.init.zeros_(head.delta[-1].bias)
    head.enabled=True
    graph,_=load_model(16,256,448,checkpointing=False)
    net=graph.net.eval().requires_grad_(False)
    net.pose_encoder=head
    delta=head.delta.requires_grad_(True)
    assert {id(p) for p in net.parameters() if p.requires_grad}=={id(p) for p in delta.parameters()}
    opt=torch.optim.AdamW(delta.parameters(),lr=1.e-4,weight_decay=.01)
    t0=stamp()
    pairs,meta=collect(engine)
    prep=stamp()-t0
    order=[]
    for e in range(2):
        keys=list(pairs)
        random.Random(17+e).shuffle(keys)
        order+=keys
    cfg=dict(order=order,epochs=2,batch=1,params=sum(p.numel() for p in delta.parameters()),
             architecture='388-16-6912 SiLU, missing-support gate',precision='bf16 autocast, fp32 AdamW',
             lr=.0001,weight_decay=.01,clip=1.,noise_seed='17 + step',seed=17,t=1.,
             objective='masked new-direction velocity MSE, no target in denoiser',selection='fixed step 24',
             labels=meta,plan=sha(D/'PLAN.md'),weights=engine.provenance['weights'],input_manifest=sha(OLD/'inputs/manifest.json'),
             code={p:sha(Path(__file__).with_name(p)) for p in ['route.py','engine.py','train.py','shared.py']})
    save(T/'environment.json',engine.provenance)
    save(T/'config.json',cfg)
    log=[]
    if args.resume:
        state=load(args.resume)
        assert state['config']==cfg
        delta.load_state_dict(state['delta']);opt.load_state_dict(state['optimizer']);log=state['log']
    for i,key in enumerate(order,1):
        if i<=len(log):continue
        then=stamp();opt.zero_grad(set_to_none=True)
        loss=objective(net,pairs[key],17+i)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(delta.parameters(),1.,error_if_nonfinite=True)
        assert norm>0 and torch.isfinite(loss)
        opt.step()
        log.append(dict(step=i,key=key,epoch=(i-1)//12+1,loss=loss.item(),norm=norm.item(),seconds=stamp()-then))
        save(T/'log.json',log)
        print(i,key,round(loss.item(),5),round(log[-1]['seconds'],2),flush=True)
        if i%12==0:
            atom(dict(step=i,epoch=i//12,config=cfg,log=log,optimizer=opt.state_dict(),delta=delta.state_dict(),
                      resume=str(args.resume) if args.resume else None),T/f'step-{i}.pt')
    last=load(T/'step-24.pt')
    assert all(torch.equal(v.cpu(),last['delta'][k]) for k,v in delta.state_dict().items())
    save(T/'result.json',dict(config=sha(T/'config.json'),log=sha(T/'log.json'),prep_s=prep,
             fit_s=sum(r['seconds'] for r in log),peak_GiB=torch.cuda.max_memory_allocated()/2**30,
             sha={p.name:sha(p) for p in T.glob('step-*.pt')}))
if __name__=='__main__':main()
