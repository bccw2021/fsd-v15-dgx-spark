"""Fit V2's observed-feature-to-Wan mapper on the archived causal video training split."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import os
import platform
import shlex
import sys
import time
import torch

if __package__:
    from .seed_mapper import SeedMapper
else:
    from seed_mapper import SeedMapper

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / 'runs/miniworld-optimize-20261207/cache'
KIND = 'v2-observed-feature-to-wan-seed-v1'
PINNED_CACHE = 'bdaebebd8f98355fb4d5446c9a19f30f5f1f66cbf09a0742447b6d2b60a3dc4f'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def dump(path, data):
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    os.replace(tmp, path)


def get_pairs(cache, rows):
    """Only the latest observed feature and the single observed-frame teacher enter A."""
    x = torch.empty((len(rows),384,16,28), dtype=torch.float32)
    y = torch.empty((len(rows),48,16,28), dtype=torch.float32)
    for i,row in enumerate(rows):
        p = cache/row['file']
        if sha(p) != row['sha256']:
            raise ValueError('Changed cache: '+row['sample_id'])
        record = torch.load(p, weights_only=True, mmap=True, map_location='cpu')
        for key in ('sample_id','source_sha256','partition','route','recording_day'):
            if row[key] != record[key]:
                raise ValueError(f'Mismatch in {key}: '+str(p))
        times = record['history_timestamp_s']
        if not torch.isfinite(times).all() or not (times[1:] > times[:-1]).all() or abs(times[-1].item()-row['cutoff_timestamp_s'])>1e-8:
            raise ValueError('Noncausal history: '+row['sample_id'])
        x[i].copy_(record['uve_features'][-1])
        y[i].copy_(record['initial_latent'][0,:,0])
        if not torch.isfinite(x[i]).all() or not torch.isfinite(y[i]).all():
            raise ValueError('Invalid tensor: '+row['sample_id'])
    return x,y


@torch.no_grad()
def initialize_ridge(model, x, y, ridge):
    # Fit a distinct spatial intercept with shared cross-channel coefficients.
    mx, my = x.mean(0,keepdim=True), y.mean(0,keepdim=True)
    model.center.copy_(mx.mean((2,3),keepdim=True))
    n = x.shape[0]*x.shape[-1]*x.shape[-2]
    scale2 = torch.zeros(384)
    for xb in x.split(12):
        scale2 += (xb-mx).square().sum((0,2,3))/n
    model.scale.copy_(scale2.sqrt().clamp_min(1e-5).reshape(1,384,1,1))
    xx = torch.zeros((384,384),dtype=torch.float64)
    xy = torch.zeros((384,48),dtype=torch.float64)
    for xb,yb in zip(x.split(12), y.split(12)):
        a = ((xb-mx)/model.scale).permute(0,2,3,1).reshape(-1,384)
        b = (yb-my).permute(0,2,3,1).reshape(-1,48)
        xx += (a.T @ a).double()/n
        xy += (a.T @ b).double()/n
    xx.diagonal().add_(ridge)
    weight = torch.linalg.solve(xx,xy).T.float()
    model.readout.weight.copy_(weight[:,:,None,None])
    model.position_bias.copy_(my-model.readout((mx-model.center)/model.scale))
    return my


@torch.no_grad()
def metrics(model, x, y, rows):
    from collections import defaultdict
    grouped = defaultdict(list)
    for start in range(0,len(rows),16):
        end=start+16
        err = (model(x[start:end]).squeeze(2)-y[start:end]).square().mean((1,2,3))
        for row,v in zip(rows[start:end],err):
            grouped[row['route']].append(v.item())
    by_route = {k:sum(v)/len(v) for k,v in grouped.items()}
    return {'window_mse':sum(sum(v) for v in grouped.values())/len(rows),
            'route_equal_mse':sum(by_route.values())/len(by_route),'route_mse':by_route}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,default=CACHE)
    p.add_argument('--out',type=Path,default=HERE/'training/seed')
    p.add_argument('--epochs',type=int,default=8)
    p.add_argument('--threads',type=int,default=4)
    args=p.parse_args()
    if min(args.epochs,args.threads)<1: raise ValueError('Positive epochs and threads required')
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.manual_seed(17)
    torch.use_deterministic_algorithms(True)
    idx=args.cache/'index.json'
    if sha(idx)!=PINNED_CACHE:raise ValueError('Unexpected training index')
    index=json.loads(idx.read_text())
    by_split={k:[r for r in index['samples'] if r['partition']==k] for k in ('train','dev')}
    for key in ('recording_day','route','sample_id','source_sha256'):
        if {r[key] for r in by_split['train']}&{r[key] for r in by_split['dev']}:
            raise ValueError('Train/dev overlap: '+key)
    scope={k:{'windows':len(rows),'routes':sorted({r['route'] for r in rows}),'dates':sorted({r['recording_day'] for r in rows})} for k,rows in by_split.items()}
    plan={'created_utc':datetime.now(timezone.utc).isoformat(),'kind':KIND,
          'source_index':str(idx.resolve()),'index_sha256':sha(idx),'cache_identity_sha256':index['identity_sha256'],
          'input':'Only uve_features[-1] from four causal observations, [384,16,28]',
          'label':'Only initial_latent, Wan encoding of the individual current RGB frame, [48,1,16,28]',
          'architecture':{'hidden':64},'selection':'Minimum development route-equal latent MSE including epoch 0 ridge initialization; no sealed test use.',
          'optimizer':'AdamW','lr':0.0005,'weight_decay':0.0001,'ridge':0.01,'batch_size':16,
          'seed':17,'epochs':args.epochs,'threads':args.threads,'scope':scope,
          'command':shlex.join([sys.executable,*sys.argv]),'platform':platform.platform(),'python':platform.python_version(),
          'torch':str(torch.__version__),'device':'cpu','code_sha256':{f.name:sha(f) for f in [Path(__file__),HERE/'seed_mapper.py']}}
    dump(args.out/'plan.json',plan)
    dump(args.out/'samples.json',by_split)
    start=time.perf_counter()
    x,y=get_pairs(args.cache,by_split['train']);vx,vy=get_pairs(args.cache,by_split['dev'])
    model=SeedMapper(**plan['architecture']);mean_y=initialize_ridge(model,x,y,plan['ridge'])
    best=float('inf'); order=torch.Generator().manual_seed(plan['seed'])
    opt=torch.optim.AdamW(model.parameters(),lr=plan['lr'],weight_decay=plan['weight_decay'])
    null=metrics(lambda data:mean_y.unsqueeze(2).expand(data.shape[0],-1,-1,-1,-1),vx,vy,by_split['dev'])
    history=[]
    for epoch in range(0,args.epochs+1):
        total_loss=0.
        if epoch:
            model.train()
            for i in torch.randperm(len(x),generator=order).split(plan['batch_size']):
                pred=model(x[i]).squeeze(2)
                loss=(pred-y[i]).square().mean()
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                total_loss+=loss.item()*len(i)
        model.eval()
        selection=metrics(model,vx,vy,by_split['dev'])
        history.append(dict(epoch=epoch,train_mse=total_loss/len(x) if epoch else None,dev=selection,elapsed_s=time.perf_counter()-start))
        print(epoch,selection['route_equal_mse'],round(time.perf_counter()-start,1),flush=True)
        state={'kind':KIND,'architecture':plan['architecture'],'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,
               'global_step':epoch*((len(x)+plan['batch_size']-1)//plan['batch_size']),'train_permutation_rng':order.get_state(),
               'torch_rng':torch.get_rng_state(),'plan_sha256':sha(args.out/'plan.json'),'selection':selection}
        if selection['route_equal_mse']<best:
            best=selection['route_equal_mse'];best_epoch=epoch
            torch.save(state,args.out/'best.tmp');os.replace(args.out/'best.tmp',args.out/'best.pt')
        torch.save(state,args.out/'last.tmp');os.replace(args.out/'last.tmp',args.out/'last.pt')
        dump(args.out/'metrics.json',{'complete':epoch==args.epochs,'history':history,'train_spatial_mean_baseline_dev':null,
                                     'selected_epoch':best_epoch,'selected_dev_route_equal_mse':best,
                                     'best_sha256':sha(args.out/'best.pt'),'trained_parameters':sum(v.numel() for v in model.parameters()),
                                     'units':'Mean squared difference in teacher Wan latent coordinates, before RGB decoding',
                                     'limit':'Development selection only. Camera-domain latent MSE does not prove pixel fidelity or future motion.'})
if __name__=='__main__': main()
