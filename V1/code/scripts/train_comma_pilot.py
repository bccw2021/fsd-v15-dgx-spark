"""Train a single-front-view temporal trajectory head on verified real RGB features.

The frozen visual encoder is identified by hash in the preparation manifest.
No pose/ground-truth/future timestamp enters the network. This is a regression
baseline, not a NavDP diffusion model or a Tesla implementation.
"""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import random
import shlex
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader, Subset

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.prepare_comma_pilot import digest
from scripts.train_trajectory import atomic_save, selected_errors, oracle_errors


class TemporalPlanner(nn.Module):
    def __init__(self, feature_dim, hidden=128):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(feature_dim),nn.Linear(feature_dim,hidden),nn.SiLU())
        self.memory = nn.GRU(hidden+2,hidden,batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden+1,hidden),nn.SiLU(),nn.Linear(hidden,3*17))
        nn.init.normal_(self.head[-1].weight,std=.001)
        nn.init.zeros_(self.head[-1].bias)
        with torch.no_grad():
            for k, offset in enumerate([-.05,0.,.05]):
                self.head[-1].bias[k*17+1:k*17+16:2] = offset
        self.register_buffer('horizon_s',torch.arange(1,9).float()*.5)

    def forward(self, features, speed, history_dt):
        x=torch.cat([self.project(features),speed[...,None]/40,history_dt[...,None]/2],-1)
        hidden,_=self.memory(x)
        out=self.head(torch.cat([hidden[:,-1],speed[:,-1:]/40],-1)).reshape(-1,3,17)
        residual=out[...,:16].reshape(-1,3,8,2).cumsum(2)
        # Fixed requested horizons; never feed measured future timestamps.
        base=torch.stack([speed[:,-1,None]*self.horizon_s,torch.zeros_like(speed[:,-1,None]*self.horizon_s)],-1)
        return residual+base[:,None],out[...,-1]


class Windows(Dataset):
    def __init__(self, manifest, root, split):
        self.windows=[w for w in manifest['windows'] if w['split']==split]
        self.features={e['key']:np.load(root/f"{e['key']}-features.npy",allow_pickle=False)
                       for e in manifest['segments'] if e['split']==split}
        if not self.windows:
            raise ValueError('Empty split')
        for w in self.windows:
            if any(a>b for a,b in zip(w['speed_timestamp_s'],w['history_timestamp_s'])):
                raise ValueError('Future CAN observation')
            if max(w['history_dt_s'])>0 or w['history_dt_s'][-1]!=0:
                raise ValueError('Invalid history timestamps')

    def __len__(self): return len(self.windows)

    def __getitem__(self,i):
        w=self.windows[i]
        return (torch.from_numpy(self.features[w['segment']][w['history']].copy()),
                *[torch.tensor(w[k],dtype=torch.float32) for k in
                  ['speed_mps','history_dt_s','target_xy_m','can_cv_xy_m','offline_pose_cv_xy_m']])


def loss_fn(paths, scores, target):
    costs=F.smooth_l1_loss(paths,target[:,None].expand_as(paths),reduction='none').mean((-1,-2))
    winner=costs.detach().argmin(1)
    return costs[torch.arange(len(paths),device=paths.device),winner].mean()+.2*F.cross_entropy(scores,winner)


def validate_expansion(previous, current):
    """All prior windows and frozen features must survive unchanged, including val."""
    new={w['token']:w for w in current['windows']}
    if len(new)!=len(current['windows']):raise ValueError('Duplicate current window tokens')
    for w in previous['windows']:
        if new.get(w['token']) != w:
            raise ValueError('Expansion changes or removes a prior window')
    new_segments={e['key']:e for e in current['segments']}
    for old in previous['segments']:
        if old['key'] not in new_segments:
            raise ValueError('Expansion removes a prior segment')
        for key in ['features_sha256','rgb_sha256','split','route']:
            if old[key] != new_segments[old['key']][key]:
                raise ValueError('Expansion changes prior image features or split')
    if previous['encoder'] != current['encoder']:
        raise ValueError('Expansion changes the frozen visual encoder')
    return [w['token'] for w in previous['windows'] if w['split']=='val']


def epoch_run(model, loader, device, optimizer=None, save_predictions=False):
    model.train(optimizer is not None)
    sums={k:0. for k in ['loss','top1_ADE_m','top1_FDE_m','oracle_minADE_m','oracle_FDE_at_minADE_m',
                         'oracle_minFDE_m','CAN_CV_ADE_m','CAN_CV_FDE_m','offline_pose_CV_ADE_m','offline_pose_CV_FDE_m']}
    n,steps=0,0
    predictions=[]
    with torch.set_grad_enabled(optimizer is not None):
        for batch in loader:
            features,speed,history_dt,target,can_cv,pose_cv=[v.to(device) for v in batch]
            paths,scores=model(features,speed,history_dt)
            loss=loss_fn(paths,scores,target)
            if not torch.isfinite(loss): raise ValueError('Nonfinite loss')
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
                optimizer.step()
                steps+=1
            top=selected_errors(paths.detach(),scores.detach(),target)
            oracle,oracle_fde=oracle_errors(paths.detach(),target)
            cv=torch.linalg.vector_norm(can_cv-target,dim=-1)
            pcv=torch.linalg.vector_norm(pose_cv-target,dim=-1)
            values=[loss.item()*len(target),top.mean(1).sum().item(),top[:,-1].sum().item(),
                    oracle.mean(1).sum().item(),oracle[:,-1].sum().item(),oracle_fde.sum().item(),
                    cv.mean(1).sum().item(),cv[:,-1].sum().item(),pcv.mean(1).sum().item(),pcv[:,-1].sum().item()]
            for k,v in zip(sums,values): sums[k]+=v
            if save_predictions:
                predictions.append({'paths':paths.detach().cpu().numpy(),'scores':scores.detach().cpu().numpy(),
                                    'target':target.cpu().numpy(),'can_cv':can_cv.cpu().numpy(),'offline_pose_cv':pose_cv.cpu().numpy()})
            n+=len(target)
    return {'windows':n,'optimizer_steps':steps,**{k:v/n for k,v in sums.items()}},predictions


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data',type=Path,required=True)
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--epochs',type=int,default=20,help='Additional epochs on resume')
    cli.add_argument('--batch-size',type=int,default=64)
    cli.add_argument('--lr',type=float,default=3e-4)
    cli.add_argument('--seed',type=int,default=17)
    cli.add_argument('--device',default='cuda')
    cli.add_argument('--resume',action='store_true')
    cli.add_argument('--continue-from',type=Path,help='Model and optimizer checkpoint for a new expanded-data run')
    cli.add_argument('--prior-data',type=Path,help='Original manifest; retain its validation windows for comparison')
    cli.add_argument('--patience',type=int,default=0,help='Stop after this many epochs without min-delta improvement; 0 disables')
    cli.add_argument('--min-epochs',type=int,default=1)
    cli.add_argument('--min-delta',type=float,default=.005)
    args=cli.parse_args()
    if min(args.epochs,args.batch_size)<1: raise ValueError('Positive epochs and batch size required')
    if args.resume and args.continue_from:raise ValueError('Choose resume or continuation, not both')
    if args.continue_from and not args.prior_data:raise ValueError('Continuation requires --prior-data')
    if args.patience<0 or args.min_epochs<1 or args.min_delta<0:raise ValueError('Invalid stopping configuration')
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    manifest_path=args.data/'manifest.json'
    manifest=json.loads(manifest_path.read_text())
    manifest_hash=digest(manifest_path)
    previous=json.loads((args.prior_data/'manifest.json').read_text()) if args.prior_data else None
    reference_tokens=validate_expansion(previous,manifest) if previous else []
    for e in manifest['segments']:
        if digest(args.data/f"{e['key']}-features.npy")!=e['features_sha256']:
            raise ValueError('Feature hash mismatch')
    train=Windows(manifest,args.data,'train'); val=Windows(manifest,args.data,'val')
    train_routes={w['route'] for w in train.windows};val_routes={w['route'] for w in val.windows}
    train_days={r.split('|')[1][:10] for r in train_routes};val_days={r.split('|')[1][:10] for r in val_routes}
    if train_routes & val_routes or train_days & val_days:
        raise ValueError('Train/val route or day overlap')
    config={'feature_dim':train[0][0].shape[-1],'hidden':128,'seed':args.seed,'batch_size':args.batch_size,
            'lr':args.lr,'history':4,'cameras':1,'candidates':3,'future':8,
            'horizon_s':[.5*i for i in range(1,9)],'trajectory_origin':'camera/device, not vehicle center',
            'model':'frozen DepthPro2-S pool2x4 + MLP + GRU + 3 residual regression modes',
            'loss':'winner smooth-L1 meters + 0.2 candidate cross entropy',
            'navigation':'unknown','encoder':manifest['encoder']}
    last=args.output/'last.pt'
    state=None
    if args.resume:
        state=torch.load(last,map_location='cpu',weights_only=True)
        if state['manifest_sha256']!=manifest_hash or state['config']!=config:
            raise ValueError('Resume data/config mismatch; use original arguments')
    elif args.output.exists():
        raise FileExistsError('Choose a new run output or --resume')
    elif args.continue_from:
        state=torch.load(args.continue_from,map_location='cpu',weights_only=True)
        if state['manifest_sha256'] != digest(args.prior_data/'manifest.json'):
            raise ValueError('Parent checkpoint and prior-data manifest disagree')
        for key in config:
            if key not in ['lr','batch_size'] and state['config'][key] != config[key]:
                raise ValueError(f'Continuation changes incompatible model configuration: {key}')
        if set(state['training_routes']) & val_routes:
            raise ValueError('Prior training route appears in validation')
    args.output.mkdir(parents=True,exist_ok=True)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    model=TemporalPlanner(config['feature_dim'],config['hidden']).to(args.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
    start=state['epoch'] if state else 0
    steps=state['global_step'] if state else 0
    best=state['best_val_ADE_m'] if state and args.resume else float('inf')
    if state:
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        if args.continue_from:
            for group in optimizer.param_groups:group['lr']=args.lr
        torch.set_rng_state(state['torch_rng_state'])
        if args.device.startswith('cuda'):torch.cuda.set_rng_state_all(state['cuda_rng_states'])
    provenance={'started_utc':datetime.now(timezone.utc).isoformat(),'command':shlex.join([sys.executable,*sys.argv]),
                'device':args.device,'gpu':torch.cuda.get_device_name() if args.device.startswith('cuda') else None,
                'python':platform.python_version(),'cuda':torch.version.cuda,'TF32':False,
                'dependencies':{n:version(n) for n in ['torch','numpy','av','pillow','timm','safetensors','huggingface-hub']},
                'code_sha256':{str(p):digest(p) for p in [Path(__file__),Path(__file__).with_name('prepare_comma_pilot.py'),Path(__file__).with_name('train_trajectory.py')]},
                'config':config,'manifest_sha256':manifest_hash,'start_epoch':start,
                'resumed_from_epoch':start if state else None,'initial_global_step':steps,
                'continuation_checkpoint':str(args.continue_from) if args.continue_from else None,
                'continuation_checkpoint_sha256':digest(args.continue_from) if args.continue_from else None,
                'prior_data_manifest_sha256':digest(args.prior_data/'manifest.json') if args.prior_data else None,
                'reference_validation_windows':len(reference_tokens),
                'selection_metric':'all held-out validation windows top1_ADE_m',
                'stopping':{'max_additional_epochs':args.epochs,'patience':args.patience,'min_epochs':args.min_epochs,'min_delta':args.min_delta},
                'coverage':manifest['coverage'],'training_routes':sorted(train_routes),'validation_routes':sorted(val_routes)}
    (args.output/f'run-start-{start:04d}.json').write_text(json.dumps(provenance,indent=2)+'\n')
    generator=torch.Generator()
    train_loader=DataLoader(train,batch_size=args.batch_size,shuffle=True,generator=generator,num_workers=0)
    val_loader=DataLoader(val,batch_size=args.batch_size,shuffle=False,num_workers=0)
    val_lookup={w['token']:i for i,w in enumerate(val.windows)}
    reference_loader=DataLoader(Subset(val,[val_lookup[t] for t in reference_tokens]),batch_size=args.batch_size) if reference_tokens else None
    print(json.dumps({'started':True,'coverage':manifest['coverage'],'parameters':sum(p.numel() for p in model.parameters()),'start_epoch':start}),flush=True)
    if not args.resume:
        initial,_=epoch_run(model,val_loader,args.device)
        (args.output/'initial-val.json').write_text(json.dumps(initial,indent=2)+'\n')
        best=initial['top1_ADE_m']
        if reference_loader:
            initial_reference,_=epoch_run(model,reference_loader,args.device)
            (args.output/'initial-reference-val.json').write_text(json.dumps(initial_reference,indent=2)+'\n')
        print(json.dumps({'epoch':start,'val':initial,'before_updates':True}),flush=True)
    training_status={'visual_encoder':'frozen pretrained; cached image features',
                     'temporal_and_trajectory_heads':'trained on real comma2k19 RGB features and CAN',
                     'depth_supervision':'not trained in this experiment','display':'not trained',
                     'NavDP_diffusion':'not implemented in this regression baseline'}
    stale=state.get('stale_epochs',0) if state and args.resume else 0
    stopping_best=state.get('stopping_best_ADE_m',best) if state and args.resume else best
    stop_reason='max_additional_epochs'
    def checkpoint(epoch,seen_routes):
        return {'config':config,'epoch':epoch,'global_step':steps,'best_val_ADE_m':best,'model':model.state_dict(),
                'optimizer':optimizer.state_dict(),'manifest_sha256':manifest_hash,'run':provenance,
                'training_routes':sorted(seen_routes),'available_training_routes':sorted(train_routes),
                'validation_routes':sorted(val_routes),'training_status':training_status,
                'torch_rng_state':torch.get_rng_state(),
                'cuda_rng_states':torch.cuda.get_rng_state_all() if args.device.startswith('cuda') else [],
                'stale_epochs':stale,'stopping_best_ADE_m':stopping_best,
                'lineage':list(state.get('lineage',[])) if state else []}
    if not args.resume:
        initial_state=checkpoint(start,state['training_routes'] if state else [])
        initial_state['training_status']={**training_status,'current_data_updates':0}
        if args.continue_from:
            initial_state['lineage'].append({'checkpoint':str(args.continue_from),'sha256':digest(args.continue_from),'epoch':start,'global_step':steps})
        atomic_save(initial_state,args.output/'best.pt')
        atomic_save(initial_state,last)
    lineage=initial_state['lineage'] if not args.resume else state.get('lineage',[])
    for epoch in range(start+1,start+args.epochs+1):
        tick=time.monotonic();generator.manual_seed(args.seed+epoch)
        train_metrics,_=epoch_run(model,train_loader,args.device,optimizer)
        val_metrics,_=epoch_run(model,val_loader,args.device)
        reference_metrics=epoch_run(model,reference_loader,args.device)[0] if reference_loader else None
        steps+=train_metrics['optimizer_steps']
        improved=val_metrics['top1_ADE_m']<best
        if improved:best=val_metrics['top1_ADE_m']
        if val_metrics['top1_ADE_m'] < stopping_best-args.min_delta:
            stopping_best=val_metrics['top1_ADE_m'];stale=0
        else:stale+=1
        record={'epoch':epoch,'global_step':steps,'elapsed_s':time.monotonic()-tick,'train':train_metrics,'val':val_metrics}
        if reference_metrics:record['reference_val']=reference_metrics
        with (args.output/'metrics.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        ckpt=checkpoint(epoch,train_routes);ckpt['lineage']=lineage
        atomic_save(ckpt,last)
        if improved:atomic_save(ckpt,args.output/'best.pt')
        (args.output/'status.json').write_text(json.dumps({'status':'running','epoch':epoch,'global_step':steps,'best_val_ADE_m':best},indent=2)+'\n')
        print(json.dumps(record),flush=True)
        if args.patience and epoch-start>=args.min_epochs and stale>=args.patience:
            stop_reason='validation_plateau';break
    best_state=torch.load(args.output/'best.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(best_state['model'])
    metrics,predictions=epoch_run(model,val_loader,args.device,save_predictions=True)
    np.savez_compressed(args.output/'best-val-predictions.npz',**{k:np.concatenate([p[k] for p in predictions]) for k in predictions[0]})
    (args.output/'validation-tokens.json').write_text(json.dumps([w['token'] for w in val.windows],indent=2)+'\n')
    summary={'status':'completed','epochs':epoch,'global_step':steps,'best_epoch':best_state['epoch'],
             'start_epoch':start,'additional_epochs':epoch-start,'additional_steps':steps-provenance['initial_global_step'],
             'stop_reason':stop_reason,
             'best_validation':metrics,'coverage':manifest['coverage'],'training_status':training_status,
             'validation_is_checkpoint_selection_set':True,'independent_test_set':False,
             'last_checkpoint':str(last),'best_checkpoint':str(args.output/'best.pt')}
    if reference_loader:
        summary['best_reference_validation']=epoch_run(model,reference_loader,args.device)[0]
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (args.output/'status.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
