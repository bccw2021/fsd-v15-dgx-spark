"""Auditable frozen-UVE visual decoder / diffusion training, with exact resume."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import random
import signal
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader,Subset

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.navdp_intern_data import digest,save_json
from scripts.reality_data import RealityPairs,move_batch,previous_warp
from scripts.reality_grid_model import GridVisualGenerator


def atomic_checkpoint(path,value):
    temporary=path.with_suffix('.tmp');torch.save(value,temporary);os.replace(temporary,path)


def generated_history(model,batch,generator,k,steps=4):
    with torch.no_grad():
        prior=model.sample(batch['previous_features'],batch['previous_geometry'],batch['previous_view'],generator,steps)
    return previous_warp(prior,batch,k)


@torch.no_grad()
def validation(model,data,indices,device,seed=317,steps=20,batch_size=16,temporal=False):
    model.eval();generator=torch.Generator(device=device).manual_seed(seed)
    loader=DataLoader(Subset(data,indices),batch_size=batch_size,shuffle=False,num_workers=0,
                      generator=torch.Generator().manual_seed(seed))
    errors=[]
    for raw in loader:
        b=move_batch(raw,device);previous=mask=None
        if temporal:previous,mask=generated_history(model,b,generator,data.k,steps)
        pred=model.sample(b['features'],b['geometry'],b['view'],generator,steps,previous,mask)
        errors.extend(((pred.float()-b['target']).square().mean((1,2,3))/4).cpu().tolist())
    return {'mean_frame_PSNR_dB':float(np.mean(-10*np.log10(np.maximum(errors,1e-12)))),
            'RGB_MSE_0_to_1':float(np.mean(errors)),'frames':len(errors),'steps':steps,
            'history':'one self-generated previous frame' if temporal else 'none',
            'not_long_rollout':True}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--grid',type=int,choices=[8,14],required=True)
    p.add_argument('--kind',choices=['diffusion','regression'],default='diffusion')
    p.add_argument('--epochs',type=int,default=1);p.add_argument('--max-steps',type=int,default=0)
    p.add_argument('--batch-size',type=int,default=32);p.add_argument('--width',type=int,default=24)
    p.add_argument('--workers',type=int,default=0);p.add_argument('--lr',type=float,default=2e-4)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--allow-partial-data',action='store_true');p.add_argument('--resume',action='store_true')
    p.add_argument('--initialize',type=Path);p.add_argument('--temporal',action='store_true')
    p.add_argument('--eval-frames',type=int,default=256);p.add_argument('--eval-steps',type=int,default=20)
    p.add_argument('--seed',type=int,default=17);args=p.parse_args()
    torch.set_num_threads(4);torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    train=RealityPairs(args.data,'train');val=RealityPairs(args.data,'val')
    if not train.manifest['all_cached_scenes'] and not args.allow_partial_data:
        raise ValueError('Formal visual training requires all 49 scene archives')
    if args.initialize and args.resume:raise ValueError('Initialization and resume are distinct')
    assert train.manifest['feature_grid']==val.manifest['feature_grid']==args.grid
    model=GridVisualGenerator(args.kind,args.width,args.grid).to(args.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
    config={'kind':args.kind,'width':args.width,'temporal':args.temporal,'batch_size':args.batch_size,
            'seed':args.seed,'learning_rate':args.lr,'optimizer':'AdamW','UVE':f'frozen Depth Pro 2-S; verified grid {args.grid}', 'feature_grid':args.grid,
            'noise_steps':1000,'prediction_type':'x0','schedule':'cosine','sampler':'DDIM eta=0',
            'training_history_steps':4,'data_sha256':digest(args.data/'manifest.json'),
            'source_sha256':{f:digest(ROOT/'scripts'/f) for f in ['reality_data.py','reality_grid_model.py','reality_geometry.py','train_reality_grid.py','prepare_reality_grid.py']}}
    epoch=0;next_batch=0;global_step=0;best=-float('inf');initialization=None
    loss_sum=0.;seen=0
    generator=torch.Generator(device=args.device).manual_seed(args.seed+1)
    if args.initialize:
        initial=torch.load(args.initialize,map_location='cpu',weights_only=False)
        if initial['config']['data_sha256']!=config['data_sha256']:raise ValueError('Initialization dataset differs')
        model.load_state_dict(initial['model'],strict=True)
        initialization={'checkpoint':str(args.initialize),'sha256':digest(args.initialize),'step':initial['global_step'],
                        'optimizer':'fresh; this is initialization, not resume'}
    if args.output.exists() and (args.output/'last.pt').exists() and not args.resume:
        raise FileExistsError('Use --resume or a separate experiment directory')
    args.output.mkdir(parents=True,exist_ok=True)
    if args.resume:
        state=torch.load(args.output/'last.pt',map_location='cpu',weights_only=False)
        if state['config']!=config:raise ValueError('Resume code / data / configuration mismatch')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        for opt in optimizer.state.values():
            for key,value in opt.items():
                if torch.is_tensor(value):opt[key]=value.to(args.device)
        epoch=state['epoch'];next_batch=state['next_batch'];global_step=state['global_step'];best=state['best_PSNR_dB']
        generator.set_state(state['noise_rng']);torch.set_rng_state(state['torch_rng'])
        if args.device=='cuda':torch.cuda.set_rng_state_all(state['cuda_rng'])
        np.random.set_state(state['numpy_rng']);random.setstate(state['python_rng'])
        loss_sum=state['epoch_loss_sum'];seen=state['epoch_seen'];initialization=state.get('initialization')
    start_step=global_step
    val_ids=sorted(np.random.default_rng(17).choice(len(val),min(args.eval_frames,len(val)),replace=False).tolist())
    save_json(args.output/f'run-start-{global_step}.json',{'config':config,'command':[sys.executable,*sys.argv],
        'device':args.device,'torch':torch.__version__,'numpy':np.__version__,'python':sys.version,
        'gpu':torch.cuda.get_device_name() if args.device=='cuda' else None,'coverage':train.manifest['coverage'],
        'trainable_parameters':sum(p.numel() for p in model.parameters()),'resume_step':start_step,
        'initialization':initialization,'validation_indices':val_ids,'started_at':datetime.now(timezone.utc).isoformat()})
    interrupted=False
    def stop(*_):
        nonlocal interrupted
        interrupted=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    def checkpoint():
        return {'config':config,'model':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch,
            'next_batch':next_batch,'global_step':global_step,'best_PSNR_dB':best,'learning_rate':optimizer.param_groups[0]['lr'],
            'noise_rng':generator.get_state(),'torch_rng':torch.get_rng_state(),
            'cuda_rng':torch.cuda.get_rng_state_all() if args.device=='cuda' else [],
            'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),
            'epoch_loss_sum':loss_sum,'epoch_seen':seen,'initialization':initialization}
    def log(value):
        value['at']=datetime.now(timezone.utc).isoformat()
        with open(args.output/'metrics.jsonl','a') as f:f.write(json.dumps(value)+'\n')
        save_json(args.output/'progress.json',value);print(json.dumps(value),flush=True)
    begin=time.monotonic()
    while epoch<args.epochs:
        order=np.random.default_rng(args.seed+epoch).permutation(len(train)).tolist()
        loader=DataLoader(Subset(train,order[next_batch*args.batch_size:]),batch_size=args.batch_size,
            num_workers=args.workers,generator=torch.Generator().manual_seed(args.seed+epoch))
        for raw in loader:
            batch=move_batch(raw,args.device);model.train();previous=mask=None
            if args.temporal:
                model.eval();previous,mask=generated_history(model,batch,generator,train.k,4);model.train()
            optimizer.zero_grad(set_to_none=True)
            loss=model.loss(batch,generator,previous,mask)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite visual loss')
            loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not torch.isfinite(grad):raise FloatingPointError('Nonfinite visual gradient')
            optimizer.step();global_step+=1;next_batch+=1
            loss_sum+=float(loss)*len(batch['target']);seen+=len(batch['target'])
            if global_step==1 or global_step%20==0:
                log({'phase':'training','epoch':epoch+1,'next_batch':next_batch,'global_step':global_step,
                     'loss':float(loss),'grad_norm':float(grad),'seconds_per_update':(time.monotonic()-begin)/(global_step-start_step),
                     'total_train_pairs':len(train)})
            if global_step%500==0 or global_step==1 or interrupted or (args.max_steps and global_step>=args.max_steps):
                atomic_checkpoint(args.output/'last.pt',checkpoint())
            if interrupted or (args.max_steps and global_step>=args.max_steps):break
        if interrupted:break
        partial=bool(args.max_steps and global_step>=args.max_steps and next_batch*args.batch_size<len(train))
        metrics=validation(model,val,val_ids,args.device,steps=args.eval_steps,batch_size=min(args.batch_size,16),temporal=args.temporal)
        improved=metrics['mean_frame_PSNR_dB']>best
        if improved:best=metrics['mean_frame_PSNR_dB']
        log({'phase':'partial_validation' if partial else 'epoch_complete','epoch':epoch+1,'global_step':global_step,
             'train_loss':loss_sum/max(seen,1),'validation':metrics})
        if not partial:epoch+=1;next_batch=0;loss_sum=0;seen=0
        atomic_checkpoint(args.output/'last.pt',checkpoint())
        if improved:atomic_checkpoint(args.output/'best.pt',checkpoint())
        if args.max_steps and global_step>=args.max_steps:break
    if interrupted:
        atomic_checkpoint(args.output/'last.pt',checkpoint());log({'phase':'interrupted','global_step':global_step});raise SystemExit(75)
    result={'status':'completed' if epoch>=args.epochs else 'smoke_completed','epochs_completed':epoch,
        'global_step':global_step,'best_PSNR_dB':best,'elapsed_seconds':time.monotonic()-begin,
        'not_full_data':not train.manifest['all_cached_scenes'],'config':config,
        'peak_allocated_GiB':torch.cuda.max_memory_allocated()/1024**3 if args.device=='cuda' else None,
        'note':'fixed subset used to select checkpoints; independent evaluation and long rollout required'}
    save_json(args.output/'summary.json',result)


if __name__=='__main__':main()
