"""Controlled clean-prefix training, with immutable plan and resumable optimizer."""
from __future__ import annotations
import argparse
from collections import OrderedDict
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import shlex
import sys
import time
import numpy as np
import torch
from miniworld_runtime import ROOT, BASE, setup, environment, sha256, load_model
from miniworld_causal_training import matched_flow_loss
from miniworld_motion_condition import condition_for_motion
from run_miniworld_expanded import sample_order

SOURCES=('scripts/train_miniworld_matched.py','scripts/miniworld_causal_training.py',
         'scripts/miniworld_conditioned.py','scripts/miniworld_motion_condition.py',
         'scripts/miniworld_experiment_condition.py','scripts/miniworld_runtime.py',
         'scripts/run_miniworld_expanded.py','source/MiniWorld/miniworld/miniworld.py',
         'source/MiniWorld/miniworld/denoiser.py')


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temp.replace(path)


def data_access(data_run,kind):
    if kind=='old_motion':
        from run_miniworld_motion import inventory,load_samples
        inv=inventory(data_run);loaded={s['sample_id']:s for s in load_samples(data_run,inv,{'train'})}
        return inv,lambda sid:loaded[sid]
    from prepare_miniworld_optimize_cache import inventory,load_sample
    inv=inventory(data_run,partitions={'train','dev'})
    cache=OrderedDict()
    def get(sid):
        if sid in cache:cache.move_to_end(sid);return cache[sid]
        sample=load_sample(data_run,inv,sid);cache[sid]=sample
        if len(cache)>64:cache.popitem(last=False)
        return sample
    return inv,get


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--data-run',type=Path,default=ROOT/'runs/miniworld-motion-20261207')
    p.add_argument('--data-kind',choices=('old_motion','optimize'),default='old_motion')
    p.add_argument('--updates',type=int,default=1000)
    p.add_argument('--until-step',type=int)
    p.add_argument('--checkpoints',type=int,nargs='+',default=[250,500,1000])
    p.add_argument('--warm-start',type=Path)
    p.add_argument('--resume',type=Path)
    p.add_argument('--scale',type=float,default=.01)
    args=p.parse_args();setup()
    if args.updates<=0 or sorted(set(args.checkpoints))!=args.checkpoints or args.checkpoints[-1]!=args.updates:raise ValueError('Checkpoints must be increasing and end at total updates')
    until=args.until_step or args.updates
    if until not in args.checkpoints:raise ValueError('Stop only at a predeclared checkpoint')
    inv,get=data_access(args.data_run,args.data_kind)
    ids=sorted(sid for sid,row in inv['data_rows'].items() if row['eval_partition']=='train')
    if not ids:raise ValueError('Empty training partition')
    sources=list(SOURCES)+(['scripts/run_miniworld_motion.py'] if args.data_kind=='old_motion' else ['scripts/prepare_miniworld_optimize_cache.py'])
    config=dict(schema='matched-prefix-training-v1',data_run=str(args.data_run.resolve()),data_kind=args.data_kind,
                manifest_sha256=inv['manifest_sha256'],cache_index_sha256=inv['cache_index_sha256'],
                code_sha256={s:sha256(ROOT/s) for s in sources},base_sha256=sha256(BASE),
                seed=17,updates=args.updates,checkpoints=args.checkpoints,windows=len(ids),
                optimizer='AdamW',lr=1e-4,weight_decay=.01,batch_size=1,gradient_clip=1.,adapter_bottleneck=64,
                trainable='474752-parameter UVE adapter only',units_per_meter=args.scale,
                loss='Alternating task step%2: observed seed + noisy latent1; observed seed + clean teacher label1 + noisy latent2. Only current latent loss. Inference continues to use own generated prefix.',
                flow='clean-noise velocity; logit-normal time shifted by 2.667; seed18+step',
                sampling='Development checkpoint comparison: sequential 8 steps, CFG1; static and .01 pose candidates separately labeled. No fresh test access.',
                warm_start=({'path':str(args.warm_start.resolve()),'sha256':sha256(args.warm_start),'optimizer':'reset for new loss/data phase; this is weight initialization, not exact optimizer continuation'} if args.warm_start else None))
    args.run.mkdir(parents=True,exist_ok=True);plan=args.run/'experiment-plan.json'
    if plan.exists():
        if json.loads(plan.read_text())['config']!=config:raise ValueError('Immutable plan differs; choose a new run directory')
    else:
        atomic_json(plan,dict(config=config,created_utc=datetime.now(timezone.utc).isoformat(),command=shlex.join([sys.executable,*sys.argv]),quality_gate='Never declare success from training loss or previously seen dev; independent test required. Compare final candidate to incumbent, frozen base, and current-frame repetition using paired route/day confidence intervals for both LPIPS and SSIM.'))
    from miniworld_conditioned import inject_uve_conditioner
    torch.manual_seed(17);np.random.seed(17);random.seed(17)
    model,info=load_model(3,256,448,checkpointing=True);adapter=inject_uve_conditioner(model)
    optimizer=torch.optim.AdamW(adapter.parameters(),lr=1e-4,weight_decay=.01)
    start_step=0
    if args.resume:
        state=torch.load(args.resume,map_location='cpu',weights_only=True)
        if state['config']!=config or state['plan_sha256']!=sha256(plan):raise ValueError('Resume data/config/code identity mismatch')
        adapter.load_state_dict(state['adapter'],strict=True);optimizer.load_state_dict(state['optimizer'])
        start_step=state['step'];torch.set_rng_state(state['torch_rng_state']);torch.cuda.set_rng_state(state['cuda_rng_state'])
    elif args.warm_start:
        state=torch.load(args.warm_start,map_location='cpu',weights_only=True)
        if state['config']['base_sha256']!=config['base_sha256']:raise ValueError('Warm-start base mismatch')
        for name,digest in state['config']['code_sha256'].items():
            if sha256(ROOT/name)!=digest:raise ValueError(f'Warm-start code changed: {name}')
        adapter.load_state_dict(state['adapter'],strict=True)
    if start_step>=until:raise ValueError('Requested interval already completed')
    out=args.run/'training';out.mkdir(exist_ok=True)
    # Never silently replay or overwrite completed work.
    log_path=out/f'steps-{start_step}-{until}.jsonl'
    if log_path.exists() or any((out/f'checkpoint-{s}.pt').exists() for s in args.checkpoints if start_step<s<=until):raise FileExistsError('Training interval already exists')
    model.net.train();torch.cuda.synchronize();started=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    with log_path.open('x') as log:
        for step in range(start_step,until):
            sid=sample_order(ids,step,17);sample=get(sid)
            if sample['partition']!='train':raise ValueError('Nontraining sample entered optimizer')
            condition,_=condition_for_motion(sample,rollout_frames=3,units_per_meter=args.scale)
            optimizer.zero_grad(set_to_none=True)
            loss=matched_flow_loss(model.net,sample,condition,18+step,context_task=step%2,timestep_shift=model.timestep_shift)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(adapter.parameters(),1.,error_if_nonfinite=True);optimizer.step()
            row=dict(step=step+1,sample_id=sid,context_task=step%2,loss=float(loss.detach()),gradient_norm=float(norm),elapsed_seconds=time.perf_counter()-started)
            log.write(json.dumps(row)+'\n');log.flush()
            if step==start_step or (step+1)%25==0:
                progress=dict(stage='training',completed=step+1,total=args.updates,resume_start_step=start_step,last=row)
                atomic_json(args.run/'progress.json',progress);print(json.dumps(progress),flush=True)
            if step+1 in args.checkpoints:
                state=dict(adapter=adapter.state_dict(),optimizer=optimizer.state_dict(),config=config,model_info=info,
                           plan_sha256=sha256(plan),step=step+1,epoch=(step+1)/len(ids),resume_start_step=start_step,
                           torch_rng_state=torch.get_rng_state(),cuda_rng_state=torch.cuda.get_rng_state(),
                           rng_policy='Explicit per-step sampler and flow seeds; torch CPU/CUDA state stored')
                target=out/f'checkpoint-{step+1}.pt';temp=target.with_suffix('.tmp.pt');torch.save(state,temp);temp.replace(target)
    torch.cuda.synchronize()
    atomic_json(out/f'report-{start_step}-{until}.json',dict(config=config,environment=environment(),completed_step=until,resume_start_step=start_step,elapsed_seconds=time.perf_counter()-started,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),trainable_parameters=sum(p.numel() for p in adapter.parameters()),checkpoints=[dict(step=s,file=f'checkpoint-{s}.pt',sha256=sha256(out/f'checkpoint-{s}.pt')) for s in args.checkpoints if start_step<s<=until]))
    atomic_json(args.run/'progress.json',dict(stage='training_complete' if until==args.updates else 'checkpoint_ready',completed=until,total=args.updates))


if __name__=='__main__':main()
