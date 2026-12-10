"""Development-only evaluation of explicitly selected matched-prefix candidates."""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
from pathlib import Path
import shlex
import sys
import numpy as np
import torch
from miniworld_runtime import ROOT, setup, environment, sha256
from train_miniworld_matched import atomic_json
from evaluate_miniworld_motion import MotionEngine, contact
from evaluate_miniworld_expanded import score_prediction
from diagnose_miniworld_quality import generate


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--data-run',type=Path,default=ROOT/'runs/miniworld-motion-20261207')
    p.add_argument('--data-kind',choices=('old_motion','optimize'),default='old_motion')
    p.add_argument('--steps',type=int,nargs='+',default=[250,500,1000])
    p.add_argument('--scales',type=float,nargs='+',default=[.01,0.])
    p.add_argument('--out',type=Path)
    args=p.parse_args();setup()
    from run_miniworld_motion import inventory as old_inventory,load_samples as old_load
    old=ROOT/'runs/miniworld-motion-20261207';old_inv=old_inventory(old)
    if args.data_kind=='old_motion':inv=old_inventory(args.data_run);samples=old_load(args.data_run,inv,{'dev'})
    else:
        from prepare_miniworld_optimize_cache import inventory,load_sample
        inv=inventory(args.data_run,partitions={'train','dev'})
        samples=[load_sample(args.data_run,inv,sid) for sid,row in sorted(inv['data_rows'].items()) if row['eval_partition']=='dev']
    if not samples or any(s['partition']!='dev' for s in samples):raise ValueError('Only development samples may be evaluated')
    out=args.out or args.run/'dev-evaluation';out.mkdir(parents=True,exist_ok=True)
    if (out/'plan.json').exists():raise FileExistsError('Evaluation already started; preserve it')
    ckpts=[]
    for step in args.steps:
        path=args.run/f'training/checkpoint-{step}.pt'
        state=torch.load(path,map_location='cpu',weights_only=True)
        if state['step']!=step or state['plan_sha256']!=sha256(args.run/'experiment-plan.json'):raise ValueError('Candidate identity mismatch')
        training_manifest=Path(state['config']['data_run'])/'data/manifest.json'
        if sha256(training_manifest)!=state['config']['manifest_sha256']:raise ValueError('Candidate training data changed')
        train_days={r['recording_day'] for r in json.loads(training_manifest.read_text())['samples'] if r['eval_partition']=='train'}
        if train_days & {s['recording_day'] for s in samples}:raise ValueError('Candidate training days overlap development evaluation')
        for name,digest in state['config']['code_sha256'].items():
            if sha256(ROOT/name)!=digest:raise ValueError(f'Candidate source changed: {name}')
        ckpts.append(dict(step=step,path=str(path),sha256=sha256(path)))
    plan=dict(command=shlex.join([sys.executable,*sys.argv]),samples=[{k:s[k] for k in ('sample_id','route','recording_day','partition')} for s in samples],manifest_sha256=inv['manifest_sha256'],cache_index_sha256=inv['cache_index_sha256'],checkpoints=ckpts,scales=args.scales,sampling_steps=8,cfg=1.,seed=17,quality_scope='Development tuning only, no independent test claim',metric_frames=list(range(1,9)),code_sha256={n:sha256(ROOT/n) for n in ('scripts/evaluate_miniworld_matched.py','scripts/diagnose_miniworld_quality.py','scripts/miniworld_sequential.py','scripts/measure_miniworld_perceptual.py')})
    atomic_json(out/'plan.json',plan)
    engine=MotionEngine(old_inv);engine.scale=.01
    engine.register('motion',old/'training/checkpoint-1000.pt',1000,old)
    incumbent={k:v.clone() for k,v in engine.states['motion'].items()}
    engine.warmup(samples[0]);rows=[];saved=defaultdict(dict)
    first={}
    for sample in sorted(samples,key=lambda s:s['sample_id']):first.setdefault(sample['route'],sample['sample_id'])
    def record(sample,mode,pred,**timing):
        row={**{k:sample[k] for k in ('sample_id','route','recording_day','partition')},'mode':mode,**score_prediction(engine.metric,pred,sample['rgb'].numpy()),**timing}
        rows.append(row);log.write(json.dumps(row)+'\n');log.flush()
        saved[sample['sample_id']][mode]=pred
        print(json.dumps({k:row[k] for k in ('sample_id','mode','lpips','ssim')}),flush=True)
        atomic_json(out/'progress.json',dict(completed_rows=len(rows),last={k:row[k] for k in ('sample_id','mode','lpips','ssim')}))
    with (out/'rows.jsonl').open('x') as log:
        for sample in samples:
            record(sample,'repeat_current',np.repeat(sample['rgb'][:1].numpy(),9,axis=0))
            engine.states['motion']=incumbent;engine.active=None
            pred,_,timing=generate(engine,sample,8,1.,.01);record(sample,'incumbent',pred,**timing)
            pred,_,timing=engine.generate(sample,'static_base');record(sample,'frozen_base',pred,**timing)
        for checkpoint in ckpts:
            state=torch.load(checkpoint['path'],map_location='cpu',weights_only=True)
            if state['config']['base_sha256']!=engine.base_hash:raise ValueError('Base differs')
            engine.states['motion']=state['adapter'];engine.active=None
            for scale in args.scales:
                mode=f"matched{checkpoint['step']}_scale{scale}"
                for sample in samples:
                    pred,_,timing=generate(engine,sample,8,1.,scale);record(sample,mode,pred,**timing)
    groups=defaultdict(lambda:defaultdict(list))
    for row in rows:groups[row['mode']][row['route']].append(row)
    summary={mode:{metric:float(np.mean([np.mean([r[metric] for r in values]) for values in routes.values()])) for metric in ('lpips','ssim','psnr_db')} for mode,routes in groups.items()}
    candidates=[name for name in summary if name.startswith('matched')]
    chosen=min(candidates,key=lambda name:(summary[name]['lpips'],name))
    for sample in samples:
        sid=sample['sample_id']
        if sid not in saved:continue
        arrays={'truth':sample['rgb'].numpy(),**saved[sid]}
        np.savez_compressed(out/f'{sid}-frames.npz',**arrays)
        if sid in first.values():contact(out/f'{sid}-contact.png',{k:arrays[k] for k in ('truth','repeat_current','incumbent','frozen_base',chosen)})
    atomic_json(out/'results.json',dict(plan=plan,summary=summary,rows=rows,selected_by_dev_lpips=chosen,selected=summary[chosen],selection_is_final_test_authorization=False,environment=environment(),metric=engine.metric_identity))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
