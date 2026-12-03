"""Independent-process checkpoint evaluation plus NumPy metric verification."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.navdp_intern_data import digest, save_json


def verify(predictions, expected, kind):
    with np.load(predictions) as data:
        paths, scores, truth = data['predictions'].astype(np.float64), data['scores'], data['target'].astype(np.float64)
        baseline = data['can_cv' if kind != 'intern' else 'past_step_extrapolation'].astype(np.float64)
        if not all(np.isfinite(x).all() for x in (paths,scores,truth,baseline)):
            raise ValueError('Non-finite saved predictions')
        errors = np.linalg.norm(paths-truth[:,None],axis=-1)
        ade, fde = errors.mean(-1), errors[:,:,-1]
        rows = np.arange(len(paths)); top = scores.argmax(-1); oracle = ade.argmin(-1)
        cv = np.linalg.norm(baseline-truth,axis=-1)
        prefix = 'past_step_extrapolation' if kind == 'intern' else 'CAN_CV'
        values = {'top1_ADE_m':ade[rows,top].mean(), 'top1_FDE_m':fde[rows,top].mean(),
            'oracle_minADE_m':ade.min(-1).mean(), 'oracle_FDE_at_minADE_m':fde[rows,oracle].mean(),
            'oracle_minFDE_m':fde.min(-1).mean(), f'{prefix}_ADE_m':cv.mean(), f'{prefix}_FDE_m':cv[:,-1].mean()}
        for key,value in values.items():
            np.testing.assert_allclose(value,expected[key],rtol=1e-5,atol=1e-5,err_msg=key)
        return {k:float(v) for k,v in values.items()}, ade[rows,top], fde[rows,top]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind', choices=['intern','road','regression'], required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--seed',type=int,default=217)
    p.add_argument('--reference-features',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(4); torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    args.output.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((args.data/'manifest.json').read_text())
    expected_hash=checkpoint.get('data_manifest_sha256',checkpoint.get('manifest_sha256'))
    if expected_hash!=digest(args.data/'manifest.json'):
        raise ValueError('Checkpoint belongs to another data manifest')
    if args.kind=='intern':
        from scripts.navdp_depthpro2_model import NavDPDepthPro2, DepthProInternWindows
        from scripts.train_depthpro2_navdp import evaluate
        dataset=DepthProInternWindows(args.data,'val',not args.reference_features)
        model=NavDPDepthPro2(**checkpoint['settings']['model']).cuda()
    elif args.kind=='road':
        from scripts.navdp_depthpro2_road import RoadNavDP, RoadWindows
        from scripts.train_depthpro2_road import evaluate
        dataset=RoadWindows(manifest,args.data,'val')
        model=RoadNavDP(**checkpoint['settings']['model']).cuda()
    else:
        from scripts.train_comma_pilot import TemporalPlanner, Windows, epoch_run
        from torch.utils.data import DataLoader, Subset
        dataset=Windows(manifest,args.data,'val')
        model=TemporalPlanner(checkpoint['config']['feature_dim'],checkpoint['config']['hidden']).cuda()
    model.load_state_dict(checkpoint['model'],strict=True); model.eval()
    indices=list(range(len(dataset)))
    if args.limit:
        indices=sorted(np.random.default_rng(17).choice(len(dataset),min(args.limit,len(dataset)),replace=False).tolist())
    output=args.output/'predictions.npz'
    if args.kind=='regression':
        metric,batches=epoch_run(model,DataLoader(Subset(dataset,indices),batch_size=args.batch_size),'cuda',save_predictions=True)
        np.savez_compressed(output,predictions=np.concatenate([b['paths'] for b in batches]),
            scores=np.concatenate([b['scores'] for b in batches]),target=np.concatenate([b['target'] for b in batches]),
            can_cv=np.concatenate([b['can_cv'] for b in batches]),tokens=np.array([dataset.windows[i]['token'] for i in indices]))
    else:
        metric=evaluate(model,dataset,indices,'cuda',args.batch_size,args.seed,output,args.output/'progress.json')
    checked,ades,fdes=verify(output,metric,args.kind)
    groups=np.array([dataset.windows[i]['route'] if args.kind!='intern' else dataset.records[dataset.items[i][0]]['scene'] for i in indices])
    unique=np.unique(groups)
    sums=np.array([ades[groups==g].sum() for g in unique]); counts=np.array([(groups==g).sum() for g in unique])
    draws=np.random.default_rng(args.seed).integers(0,len(unique),(2000,len(unique)))
    distribution=sums[draws].sum(1)/counts[draws].sum(1)
    np.savez_compressed(args.output/'per-window-errors.npz',ade_m=ades,fde_m=fdes,groups=groups)
    result={'metrics':metric,'numpy_verified':checked,'windows':len(indices),'groups':len(unique),
        'cluster_bootstrap_ADE_95pct_m':np.quantile(distribution,[.025,.975]).tolist() if len(unique)>1 else None,
        'p95_ADE_m':float(np.quantile(ades,.95)), 'p95_FDE_m':float(np.quantile(fdes,.95)),
        'checkpoint':str(args.checkpoint),'checkpoint_sha256':digest(args.checkpoint),
        'global_step':checkpoint['global_step'],'data_manifest_sha256':expected_hash,
        'evaluation_seed':args.seed,'batch_size':args.batch_size,'kind':args.kind,
        'validation_note':'Held-out validation, not an independent test set; correlated windows grouped by scene/route.'}
    save_json(args.output/'summary.json',result); print(json.dumps(result),flush=True)


if __name__=='__main__':main()
