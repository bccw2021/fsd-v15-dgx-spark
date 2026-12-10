"""Fresh-process visual evaluation, raw predictions, ablations and grouped intervals."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.ndimage import uniform_filter
import torch
from torch.utils.data import DataLoader,Subset

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.navdp_intern_data import digest,save_json
from scripts.reality_data import RealityPairs,move_batch
from scripts.reality_grid_model import GridVisualGenerator
from scripts.train_reality_grid import generated_history


def uint8_rgb(x):
    return np.rint(np.clip((x+1)*127.5,0,255)).astype(np.uint8)


def image_metrics(pred,target,mask):
    a=pred.astype(np.float64)/255;b=target.astype(np.float64)/255
    error=(a-b)**2;mse=error.mean()
    # Explicit single-scale SSIM, 7x7 uniform window; crop unsupported borders.
    mu_a=uniform_filter(a,size=(7,7,1),mode='reflect');mu_b=uniform_filter(b,size=(7,7,1),mode='reflect')
    var_a=np.maximum(uniform_filter(a*a,size=(7,7,1),mode='reflect')-mu_a**2,0)
    var_b=np.maximum(uniform_filter(b*b,size=(7,7,1),mode='reflect')-mu_b**2,0)
    covariance=uniform_filter(a*b,size=(7,7,1),mode='reflect')-mu_a*mu_b
    ssim=((2*mu_a*mu_b+.01**2)*(2*covariance+.03**2)/
          ((mu_a**2+mu_b**2+.01**2)*(var_a+var_b+.03**2)))[3:-3,3:-3].mean()
    observed=float(error[mask].mean()) if mask.any() else float('nan')
    return [float(mse),float(-10*np.log10(max(mse,1e-12))),float(ssim),observed,
            float(-10*np.log10(max(observed,1e-12))) if np.isfinite(observed) else float('nan'),float(mask.mean())]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--limit',type=int,default=0);p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--steps',type=int,default=20);p.add_argument('--ablation',choices=['none','zero_uve','shuffle_uve','no_geometry','no_history'],default='none')
    args=p.parse_args();torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False);config=checkpoint['config']
    if config['data_sha256']!=digest(args.data/'manifest.json'):raise ValueError('Evaluation dataset differs from training')
    data=RealityPairs(args.data,'val');model=GridVisualGenerator(config['kind'],config['width'],config['feature_grid']).to(args.device)
    model.load_state_dict(checkpoint['model'],strict=True);model.eval()
    indices=list(range(len(data)))
    if args.limit:indices=sorted(np.random.default_rng(17).choice(len(data),min(args.limit,len(data)),replace=False).tolist())
    args.output.mkdir(parents=True,exist_ok=True)
    h,w=data.manifest['image_hw'];n=len(indices)
    preds=np.lib.format.open_memmap(args.output/'predictions.npy',mode='w+',dtype=np.uint8,shape=(n,h,w,3))
    truth=np.lib.format.open_memmap(args.output/'targets.npy',mode='w+',dtype=np.uint8,shape=(n,h,w,3))
    masks=np.lib.format.open_memmap(args.output/'visible.npy',mode='w+',dtype=bool,shape=(n,h,w))
    columns=['MSE_RGB_0_1','PSNR_dB','SSIM_7x7','observed_MSE_RGB_0_1','observed_PSNR_dB','observed_fraction']
    rows=[];baseline=[];tokens=[];groups=[];latencies=[];offset=0
    generator=torch.Generator(device=args.device).manual_seed(317)
    history_generator=torch.Generator(device=args.device).manual_seed(419)
    loader=DataLoader(Subset(data,indices),batch_size=args.batch_size,num_workers=0,
                      generator=torch.Generator().manual_seed(317))
    start=time.monotonic()
    with torch.no_grad():
        for raw in loader:
            b=move_batch(raw,args.device);features=b['features'];geometry=b['geometry']
            if args.ablation=='zero_uve':features=torch.zeros_like(features)
            if args.ablation=='shuffle_uve':
                wrong=[data[(i+len(data)//2)%len(data)]['features'] for i in indices[offset:offset+len(features)]]
                features=torch.stack(wrong).to(args.device)
            if args.ablation=='no_geometry':geometry=torch.zeros_like(geometry)
            previous=mask=None
            if config['temporal'] and args.ablation!='no_history':
                prior=dict(b)
                if args.ablation=='zero_uve':prior['previous_features']=torch.zeros_like(prior['previous_features'])
                if args.ablation=='shuffle_uve':prior['previous_features']=features
                if args.ablation=='no_geometry':prior['previous_geometry']=torch.zeros_like(prior['previous_geometry'])
                previous,mask=generated_history(model,prior,history_generator,data.k,args.steps)
            if args.device=='cuda':torch.cuda.synchronize()
            tick=time.perf_counter()
            prediction=model.sample(features,geometry,b['view'],generator,args.steps,previous,mask)
            if args.device=='cuda':torch.cuda.synchronize()
            latencies.append((time.perf_counter()-tick)*1000/len(features))
            predictions=uint8_rgb(prediction.float().cpu().numpy().transpose(0,2,3,1))
            targets=uint8_rgb(raw['target'].numpy().transpose(0,2,3,1))
            visible=raw['visible'].numpy()
            if not np.isfinite(prediction.cpu().numpy()).all():raise FloatingPointError('Nonfinite generated image')
            for j in range(len(features)):
                rows.append(image_metrics(predictions[j],targets[j],visible[j]))
                baseline.append(image_metrics(raw['geometry_rgb'][j].numpy(),targets[j],visible[j]))
            preds[offset:offset+len(features)]=predictions;truth[offset:offset+len(features)]=targets;masks[offset:offset+len(features)]=visible
            tokens.extend(raw['token']);groups.extend(raw['scene']);offset+=len(features)
            if offset%256<args.batch_size:
                save_json(args.output/'progress.json',{'evaluated_pairs':offset,'total_pairs':n})
    preds.flush();truth.flush();masks.flush()
    values=np.asarray(rows);geometry_values=np.asarray(baseline);groups=np.asarray(groups)
    np.savez_compressed(args.output/'per-frame-metrics.npz',values=values,geometry=geometry_values,tokens=np.asarray(tokens),groups=groups,indices=np.asarray(indices),columns=np.asarray(columns))
    unique=np.unique(groups);ci=None
    if len(unique)>1:
        sums=np.array([values[groups==g,1].sum() for g in unique]);counts=np.array([(groups==g).sum() for g in unique])
        draw=np.random.default_rng(17).integers(0,len(unique),(2000,len(unique)))
        ci=np.quantile(sums[draw].sum(1)/counts[draw].sum(1),[.025,.975]).tolist()
    metrics=dict(zip(columns,np.nanmean(values,axis=0).tolist()))
    result={'status':'completed','checkpoint':str(args.checkpoint),'checkpoint_sha256':digest(args.checkpoint),
        'feature_grid':config['feature_grid'],'global_step':checkpoint['global_step'],'data_manifest_sha256':config['data_sha256'],'kind':config['kind'],
        'temporal':config['temporal'],'ablation':args.ablation,'sampling_steps':args.steps,'seed':317,'batch_size':args.batch_size,
        'history_seed':419,'ablation_noise_contract':'current-frame noise uses an independent RNG; removing history does not change current noise',
        'pairs':n,'scenes':len(unique),'metrics':metrics,'geometry_baseline':dict(zip(columns,np.nanmean(geometry_values,axis=0).tolist())),
        'scene_bootstrap_PSNR_95pct_dB':ci,'p05_frame_PSNR_dB':float(np.quantile(values[:,1],.05)),
        'sampling_ms_per_frame_mean':float(np.mean(latencies)),'sampling_ms_per_frame_p95':float(np.quantile(latencies,.95)),
        'latency_note':'batch amortized; excludes UVE, data read, history generation, compositing and display',
        'elapsed_seconds':time.monotonic()-start,'device':args.device,
        'measured_at':datetime.now(timezone.utc).isoformat(),'full_validation':n==len(data),
        'independent_test_set':False,'LPIPS':'not measured; dependency/weights unavailable',
        'image_metric_contract':'8-bit RGB display output; SSIM uses 7x7 uniform window, 3-pixel border crop',
        'limits':['Limited cross-camera settings, not arbitrary aerial view','Recorded simulated RGB-D, not road imagery','One training seed','Nominal record timestamps are not live update frequency']}
    save_json(args.output/'summary.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
