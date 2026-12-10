"""Fixed-budget causal CAN-motion experiment; immutable prior results are reused."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import random
import shlex
import sys
import time
import numpy as np
import torch
from miniworld_runtime import ROOT, BASE, VAE, environment, setup, sha256, write_json, load_model
from miniworld_motion_condition import condition_for_motion
from run_miniworld_single import flow_loss, sync
from run_miniworld_expanded import sample_order

OLD = ROOT / 'runs/miniworld-expanded-20261207'
SCALES = (0., .01, .03, .1, .3)
MODES = ('repeat_current', 'static_base', 'motion_base', 'static_uve', 'motion_uve',
         'static_uve_motion_pose', 'motion_uve_static_pose', 'motion_uve_wrong_speed')
SOURCES = ('scripts/run_miniworld_motion.py', 'scripts/evaluate_miniworld_motion.py',
           'scripts/miniworld_motion_condition.py', 'scripts/miniworld_experiment_condition.py',
           'scripts/miniworld_conditioned.py', 'scripts/miniworld_sequential.py',
           'scripts/miniworld_runtime.py', 'scripts/run_miniworld_single.py',
           'scripts/run_miniworld_expanded.py', 'scripts/evaluate_miniworld_expanded.py',
           'scripts/measure_miniworld_perceptual.py',
           'source/MiniWorld/miniworld/miniworld.py', 'source/MiniWorld/miniworld/denoiser.py',
           'source/MiniWorld/miniworld/conditioning/poses.py', 'source/MiniWorld/miniworld/vae/codec.py')


def progress(run, stage, **fields):
    obj = dict(stage=stage, updated_utc=datetime.now(timezone.utc).isoformat(), **fields)
    write_json(run / 'progress.json', obj)
    print(json.dumps(obj), flush=True)


def inventory(run, need_cache=True):
    mp = run / 'data/manifest.json'
    m = json.loads(mp.read_text())
    if m['status'] != 'complete':
        raise ValueError('Data manifest must be complete')
    rows = {r['sample_id']: r for r in m['samples']}
    if len(rows) != len(m['samples']):
        raise ValueError('Duplicate data IDs')
    day_parts, route_parts = {}, {}
    for r in rows.values():
        part = r['eval_partition']
        if part not in ('train', 'dev', 'test') or r['split'] != ('train' if part == 'train' else 'val'):
            raise ValueError('Invalid source split/partition')
        for table, key in ((day_parts, r['recording_day']), (route_parts, r['route'])):
            if key in table and table[key] != part:
                raise ValueError('Day or route crosses partitions')
            table[key] = part
    counts = dict(Counter(r['eval_partition'] for r in rows.values()))
    if counts.get('train') != 192 or counts.get('dev') != 16 or not 4 <= counts.get('test', 0) <= 28:
        raise ValueError(f'Unexpected fixed budget: {counts}')
    old = json.loads((OLD / 'data-complete/manifest.json').read_text())
    if m['source_preparation']['manifest_sha256'] != sha256(OLD / 'data-complete/manifest.json') or m['source_preparation']['cache_index_sha256'] != sha256(OLD / 'cache/index.json'):
        raise ValueError('Original data/cache source identity changed')
    old_rows = {r['sample_id']: r for r in old['samples']}
    for r in rows.values():
        if r['eval_partition'] != 'test':
            if any(r[k] != old_rows[r['sample_id']][k] for k in ('sha256', 'route', 'split', 'eval_partition')):
                raise ValueError('Reused training/development data changed')
        elif r['recording_day'] in {x['recording_day'] for x in old['samples']}:
            raise ValueError('Test day already used by prior expanded experiment')
    out = dict(manifest_sha256=sha256(mp), data_rows=rows, windows=counts,
               routes=dict(Counter(route_parts.values())), manifest_path=str(mp))
    if need_cache:
        ip = run / 'cache/index.json'
        idx = json.loads(ip.read_text())
        cr = {r['sample_id']: r for r in idx['samples']}
        if len(cr) != len(idx['samples']) or set(cr) != set(rows) or idx['manifest_sha256'] != out['manifest_sha256']:
            raise ValueError('Cache manifest coverage/provenance mismatch')
        out.update(cache_rows=cr, cache_index_sha256=sha256(ip))
    return out


def load_samples(run, inv, partitions):
    """Only requested partitions are deserialized; restore CAN from verified NPZ."""
    samples = []
    for sid, row in sorted(inv['data_rows'].items()):
        if row['eval_partition'] not in partitions:
            continue
        cache = inv['cache_rows'][sid]
        cp, dp = run / 'cache' / cache['file'], run / 'data' / row['file']
        if sha256(cp) != cache['sha256'] or sha256(dp) != row['sha256']:
            raise ValueError(f'Content hash mismatch {sid}')
        sample = torch.load(cp, map_location='cpu', weights_only=True)
        if sample['source_sha256'] != row['sha256'] or any(sample[k] != row[k] for k in ('sample_id','route','split')):
            raise ValueError('Cached identity mismatch')
        for k in ('partition', 'eval_partition'):
            if k in sample and sample[k] != row['eval_partition']:
                raise ValueError('Cached partition mismatch')
            sample[k] = row['eval_partition']
        if 'recording_day' in sample and sample['recording_day'] != row['recording_day']:
            raise ValueError('Cached recording day conflicts with manifest')
        sample['recording_day'] = row['recording_day']
        with np.load(dp, allow_pickle=False) as data:
            if float(data['cutoff_timestamp_s']) != float(row['cutoff_timestamp_s']):
                raise ValueError('NPZ/manifest cutoff mismatch')
            for key in ('history_timestamp_s', 'history_speed_timestamp_s', 'history_speed_mps'):
                value = torch.from_numpy(data[key].copy())
                if key in sample and not torch.equal(torch.as_tensor(sample[key]), value):
                    raise ValueError(f'Cached observation conflicts with raw NPZ: {key}')
                sample[key] = value
            if float(sample['history_timestamp_s'][-1]) != float(row['cutoff_timestamp_s']) or float(sample['cutoff_timestamp_s']) != float(row['cutoff_timestamp_s']):
                raise ValueError('Cutoff mismatch')
        if tuple(sample['initial_latent'].shape) != (1,48,1,16,28) or tuple(sample['rgb'].shape) != (9,256,448,3):
            raise ValueError('Unexpected fixed experiment dimensions')
        from miniworld_motion_condition import causal_current_speed
        causal_current_speed(sample)
        samples.append(sample)
    return samples


def declare(args):
    inv = inventory(args.run, need_cache=False)
    path = args.run / 'experiment-plan.json'
    if path.exists():
        raise FileExistsError('Plan already declared')
    plan = dict(status='predeclared', created_utc=datetime.now(timezone.utc).isoformat(),
        manifest_sha256=inv['manifest_sha256'], windows=inv['windows'], routes=inv['routes'], seed=17,
        scales=list(SCALES), scale_selection='Frozen base, equal-route dev LPIPS; minimum positive scale, smaller scale breaks exact ties. Zero scale is a diagnostic. If zero is better, still train the best positive candidate as a predeclared motion hypothesis test; never call scale calibration successful.',
        checkpoint_selection='Fresh motion adapter at 250/500/1000; equal-route dev LPIPS minimum, earlier step ties. Static adapter is frozen prior dev-selected step 1000.',
        training=dict(updates=1000, checkpoints=[250,500,1000], optimizer='AdamW',lr=1e-4,weight_decay=.01,batch_size=1,gradient_clip=1.,trainable='UVE adapter only; Depth Pro 2, MiniWorld and VAE frozen',sample_order='Identical to prior static run: seed17, sorted IDs, SeedSequence([seed,epoch])',loss='Identical independent chunk logit-normal flow, per-step seed18+step, shift2.667'),
        sampling_steps=8, modes=list(MODES), test='All eligible windows from up to seven entirely unused validation recording days. Final test once after scale and checkpoint frozen. Old test retired. No model-based sample exclusions.',
        conditioning='Four observed RGB frames + their past CAN speed observations; constant latest speed along initial optical +z; world-to-camera Tz=-v*t*scale. Query dt fixed 0:.1:.8. No future timestamps/poses/optimized ego inputs. Last UVE grid repeated without warping.',
        input_change='Past measured CAN speed is an additional input beyond the single RGB camera; this is not an RGB-only motion estimator.',
        speed_gate='motion_uve vs static_uve, motion_base and repeat_current: paired equal-route bootstrap 95% CI strictly below zero for LPIPS and above zero for SSIM for every comparison. Otherwise no speed optimization.',
        diagnostic='Cross-adapter/pose controls disentangle pose at inference from retraining. Wrong-speed arm holds recipient timestamps/UVE/seed, substitutes another test-route last observed speed; synthetic control, not a physical measurement. Correct-speed utility requires LPIPS and SSIM CI favorable vs wrong-speed.',
        bootstrap=dict(seed=17,replicates=10000,unit='route; paired windows within route averaged first'),
        limitations=['Empirical global RE10K SfM units/meter, not calibrated metric conversion','No turning, acceleration, roll/pitch or calibrated vehicle-to-camera extrinsics','Nominal EON intrinsics','UVE target-view features are not geometrically warped','Short .8s forecast; small number of held-out days','Previous dev reused for tuning; prior test excluded'],
        old_static_checkpoint=dict(path=str(OLD/'training/checkpoint-1000.pt'),sha256=sha256(OLD/'training/checkpoint-1000.pt')),
        old_manifest_sha256=sha256(OLD/'data-complete/manifest.json'), command=shlex.join([sys.executable,*sys.argv]))
    write_json(path,plan)
    progress(args.run,'plan_frozen',windows=inv['windows'])


def prepare(args):
    from depthpro2_streaming_uve import StreamingDepthPro2UVE
    from miniworld.vae.codec import load_wan22_vae, vae_encode
    inv = inventory(args.run, need_cache=False)
    plan = json.loads((args.run/'experiment-plan.json').read_text())
    if plan['manifest_sha256'] != inv['manifest_sha256']:
        raise ValueError('Plan/data mismatch')
    out=args.run/'cache'
    out.mkdir(exist_ok=True)
    if (out/'index.json').exists() or list(out.glob('*.pt')):
        raise FileExistsError('Cache already exists')
    reused=json.loads((args.run/'cache-reused/index.json').read_text())
    rows=[]
    for row in reused['samples']:
        src=args.run/'cache-reused'/row['file']
        if sha256(src) != row['sha256'] or inv['data_rows'][row['sample_id']]['eval_partition'] == 'test':
            raise ValueError('Invalid reused cache')
        os.link(src,out/row['file'])
        rows.append(row)
    uve=StreamingDepthPro2UVE()
    cached,timings=[],[]
    new=[r for r in inv['data_rows'].values() if r['eval_partition']=='test']
    for i,item in enumerate(new):
        path=args.run/'data'/item['file']
        if sha256(path) != item['sha256']:
            raise ValueError('New test source hash mismatch')
        with np.load(path,allow_pickle=False) as data:
            history,times,rgb,k=(data[x] for x in ('history_rgb','history_timestamp_s','rgb','intrinsic'))
            if not np.array_equal(history[-1],rgb[0]) or times[-1] != item['cutoff_timestamp_s']:
                raise ValueError('Observed RGB cutoff mismatch')
            uve.reset(item['sample_id']); outputs=[]
            for frame,stamp in zip(history,times):
                sync(); started=time.perf_counter()
                pred=uve.step(frame,float(stamp),item['sample_id'],float(k[0,0]))
                sync(); timings.append(time.perf_counter()-started)
                outputs.append(pred['features'].cpu())
            sample={k:item[k] for k in ('sample_id','split','route','recording_day','eval_partition','cutoff_timestamp_s')}
            sample.update(source_sha256=item['sha256'],partition='test',rgb=torch.from_numpy(rgb.copy()),intrinsic=torch.from_numpy(k.copy()),history_timestamp_s=torch.from_numpy(times.copy()),uve_features=torch.stack(outputs),depth_m=pred['depth_m'].cpu())
            cached.append(sample)
        progress(args.run,'test_uve_cache',completed=i+1,total=len(new))
    signature=uve.signature()
    del uve,pred,outputs
    gc.collect();torch.cuda.empty_cache()
    vae=load_wan22_vae({'vae_checkpoint':str(VAE)})
    errors=[]
    for i,sample in enumerate(cached):
        video=sample['rgb'].to('cuda').permute(3,0,1,2)[None].float()/127.5-1
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            latents,seed=vae_encode(vae,video),vae_encode(vae,video[:,:,:1])
        error=float((latents[:,:,:1]-seed).abs().max());errors.append(error)
        if error>.02:raise ValueError('VAE seed causality error')
        sample.update(target_latents=latents.cpu().float(),initial_latent=seed.cpu().float())
        file=sample['sample_id']+'.pt';torch.save(sample,out/file)
        rows.append({**{k:sample[k] for k in ('sample_id','split','route','partition','recording_day')},'file':file,'sha256':sha256(out/file)})
        progress(args.run,'test_vae_cache',completed=i+1,total=len(cached))
    write_json(out/'index.json',dict(samples=rows,manifest_sha256=inv['manifest_sha256'],environment=environment(),uve_signature=signature,vae_sha256=sha256(VAE),uve_frame_seconds=timings,vae_seed_max_abs_errors=errors,reused_cache_index_sha256=sha256(args.run/'cache-reused/index.json')))
    inventory(args.run)
    progress(args.run,'cache_complete',windows=inv['windows'])


def train(args):
    from miniworld_conditioned import inject_uve_conditioner
    from evaluate_miniworld_motion import validate_frozen_scale
    inv=inventory(args.run)
    selection=validate_frozen_scale(args.run,inv)
    scale=float(selection['selected_units_per_meter'])
    if scale not in SCALES[1:] or selection['manifest_sha256']!=inv['manifest_sha256'] or selection['cache_index_sha256']!=inv['cache_index_sha256']:
        raise ValueError('Scale not frozen against this inventory')
    training={s['sample_id']:s for s in load_samples(args.run,inv,{'train'})}
    torch.manual_seed(17);np.random.seed(17);random.seed(17)
    denoiser,info=load_model(3,256,448,checkpointing=True)
    adapter=inject_uve_conditioner(denoiser)
    optimizer=torch.optim.AdamW(adapter.parameters(),lr=1e-4,weight_decay=.01)
    conditions={key:condition_for_motion(s,rollout_frames=3,units_per_meter=scale)[0] for key,s in training.items()}
    config=dict(model=info,seed=17,base_sha256=sha256(BASE),cache_index_sha256=inv['cache_index_sha256'],manifest_sha256=inv['manifest_sha256'],plan_sha256=sha256(args.run/'experiment-plan.json'),scale_selection_sha256=sha256(args.run/'scale-selection.json'),units_per_meter=scale,optimizer='AdamW',lr=1e-4,weight_decay=.01,batch_size=1,adapter_bottleneck=64,updates=1000,windows=inv['windows'],routes=inv['routes'],clean_context_latents=1,train_time_shift=2.667,resume_start_step=0,code_sha256={n:sha256(ROOT/n) for n in SOURCES},command=shlex.join([sys.executable,*sys.argv]))
    out=args.run/'training';out.mkdir(exist_ok=True)
    if list(out.iterdir()):raise FileExistsError('Fresh fixed-budget run only; preserve existing training')
    denoiser.net.train();sync();started=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    ids=sorted(training)
    with (out/'steps-0.jsonl').open('x') as log:
        for step in range(1000):
            sid=sample_order(ids,step,17);optimizer.zero_grad(set_to_none=True)
            loss=flow_loss(denoiser.net,training[sid],conditions[sid],18+step)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(adapter.parameters(),1.,error_if_nonfinite=True);optimizer.step()
            row=dict(step=step+1,sample_id=sid,loss=float(loss.detach()),gradient_norm=float(norm));log.write(json.dumps(row)+'\n');log.flush()
            if (step+1)%25==0 or step==0:progress(args.run,'training',completed=step+1,total=1000,last=row)
            if step+1 in (250,500,1000):
                state=dict(adapter=adapter.state_dict(),optimizer=optimizer.state_dict(),config=config,step=step+1,epoch=(step+1)/len(ids),resume_start_step=0,torch_rng_state=torch.get_rng_state(),cuda_rng_state=torch.cuda.get_rng_state(),rng_policy='Same prior static run order and per-step flow noise seed18+step')
                target=out/f'checkpoint-{step+1}.pt';torch.save(state,target.with_suffix('.tmp.pt'));target.with_suffix('.tmp.pt').replace(target)
    sync()
    write_json(out/'report.json',dict(config=config,environment=environment(),completed_step=1000,elapsed_seconds=time.perf_counter()-started,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),trainable_parameters=sum(p.numel() for p in adapter.parameters()),checkpoints=[dict(step=n,file=f'checkpoint-{n}.pt',sha256=sha256(out/f'checkpoint-{n}.pt')) for n in (250,500,1000)]))
    progress(args.run,'training_complete',completed=1000)


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('stage',choices=('declare','prepare','train'));p.add_argument('--run',type=Path,default=ROOT/'runs/miniworld-motion-20261207');args=p.parse_args()
    setup();globals()[args.stage](args)
if __name__=='__main__':main()
