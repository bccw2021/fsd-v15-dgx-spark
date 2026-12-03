"""Train the NavDP RGB-D no-goal adaptation with auditable resume and evaluation."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
import shlex
import signal
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.navdp_intern_data import digest, save_json
from scripts.navdp_depthpro2_road import RoadWindows, RoadNavDP


def atomic_torch(path, value):
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    os.replace(temporary, path)


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def precision(device):
    return torch.autocast('cuda', dtype=torch.bfloat16) if device == 'cuda' else nullcontext()


@torch.no_grad()
def evaluate(model, dataset, indices, device, batch_size, seed, output=None, progress=None):
    model.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False, num_workers=0,
                        generator=torch.Generator().manual_seed(seed))
    sums = np.zeros(7, np.float64)
    count, tokens, predictions, scores, targets, baselines = 0, [], [], [], [], []
    for j, batch in enumerate(loader):
        batch = to_device(batch, device)
        with precision(device):
            prediction, score = model.sample(batch, generator, 3)
        target = batch['target'][..., :2]
        distances = (prediction-target[:, None]).norm(dim=-1)
        ade, fde = distances.mean(-1), distances[..., -1]
        top = score.argmax(-1)
        rows = torch.arange(len(top), device=device)
        oracle = ade.argmin(-1)
        cv = (batch['cv']-target).norm(dim=-1)
        values = torch.stack((ade[rows, top], fde[rows, top], ade.min(-1).values,
                              fde[rows, oracle], fde.min(-1).values, cv.mean(-1), cv[:, -1]), -1)
        sums += values.double().sum(0).cpu().numpy()
        count += len(top)
        if output:
            tokens.extend(batch['token']); predictions.append(prediction.float().cpu().numpy())
            scores.append(score.float().cpu().numpy()); targets.append(target.cpu().numpy())
            baselines.append(batch['cv'].cpu().numpy())
        if progress and j % 50 == 0:
            save_json(progress, {'phase': 'full_validation', 'evaluated_windows': count, 'total_windows': len(indices)})
    if not count:
        raise ValueError('No usable validation windows')
    names = ('top1_ADE_m', 'top1_FDE_m', 'oracle_minADE_m', 'oracle_FDE_at_minADE_m',
             'oracle_minFDE_m', 'CAN_CV_ADE_m', 'CAN_CV_FDE_m')
    result = dict(zip(names, (sums/count).tolist()))
    result.update(windows=count, scenes=len({dataset.records[dataset.items[i][0]]['scene'] for i in indices}),
                  candidates=3, denoising_steps=10, seed=seed)
    if output:
        np.savez_compressed(output, predictions=np.concatenate(predictions), scores=np.concatenate(scores),
            target=np.concatenate(targets), can_cv=np.concatenate(baselines), tokens=np.array(tokens))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--decoder-layers', type=int, default=8)
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--eval-windows', type=int, default=4096)
    p.add_argument('--patience', type=int, default=5)
    p.add_argument('--min-epochs', type=int, default=5)
    p.add_argument('--checkpoint-steps', type=int, default=500)
    p.add_argument('--max-steps', type=int, default=0, help='Explicit debug limit; 0 means complete epochs')
    p.add_argument('--allow-partial-data', action='store_true', help='Only a labelled smoke run')
    p.add_argument('--reference-features', action='store_true', help='Labelled matched baseline with original Depth Anything features')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--device', default='cuda', choices=['cpu', 'cuda'])
    args = p.parse_args()
    if args.reference_features or args.allow_partial_data:
        raise ValueError('Road branch always uses full verified Depth Pro 2 cache')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    manifest = json.loads((args.data/'manifest.json').read_text())
    if manifest['encoder']['weights_sha256'] != digest(Path('Depth Pro 2/models/DepthPro2-S/model.safetensors')):
        raise ValueError('Road cache is not the selected Depth Pro 2 weights')
    for record in manifest['segments']:
        if digest(args.data/f"{record['key']}-features.npy") != record['features_sha256']:
            raise ValueError('Frozen feature content hash mismatch')
    train = RoadWindows(manifest, args.data, 'train')
    val = RoadWindows(manifest, args.data, 'val')
    train_scenes = {r['scene'] for r in train.records}
    val_scenes = {r['scene'] for r in val.records}
    train_days = {r.split('|')[1][:10] for r in train_scenes}
    val_days = {r.split('|')[1][:10] for r in val_scenes}
    if train_scenes & val_scenes or train_days & val_days:
        raise ValueError('Route or recording-day leakage')
    # Audit every label before training; never silently clip action labels.
    max_action = 0.
    for w in manifest['windows']:
        target = np.array(w['target_xy_m'])
        base = np.column_stack((w['speed_mps'][-1]*np.arange(1,9)*.5, np.zeros(8)))
        actions = np.diff(np.vstack((np.zeros((1,2)), target-base)), axis=0)*.04
        max_action = max(max_action, float(np.abs(actions).max()))
    if max_action > 1.2:
        raise ValueError(f'Road residual outside declared diffusion support: {max_action}')
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output/'last.pt').exists() and not args.resume:
        raise FileExistsError('Use --resume or an independent output directory')
    data_hash = digest(args.data/'manifest.json')
    model_config = dict(decoder_layers=args.decoder_layers)
    model = RoadNavDP(**model_config).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    total_steps = math.ceil(len(train)/args.batch_size)*args.epochs
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1., end_factor=.5, total_iters=total_steps)
    rng = np.random.default_rng(args.seed)
    eval_indices = sorted(rng.choice(len(val), min(args.eval_windows, len(val)), replace=False).tolist())
    source_hashes = {n: digest(Path(__file__).parent/n) for n in
                     ('navdp_intern_model.py', 'navdp_intern_data.py', 'navdp_depthpro2_road.py', 'train_depthpro2_road.py', 'train_comma_pilot.py')}
    settings = {'model': model_config, 'batch_size': args.batch_size, 'epochs': args.epochs, 'lr': args.lr,
                'seed': args.seed, 'eval_indices': eval_indices, 'source_sha256': source_hashes,
                'patience': args.patience, 'min_epochs': args.min_epochs,
                'normalization': 'past-CAN nominal 0.5..4s base + residual dx,dy * .04; two action channels; camera origin',
                'diffusion': {'steps': 10, 'beta_schedule': 'squaredcos_cap_v2', 'prediction_type': 'epsilon', 'clip_range': 1.2},
                'loss': '.8 epsilon MSE + .2 demonstration-match score MSE; no ESDF critic supervision',
                'branches': {'frozen_rgb': 'Depth Pro 2-S pretrained frozen pool2x4; verified existing road cache', 'depth_encoder': 'not available in road data; branch removed',
                    'fusion_and_diffusion': 'trained', 'score': 'demonstration matching, not collision safety',
                    'depth_supervision': 'not trained', 'scene_display': 'not trained', 'navigation_goal': 'unknown/masked'}}
    epoch, next_batch, global_step, best_ade, best_epoch, stale = 1, 0, 0, float('inf'), None, 0
    resumed = None
    if args.resume:
        checkpoint = torch.load(args.output/'last.pt', map_location=args.device, weights_only=False)
        if checkpoint['data_manifest_sha256'] != data_hash or checkpoint['settings'] != settings:
            raise ValueError('Resume settings, source code, or dataset identity mismatch')
        model.load_state_dict(checkpoint['model'], strict=True)
        optimizer.load_state_dict(checkpoint['optimizer']); scheduler.load_state_dict(checkpoint['scheduler'])
        epoch, next_batch, global_step = checkpoint['epoch'], checkpoint['next_batch'], checkpoint['global_step']
        best_ade, best_epoch, stale = checkpoint['best_ade'], checkpoint['best_epoch'], checkpoint['stale_evaluations']
        torch.set_rng_state(checkpoint['torch_rng'].cpu())
        if args.device == 'cuda':
            torch.cuda.set_rng_state_all([r.cpu() for r in checkpoint['cuda_rng']])
        np.random.set_state(checkpoint['numpy_rng']); random.setstate(checkpoint['python_rng'])
        resumed = {'epoch': epoch, 'next_batch': next_batch, 'global_step': global_step}
    environment = {'python': sys.version, 'torch': torch.__version__, 'cuda': torch.version.cuda,
        'device': torch.cuda.get_device_name() if args.device == 'cuda' else 'cpu',
        'dependencies': {n: version(n) for n in ('diffusers', 'numpy', 'Pillow', 'pyarrow')},
        'precision': 'bf16 autocast; fp32 optimizer and losses; TF32 disabled'}
    runtime = {'command': shlex.join([sys.executable, *sys.argv]), 'environment': environment,
        'settings': settings, 'data_manifest_sha256': data_hash, 'data_identity': manifest['encoder'],
        'coverage': manifest['coverage'], 'parameters': sum(p.numel() for p in model.parameters()),
        'resumed_from': resumed, 'started_at': datetime.now(timezone.utc).isoformat(),
        'scope': 'SMOKE TEST' if args.allow_partial_data or args.max_steps else 'ALL CACHED COMMA2K19 VALID WINDOWS',
        'initialization': 'random adapter/fusion/diffusion/score; frozen Depth Pro 2 RGB; no old optimizer or policy weights', 'action_support_max_abs': max_action}
    save_json(args.output/f'run-start-{global_step}.json', runtime)
    save_json(args.output/'validation-selection.json', {'indices': eval_indices,
        'tokens': [val.windows[i]['token'] for i in eval_indices]})

    def checkpoint_value():
        return {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
            'settings': settings, 'epoch': epoch, 'next_batch': next_batch, 'global_step': global_step,
            'best_ade': best_ade, 'best_epoch': best_epoch, 'stale_evaluations': stale,
            'data_manifest_sha256': data_hash, 'data_identity': manifest['encoder'],
            'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all() if args.device == 'cuda' else [],
            'numpy_rng': np.random.get_state(), 'python_rng': random.getstate(), 'runtime': runtime}

    def log(value):
        value['at'] = datetime.now(timezone.utc).isoformat()
        with open(args.output/'metrics.jsonl', 'a') as f:
            f.write(json.dumps(value)+'\n')
        save_json(args.output/'progress.json', value)
        print(json.dumps(value), flush=True)

    stop_requested = [False]
    def request_stop(signum, frame):
        stop_requested[0] = True
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGUSR1, request_stop)
    start_time = time.monotonic()
    starting_step = global_step
    stop_reason = 'epochs_completed'
    while epoch <= args.epochs:
        permutation = torch.randperm(len(train), generator=torch.Generator().manual_seed(args.seed+epoch)).tolist()
        offset = next_batch*args.batch_size
        loader = DataLoader(Subset(train, permutation[offset:]), batch_size=args.batch_size,
            num_workers=args.workers, pin_memory=args.device == 'cuda',
            generator=torch.Generator().manual_seed(args.seed+epoch), persistent_workers=args.workers > 0)
        model.train()
        running, seen = 0., 0
        for batch in loader:
            batch = to_device(batch, args.device)
            optimizer.zero_grad(set_to_none=True)
            with precision(args.device):
                loss, parts = model.training_loss(batch)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite loss; last committed checkpoint preserved')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step(); scheduler.step()
            global_step += 1; next_batch += 1
            running += loss.item()*len(batch['rgb']); seen += len(batch['rgb'])
            if global_step == starting_step+1 or global_step % 20 == 0:
                log({'phase': 'training', 'epoch': epoch, 'batch_in_epoch': next_batch,
                    'batches_per_epoch': math.ceil(len(train)/args.batch_size), 'global_step': global_step,
                    'loss': loss.item(), 'noise_mse': parts['noise_mse'].item(),
                    'matching_score_mse': parts['matching_score_mse'].item(), 'grad_norm': norm.item(),
                    'seconds_per_update': (time.monotonic()-start_time)/(global_step-starting_step),
                    'train_windows': len(train), 'validation_windows': len(val),
                    'peak_allocated_GiB': torch.cuda.max_memory_allocated()/1024**3 if args.device == 'cuda' else None})
            if global_step % args.checkpoint_steps == 0 or global_step == starting_step+1:
                atomic_torch(args.output/'last.pt', checkpoint_value())
            if stop_requested[0]:
                atomic_torch(args.output/'last.pt', checkpoint_value())
                save_json(args.output/'interrupted.json', {'status': 'checkpointed_stop', 'global_step': global_step, 'epoch': epoch, 'next_batch': next_batch})
                log({'phase': 'checkpointed_stop', 'global_step': global_step, 'epoch': epoch, 'next_batch': next_batch})
                return
            if args.max_steps and global_step >= args.max_steps:
                stop_reason = 'explicit_smoke_step_limit'
                atomic_torch(args.output/'last.pt', checkpoint_value())
                break
        if stop_reason == 'explicit_smoke_step_limit':
            break
        metrics = evaluate(model, val, eval_indices, args.device, args.batch_size, args.seed+100)
        improved = metrics['top1_ADE_m'] < best_ade-.005
        if improved:
            best_ade, best_epoch, stale = metrics['top1_ADE_m'], epoch, 0
        else:
            stale += 1
        log({'phase': 'epoch_complete', 'epoch': epoch, 'global_step': global_step,
             'train_loss_for_this_session': running/max(seen, 1), 'validation_subset': metrics,
             'best_epoch': best_epoch, 'stale_evaluations': stale})
        epoch += 1; next_batch = 0
        state = checkpoint_value()
        atomic_torch(args.output/'last.pt', state)
        if improved:
            atomic_torch(args.output/'best.pt', state)
        if stale >= args.patience and epoch-1 >= args.min_epochs:
            stop_reason = 'validation_plateau'
            break
    if stop_reason == 'explicit_smoke_step_limit':
        selected = evaluate(model, val, eval_indices, args.device, min(8, args.batch_size), args.seed+100)
        summary = {'status': 'smoke_completed', 'stop_reason': stop_reason, 'global_step': global_step,
                   'selected_validation': selected, 'not_a_full_training_result': True}
    else:
        best = torch.load(args.output/'best.pt', map_location=args.device, weights_only=False)
        model.load_state_dict(best['model'], strict=True)
        full = evaluate(model, val, list(range(len(val))), args.device, args.batch_size, args.seed+200,
                        args.output/'full-validation-predictions.npz', args.output/'progress.json')
        summary = {'status': 'completed', 'stop_reason': stop_reason, 'epochs_completed': epoch-1,
            'global_step': global_step, 'best_epoch': best_epoch, 'full_validation': full,
            'coverage': manifest['coverage'], 'runtime': runtime,
            'validation_note': 'Checkpoint selected on fixed validation subset; full validation is not an independent test set.'}
    summary['encoder'] = settings['branches']['frozen_rgb']
    summary['peak_allocated_GiB'] = torch.cuda.max_memory_allocated()/1024**3 if args.device == 'cuda' else None
    summary['finished_at'] = datetime.now(timezone.utc).isoformat()
    save_json(args.output/'summary.json', summary)
    log(summary)


if __name__ == '__main__':
    main()
