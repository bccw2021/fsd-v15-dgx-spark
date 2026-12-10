"""Finite online-update simulation using delayed labels from recorded data.

Uses cached, frozen Depth Pro 2 features. No live camera, control output, or
claim of novel data / prequential generalization. Existing runs are read-only.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import shlex
import signal
import sys
import time

import numpy as np
import torch
from torch.utils.data import default_collate
from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.navdp_intern_data import digest, save_json
from scripts.navdp_depthpro2_model import DepthProInternWindows, NavDPDepthPro2
from scripts.navdp_online_model import NavDPOnline
from scripts.navdp_online_stream import make_plan, load_matured, ReplayMemory, validation_regressed
from scripts.train_depthpro2_navdp import atomic_torch, evaluate, precision, to_device
from scripts.evaluate_depthpro2_experiment import verify


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--initialize', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--tensorboard-dir', type=Path)
    p.add_argument('--max-updates', type=int, default=1000)
    p.add_argument('--new-per-update', type=int, default=16)
    p.add_argument('--old-per-update', type=int, default=16)
    p.add_argument('--memory-size', type=int, default=8192)
    p.add_argument('--initial-memory', type=int, default=2048)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--record-fps', type=float, default=30,
                   help='Simulator frame-index ticks per second; 0 only for unpaced checks')
    p.add_argument('--eval-every', type=int, default=200)
    p.add_argument('--eval-windows', type=int, default=4096)
    p.add_argument('--checkpoint-every', type=int, default=50)
    p.add_argument('--regression-limit', type=float, default=.05)
    p.add_argument('--regression-patience', type=int, default=2)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--stop-after', type=int, default=0,
                   help='Graceful per-invocation stop, for resume verification')
    args = p.parse_args()
    if min(args.max_updates, args.new_per_update, args.old_per_update, args.eval_every,
           args.eval_windows, args.checkpoint_every, args.regression_patience) <= 0:
        p.error('Counts must be positive')
    if not (0 < args.lr <= 1e-4 and args.record_fps >= 0 and args.regression_limit > 0):
        p.error('Invalid learning rate, replay speed, or regression threshold')
    if not args.old_per_update <= args.initial_memory <= args.memory_size:
        p.error('Replay memory is too small')
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / 'trainer.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (args.output / 'summary.json').exists():
        raise FileExistsError('This finite experiment is complete; use a new directory')
    if (args.output / 'last.pt').exists() and not args.resume:
        raise FileExistsError('Existing checkpoint; explicitly resume it')
    if args.resume and not (args.output / 'last.pt').exists():
        raise FileNotFoundError('No complete online checkpoint to resume')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this bounded replay experiment')
    device = 'cuda'
    train = DepthProInternWindows(args.data, 'train')
    val = DepthProInternWindows(args.data, 'val')
    train_scenes = {r['scene'] for r in train.records}
    val_scenes = {r['scene'] for r in val.records}
    if train_scenes & val_scenes or not train.manifest['all_cached_scenes']:
        raise ValueError('A complete scene-disjoint cache is required')
    base = torch.load(args.initialize, map_location='cpu', weights_only=False)
    data_hash = digest(args.data / 'manifest.json')
    if base['data_manifest_sha256'] != data_hash:
        raise ValueError('Initial weights and dataset manifest differ')
    plan = make_plan(train, args.max_updates * args.new_per_update)
    if len(plan) < args.max_updates * args.new_per_update:
        raise ValueError('Requested replay budget exceeds available data')
    plan_hash = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    online_indexes = {event['index'] for event in plan}
    old_pool = np.array([i for i in range(len(train)) if i not in online_indexes], dtype=np.int64)
    initial = np.random.default_rng(args.seed).choice(old_pool, args.initial_memory, replace=False).tolist()
    memory = ReplayMemory(initial, args.memory_size, args.seed + 1)
    del old_pool
    selection = base['settings']['eval_indices'][:args.eval_windows]
    source_names = ['train_navdp_online.py', 'navdp_online_stream.py', 'navdp_online_model.py', 'navdp_intern_data.py',
                    'navdp_depthpro2_model.py', 'navdp_intern_model.py', 'train_depthpro2_navdp.py',
                    'evaluate_depthpro2_experiment.py']
    settings = {k: v for k, v in vars(args).items() if k not in
                ['output', 'tensorboard_dir', 'resume', 'stop_after', 'data', 'initialize']}
    settings.update(model=base['settings']['model'], evaluation_indices=selection,
                    evaluation_seed=117, evaluation_batch_size=32, replay_plan_sha256=plan_hash,
                    source_sha256={n: digest(ROOT / 'scripts' / n) for n in source_names},
                    initialization_sha256=digest(args.initialize), base_step=base['global_step'])
    model = NavDPOnline(**settings['model']).cuda()
    model.load_state_dict(base['model'], strict=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    step, cursor, best_step, stale, total_update_seconds = 0, 0, 0, 0, 0.
    baseline, best_metric = None, None
    if args.resume:
        saved = torch.load(args.output / 'last.pt', map_location='cpu', weights_only=False)
        if saved['settings'] != settings or saved['data_manifest_sha256'] != data_hash:
            raise ValueError('Resume source, data, or settings mismatch')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        step, cursor = saved['online_step'], saved['stream_cursor']
        best_step, stale = saved['best_online_step'], saved['regression_count']
        baseline, best_metric = saved['baseline'], saved['best_metric']
        total_update_seconds = saved['total_update_seconds']
        memory.load_state_dict(saved['replay_memory'])
        torch.set_rng_state(saved['torch_rng'])
        torch.cuda.set_rng_state_all(saved['cuda_rng'])
        np.random.set_state(saved['numpy_rng']); random.setstate(saved['python_rng'])
        del saved
    del base
    event_dir = args.tensorboard_dir or args.output / 'events'
    writer = SummaryWriter(str(event_dir), flush_secs=5, purge_step=step + 1 if args.resume else None)
    runtime = {'command': shlex.join([sys.executable, *sys.argv]), 'settings': settings,
        'device': torch.cuda.get_device_name(), 'python': sys.version, 'torch': str(torch.__version__),
        'numpy': np.__version__, 'cuda': torch.version.cuda,
        'precision': 'bf16 autocast; FP32 optimizer/losses; TF32 disabled; deterministic algorithms; depth ViT positional interpolation on CPU',
        'initialization': {'path': str(args.initialize), 'sha256': settings['initialization_sha256'],
                           'global_step': settings['base_step'], 'optimizer': 'fresh Adam at 1e-5; online resume restores it'},
        'online_resume_step': step, 'source_coverage': train.manifest['coverage'],
        'planned_new_windows': len(plan), 'planned_scenes': sorted({x['scene'] for x in plan}),
        'historical_memory_windows': len(initial), 'source': 'local prerecorded training cache; already seen by initial model',
        'clock': 'camera episode frame order; round robin across scenes; no global scene chronology; pauses for evaluation/save',
        'limits': ['Recorded replay, not live camera data', 'Cached frozen UVE, no new encoding or depth supervision',
                   'Offline eligibility filtering precedes replay; this is not an unfiltered streaming benchmark',
                   'No prequential or unseen-data claim', 'Validation used for selection',
                   'Finite pilot, not an additional complete pass over all windows'],
        'started_at': datetime.now(timezone.utc).isoformat()}
    save_json(args.output / f'run-start-{step}.json', runtime)
    save_json(args.output / 'replay-plan.json', {'sha256': plan_hash, 'events': plan})
    save_json(args.output / 'historical-memory-initial.json', {'indices': initial})
    writer.add_text('configuration/online_replay', json.dumps(runtime, ensure_ascii=False, indent=2), step)
    stop = [False]
    for sig in [signal.SIGINT, signal.SIGTERM, signal.SIGUSR1]:
        signal.signal(sig, lambda *_: stop.__setitem__(0, True))

    def log(row):
        row.update(online_step=step, global_step=settings['base_step'] + step,
                   at=datetime.now(timezone.utc).isoformat())
        with (args.output / 'metrics.jsonl').open('a') as f:
            f.write(json.dumps(row, allow_nan=False) + '\n')
        save_json(args.output / 'progress.json', row)
        print(json.dumps(row, allow_nan=False), flush=True)

    def state():
        return {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'settings': settings,
                'global_step': settings['base_step'] + step, 'online_step': step,
                'stage': 'online_replay', 'epoch': 0, 'next_batch': step,
                'stream_cursor': cursor, 'replay_memory': memory.state_dict(),
                'best_online_step': best_step, 'baseline': baseline, 'best_metric': best_metric,
                'regression_count': stale, 'total_update_seconds': total_update_seconds,
                'data_manifest_sha256': data_hash, 'data_identity': train.manifest['identity'],
                'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(),
                'numpy_rng': np.random.get_state(), 'python_rng': random.getstate(), 'runtime': runtime}

    def validation():
        name = f'validation-{step:06d}'
        log({'phase': 'validation', 'evaluated_windows': 0, 'total_windows': len(selection)})
        metric = evaluate(model, val, selection, device, 32, 117, args.output / f'{name}.npz')
        checked, ade, fde = verify(args.output / f'{name}.npz', metric, 'intern')
        save_json(args.output / f'{name}.json', {'metrics': metric, 'numpy_verified': checked,
                  'p95_ADE_m': float(np.quantile(ade, .95)), 'p95_FDE_m': float(np.quantile(fde, .95)),
                  'selection_indices': selection, 'independent_test_set': False})
        for key, value in metric.items():
            if key.endswith('_m'):
                prefix = 'diagnostic_oracle' if key.startswith('oracle_') else 'validation_selection'
                writer.add_scalar(f'{prefix}/{key}', value, step)
        writer.flush()
        return metric

    try:
        if baseline is None:
            baseline = validation(); best_metric = baseline
            atomic_torch(args.output / 'best.pt', state())
            atomic_torch(args.output / 'last.pt', state())
            save_json(args.output / 'best-selection.json', {'online_step': 0, 'metrics': baseline})
            log({'phase': 'baseline_complete', 'validation_subset': baseline})
        # Reset only the wall-clock anchor on resume; data cursor and update RNG persist.
        start_step = step
        previous_tick = plan[cursor - 1]['tick'] if cursor else 0
        wall_anchor = time.monotonic()
        start_tick = previous_tick
        paused_seconds = 0.
        reason = 'update_budget_completed'
        while step < args.max_updates:
            if stop[0]:
                reason = 'checkpointed_stop'; break
            events = plan[cursor:cursor + args.new_per_update]
            current_tick = events[-1]['tick']
            if args.record_fps:
                due = wall_anchor + paused_seconds + (current_tick - start_tick) / args.record_fps
                while time.monotonic() < due and not stop[0]:
                    time.sleep(min(.2, max(0., due-time.monotonic())))
            if stop[0]:
                reason = 'checkpointed_stop'; break
            old_indices = memory.sample(args.old_per_update)
            # Loading target/action tensors is forbidden before label maturity.
            values = [load_matured(train, event, current_tick) for event in events]
            values += [train[i] for i in old_indices]
            batch = to_device(default_collate(values), device)
            model.train(); optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize(); tick = time.monotonic()
            with precision(device):
                loss, parts = model.training_loss(batch)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite loss; previous complete checkpoint retained')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step(); torch.cuda.synchronize()
            duration = time.monotonic() - tick
            total_update_seconds += duration
            step += 1; cursor += len(events)
            memory.add([v['index'] for v in events])
            update = {'phase': 'training', 'loss': loss.item(), 'noise_mse': parts['noise_mse'].item(),
                      'matching_score_mse': parts['matching_score_mse'].item(), 'grad_norm': norm.item(),
                      'new_windows_seen': cursor, 'new_windows_budget': len(plan),
                      'buffer_windows': len(memory.indices), 'record_tick': current_tick,
                      'simulated_record_seconds_at_30fps': current_tick / 30,
                      'update_seconds': duration, 'mean_update_seconds': total_update_seconds / step,
                      'new_tokens': [v['token'] for v in events], 'old_indices': old_indices,
                      'label_delay_record_steps': train.horizon,
                      'peak_allocated_GiB': torch.cuda.max_memory_allocated() / 1024**3}
            for key in ['loss', 'noise_mse', 'matching_score_mse', 'grad_norm']:
                writer.add_scalar('train/' + key, update[key], step)
            for key in ['new_windows_seen', 'buffer_windows', 'record_tick']:
                writer.add_scalar('progress/' + key, update[key], step)
            writer.add_scalar('runtime/update_seconds', duration, step)
            writer.add_scalar('optimizer/learning_rate', optimizer.param_groups[0]['lr'], step)
            log(update)
            if step % args.eval_every == 0 or step == args.max_updates:
                before = time.monotonic()
                metric = validation()
                stale = stale + 1 if validation_regressed(metric, baseline, args.regression_limit) else 0
                improved = (metric['top1_ADE_m'] < best_metric['top1_ADE_m'] - .005
                            and metric['top1_FDE_m'] <= baseline['top1_FDE_m'] * 1.01)
                if improved:
                    best_metric = metric; best_step = step
                    atomic_torch(args.output / 'best.pt', state())
                    save_json(args.output / 'best-selection.json', {'online_step': step, 'metrics': metric})
                log({'phase': 'validation_complete', 'validation_subset': metric,
                     'best_online_step': best_step, 'regression_count': stale})
                paused_seconds += time.monotonic() - before
                if stale >= args.regression_patience:
                    reason = 'validation_regression'; break
            if step == 1 or step % args.checkpoint_every == 0:
                before = time.monotonic()
                atomic_torch(args.output / 'last.pt', state()); writer.flush()
                paused_seconds += time.monotonic() - before
            if stop[0] or (args.stop_after and step - start_step >= args.stop_after):
                reason = 'checkpointed_stop'; break
        atomic_torch(args.output / 'last.pt', state()); writer.flush()
        result = {'status': 'paused' if reason == 'checkpointed_stop' else 'completed',
                  'stop_reason': reason, 'online_step': step, 'global_step': settings['base_step'] + step,
                  'new_windows_seen': cursor, 'scenes_seen': len({x['scene'] for x in plan[:cursor]}),
                  'best_online_step': best_step, 'baseline': baseline, 'best_metric': best_metric,
                  'scope': 'recorded-stream online-update pilot; prior offline exposure; no full-validation claim',
                  'runtime': runtime, 'finished_at': datetime.now(timezone.utc).isoformat()}
        save_json(args.output / ('paused.json' if reason == 'checkpointed_stop' else 'summary.json'), result)
        log({'phase': result['status'], 'stop_reason': reason, 'best_online_step': best_step,
             'new_windows_seen': cursor})
    except Exception as error:
        save_json(args.output / 'failure.json', {'at': datetime.now(timezone.utc).isoformat(),
                  'online_step': step, 'error': repr(error), 'last_complete_checkpoint_preserved': True})
        raise
    finally:
        writer.close()


if __name__ == '__main__':
    main()
