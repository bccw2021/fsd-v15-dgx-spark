"""Read existing logs/checkpoints into TensorBoard without changing training.

Scalar history comes from complete JSONL records. Weight histograms begin with
the checkpoints available when this exporter starts; old weights are not rebuilt.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import gc
import json
import math
import os
from pathlib import Path
import signal
import shlex
import time

import torch
from torch.utils.tensorboard import SummaryWriter
from torch.utils.tensorboard.summary import hparams


RUNS = {
    'navdp/DepthPro2_full': 'depthpro2-uve-20261203/intern-navdp',
    'navdp/reference_2000_steps': 'depthpro2-uve-20261203/intern-matched-reference',
    'images/regression_full': 'reality-view-20261203/full-regression',
    'images/diffusion_full': 'reality-view-20261203/full-diffusion',
    'images/temporal_full': 'reality-view-20261203/full-temporal',
}
TRAIN_TAGS = {
    'loss': 'train/loss',
    'noise_mse': 'train/noise_MSE',
    'matching_score_mse': 'train/matching_score_MSE',
    'grad_norm': 'train/gradient_norm_before_clip',
    'seconds_per_update': 'runtime/session_mean_seconds_per_update',
    'peak_allocated_GiB': 'runtime/peak_GPU_allocated_GiB',
    'epoch': 'progress/epoch',
}
METRIC_TAGS = {
    'train/loss': 0.,
    'validation_selection/top1_ADE_m': 0.,
    'validation_selection/top1_FDE_m': 0.,
    'validation_selection/mean_frame_PSNR_dB': 0.,
}


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    os.replace(temporary, path)


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def scalar_values(row):
    """Keep selection, full evaluation, and oracle diagnostics distinct."""
    values = {}
    if row.get('phase') == 'training':
        values.update((tag, row[key]) for key, tag in TRAIN_TAGS.items()
                      if finite_number(row.get(key)))
    for key in ['train_loss', 'train_loss_for_this_session']:
        if finite_number(row.get(key)):
            values['epoch/' + key] = row[key]
    for source, prefix in [('validation', 'validation_selection'),
                           ('validation_subset', 'validation_selection'),
                           ('selected_validation', 'validation_selection'),
                           ('full_validation', 'validation_full')]:
        for key, value in row.get(source, {}).items():
            if finite_number(value):
                tag = ('diagnostic_oracle/' + prefix if key.startswith('oracle_') else prefix) + '/' + key
                values[tag] = value
    return values


def complete_rows(path, offset):
    """Do not consume a final line while the trainer is still writing it."""
    with path.open('rb') as stream:
        stream.seek(offset)
        while True:
            line = stream.readline()
            if not line or not line.endswith(b'\n'):
                return
            yield stream.tell(), json.loads(line)


def run_hparams(runtime):
    config = runtime.get('settings', runtime.get('config', {}))
    command = runtime.get('command', [])
    command = shlex.split(command) if isinstance(command, str) else command
    epochs = int(command[command.index('--epochs') + 1]) if '--epochs' in command else config.get('epochs', 1)
    # Every run uses the same schema; TensorBoard picks one experiment schema.
    result = {
        'batch_size': config.get('batch_size', 32),
        'initial_learning_rate': config.get('lr', config.get('learning_rate', .0002)),
        'planned_epochs': epochs,
        'seed': config.get('seed', 17),
        'parameter_count': runtime.get('parameters', runtime.get('trainable_parameters', 0)),
        'encoder': config.get('branches', {}).get('frozen_rgb', config.get('UVE', 'unknown')),
        'scope': '2000-step control' if '--max-steps' in command else 'full valid training data',
        'model_kind': 'temporal_diffusion' if config.get('temporal') else config.get('kind', 'NavDP'),
        'sample_unit': 'trajectory windows' if 'settings' in runtime else 'image pairs',
    }
    for split, coverage in runtime.get('coverage', {}).items():
        result[f'{split}_scenes'] = coverage.get('scenes', 0)
        result[f'{split}_samples'] = coverage.get('windows', coverage.get('paired_frames', 0))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--poll-seconds', type=float, default=15)
    parser.add_argument('--histogram-seconds', type=float, default=300)
    parser.add_argument('--histogram-samples', type=int, default=8192)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if min(args.poll_seconds, args.histogram_seconds, args.histogram_samples) <= 0:
        parser.error('Intervals and sample count must be positive')
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / 'exporter.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_path = args.output / 'export-state.json'
    state = json.loads(state_path.read_text()) if state_path.exists() else {'runs': {}}
    writers = {}
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        while not stopping:
            errors = {}
            for name, relative in RUNS.items():
                folder = args.runs_root / relative
                metrics = folder / 'metrics.jsonl'
                if not metrics.is_file():
                    continue
                saved = state['runs'].setdefault(name, {'offset': 0, 'scalar_rows': 0})
                try:
                    writer = writers.get(name)
                    if writer is None:
                        writer = SummaryWriter(str(args.output / 'events' / name), flush_secs=10)
                        writers[name] = writer
                    if not saved.get('metadata_written'):
                        runtime_files = sorted(folder.glob('run-start-*.json'),
                                               key=lambda p: int(p.stem.rsplit('-', 1)[1]))
                        runtime = json.loads(runtime_files[-1].read_text()) if runtime_files else {}
                        settings = run_hparams(runtime)
                        experiment, session, _ = hparams(settings, METRIC_TAGS)
                        writer.file_writer.add_summary(experiment)
                        writer.file_writer.add_summary(session)
                        writer.add_text('configuration/超参数与来源',
                                        '```json\n' + json.dumps(runtime, ensure_ascii=False, indent=2) + '\n```')
                        writer.add_text('说明/读取范围',
                            '只读导入现有训练日志和检查点。横轴为真实 global_step。'
                            '验证选择子集与完整验证分别记录；oracle 是按真值挑选的诊断。'
                            '权重分布只从接入时保留的检查点开始，每个张量最多均匀抽取 '
                            f'{args.histogram_samples} 个元素，每 {args.histogram_seconds:g} 秒检查更新。'
                            '没有逐层梯度、激活值或早期已覆盖权重的历史。'
                            '整体梯度范数来自裁剪前的训练日志。UVE 冻结，不包含在这些训练检查点中。')
                        saved['hparams'] = settings
                        saved['metadata_written'] = True
                    stat = metrics.stat()
                    identity = [stat.st_dev, stat.st_ino]
                    if saved.get('log_identity', identity) != identity or stat.st_size < saved['offset']:
                        raise RuntimeError('Source log was replaced/truncated; preserve events and use a new export directory')
                    saved['log_identity'] = identity
                    for offset, row in complete_rows(metrics, saved['offset']):
                        step = row.get('global_step')
                        if isinstance(step, int):
                            walltime = datetime.fromisoformat(row['at']).timestamp() if row.get('at') else None
                            for tag, value in scalar_values(row).items():
                                writer.add_scalar(tag, value, step, walltime=walltime)
                            saved['last_scalar_step'] = step
                            saved['scalar_rows'] += 1
                        saved['offset'] = offset
                    checkpoint = folder / 'last.pt'
                    now = time.time()
                    if checkpoint.is_file() and now - saved.get('histogram_checked_at', 0) >= args.histogram_seconds:
                        stat = checkpoint.stat()
                        signature = [stat.st_ino, stat.st_size, stat.st_mtime_ns]
                        if signature != saved.get('checkpoint_signature'):
                            # Own trusted project checkpoint, CPU mmap; no GPU/model forward pass.
                            payload = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
                            step = int(payload['global_step'])
                            # Checkpoints are atomically replaced by training; avoid labeling a raced version.
                            after = checkpoint.stat()
                            if signature != [after.st_ino, after.st_size, after.st_mtime_ns]:
                                del payload
                                continue
                            if step > saved.get('last_histogram_step', -1):
                                tensors = 0
                                shapes = ['| 张量 | 形状 | 元素数 |', '|---|---|---:|']
                                for key, value in payload['model'].items():
                                    if not torch.is_tensor(value) or not value.is_floating_point() or not value.numel():
                                        continue
                                    stride = max(1, math.ceil(value.numel() / args.histogram_samples))
                                    sample = value.reshape(-1)[::stride].float()
                                    if not torch.isfinite(sample).all():
                                        raise FloatingPointError(f'Nonfinite checkpoint sample: {key}')
                                    writer.add_histogram('weights_sampled/' + key.replace('.', '/'),
                                                         sample, step, bins=64, walltime=stat.st_mtime)
                                    shapes.append(f'| {key} | {list(value.shape)} | {value.numel()} |')
                                    tensors += 1
                                for i, group in enumerate(payload.get('optimizer', {}).get('param_groups', [])):
                                    if finite_number(group.get('lr')):
                                        writer.add_scalar(f'optimizer/learning_rate_group_{i}', group['lr'], step, walltime=stat.st_mtime)
                                if not saved.get('shapes_written'):
                                    writer.add_text('model/检查点张量形状', '\n'.join(shapes), step)
                                    saved['shapes_written'] = True
                                saved.update(last_histogram_step=step, histogram_tensors=tensors,
                                             histogram_source=str(checkpoint), checkpoint_signature=signature)
                            del payload
                            gc.collect()
                        saved['histogram_checked_at'] = now
                    summary = folder / 'summary.json'
                    if summary.is_file() and not saved.get('session_complete'):
                        result = json.loads(summary.read_text())
                        if result.get('status') == 'completed':
                            _, _, end = hparams(saved['hparams'], METRIC_TAGS)
                            writer.file_writer.add_summary(end, int(result.get('global_step', 0)))
                            saved['session_complete'] = True
                    writer.flush()
                    saved['error'] = None
                except Exception as error:
                    errors[name] = repr(error)
                    saved['error'] = repr(error)
                    print(json.dumps({'run': name, 'error': repr(error)}), flush=True)
            state['updated_at'] = datetime.now(timezone.utc).isoformat()
            state['errors'] = errors
            atomic_json(state_path, state)
            if args.once:
                if errors:
                    raise RuntimeError(errors)
                break
            # Signals can end the service promptly; training is unaffected.
            end = time.monotonic() + args.poll_seconds
            while not stopping and time.monotonic() < end:
                time.sleep(min(1, max(0, end - time.monotonic())))
    finally:
        for writer in writers.values():
            writer.close()
        lock.close()


if __name__ == '__main__':
    main()
