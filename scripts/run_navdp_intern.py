"""Durable full-cache preparation -> NavDP training -> full-validation report."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.navdp_intern_data import save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    state_file = args.run/'pipeline-status.json'
    if state_file.exists() and not args.resume:
        raise FileExistsError('Pipeline already exists; use --resume')
    state = {'status': 'running', 'started_at': datetime.now(timezone.utc).isoformat(), 'stages': []}
    data = args.run/'data'
    training = args.run/'training'
    prepare = [str(ROOT/'.venvs/depth/bin/python'), '-u', 'scripts/prepare_navdp_intern.py',
               '--snapshot', str(args.snapshot), '--output', str(data)]
    train = [str(ROOT/'.venvs/navdp/bin/python'), '-u', 'scripts/train_navdp_intern.py',
             '--data', str(data), '--output', str(training), '--batch-size', '32', '--epochs', '20']
    if (training/'last.pt').exists():
        if not args.resume:
            raise FileExistsError('Training checkpoint exists; use --resume')
        train.append('--resume')
    stages = [('prepare', prepare), ('train', train)]
    manifest_file = data/'manifest.json'
    if args.resume and manifest_file.exists() and json.loads(manifest_file.read_text())['all_cached_scenes']:
        stages = stages[1:]
    if args.resume and (training/'summary.json').exists():
        if json.loads((training/'summary.json').read_text()).get('status') == 'completed':
            stages = []
    for name, command in stages:
        record = {'name': name, 'command': command, 'started_at': datetime.now(timezone.utc).isoformat()}
        state['stages'].append(record); state['phase'] = name
        save_json(state_file, state)
        with open(args.run/f'{name}.log', 'a', buffering=1) as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, cwd=ROOT)
        record.update(exit_code=result.returncode, finished_at=datetime.now(timezone.utc).isoformat())
        if result.returncode:
            state.update(status='failed', phase=name)
            save_json(state_file, state)
            raise SystemExit(result.returncode)
        save_json(state_file, state)
    summary = json.loads((training/'summary.json').read_text())
    metric = summary['full_validation']
    coverage = summary['coverage']
    report = f'''# InternData-N1 上的 NavDP 离线适配训练

状态：已完成。停止原因：{summary['stop_reason']}；最佳轮次：{summary['best_epoch']}。

实际数据：训练 {coverage['train']['windows']:,} 个窗口、{coverage['train']['scenes']} 个场景；验证 {coverage['val']['windows']:,} 个窗口、{coverage['val']['scenes']} 个场景。数据清单和排除原因见 [manifest](data/manifest.json)。

完整验证：模型首选 ADE {metric['top1_ADE_m']:.4f} 米，FDE {metric['top1_FDE_m']:.4f} 米；同窗口过去一步位移外推 ADE {metric['past_step_extrapolation_ADE_m']:.4f} 米，FDE {metric['past_step_extrapolation_FDE_m']:.4f} 米。

三候选 oracle minADE {metric['oracle_minADE_m']:.4f} 米、对应 FDE {metric['oracle_FDE_at_minADE_m']:.4f} 米；oracle minFDE {metric['oracle_minFDE_m']:.4f} 米。仅作候选覆盖诊断。

这是八帧历史 RGB + 当前深度的无目标室内导航适配，预测未来 24 个记录动作步。时间列的 30 fps 不作为物理控制频率。评分监督是示范匹配，不是原版 ESDF 安全评分；不是六相机驾驶结果。验证子集用于选择权重，完整验证不是独立测试集。

最佳权重：[best.pt](training/best.pt)。末次完整训练状态：[last.pt](training/last.pt)。预测：[full-validation-predictions.npz](training/full-validation-predictions.npz)。结构、依赖版本、设备、命令、代码与数据哈希：[summary.json](training/summary.json)。

准备命令使用项目 `.venvs/depth/bin/python scripts/prepare_navdp_intern.py`；训练命令使用 `.venvs/navdp/bin/python scripts/train_navdp_intern.py --data {data} --output {training} --batch-size 32 --epochs 20`。确切启动与恢复命令另见 [pipeline-status.json](pipeline-status.json) 和 training/run-start-*.json。

深度编码器接受轨迹损失更新；没有训练深度估计监督或二维场景显示。来源、方法差异与恢复方式见 [STATUS.md](STATUS.md)。
'''
    (args.run/'REPORT.md').write_text(report)
    state.update(status='completed', phase='completed', finished_at=datetime.now(timezone.utc).isoformat())
    save_json(state_file, state)


if __name__ == '__main__':
    main()
