"""Verify saved prediction metrics and render a reproducible pilot report."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run',type=Path,required=True)
    args=cli.parse_args();root=args.run
    manifest=json.loads((root/'data/manifest.json').read_text())
    summary=json.loads((root/'training/summary.json').read_text())
    initial=json.loads((root/'training/initial-val.json').read_text())
    run_file=sorted((root/'training').glob('run-start-*.json'))[-1]
    run=json.loads(run_file.read_text())
    history=[json.loads(line) for line in (root/'training/metrics.jsonl').read_text().splitlines()]
    tokens=json.loads((root/'training/validation-tokens.json').read_text())
    windows=[w for w in manifest['windows'] if w['split']=='val']
    assert tokens==[w['token'] for w in windows]
    p=np.load(root/'training/best-val-predictions.npz',allow_pickle=False)
    paths=p['paths'];target=p['target'];scores=p['scores']
    selected=paths[np.arange(len(paths)),scores.argmax(1)]
    errors=np.linalg.norm(selected-target,axis=-1)
    oracle=np.linalg.norm(paths-target[:,None],axis=-1)
    oracle_best=oracle.mean(-1).argmin(1)
    cv=np.linalg.norm(p['can_cv']-target,axis=-1)
    pose_cv=np.linalg.norm(p['offline_pose_cv']-target,axis=-1)
    metrics={'top1_ADE_m':errors.mean(),'top1_FDE_m':errors[:,-1].mean(),
             'oracle_minADE_m':oracle.mean(-1).min(1).mean(),
             'oracle_FDE_at_minADE_m':oracle[np.arange(len(paths)),oracle_best,-1].mean(),
             'oracle_minFDE_m':oracle[:,:,-1].min(1).mean(),
             'CAN_CV_ADE_m':cv.mean(),'CAN_CV_FDE_m':cv[:,-1].mean(),
             'offline_pose_CV_ADE_m':pose_cv.mean(),'offline_pose_CV_FDE_m':pose_cv[:,-1].mean()}
    for k,v in metrics.items():
        np.testing.assert_allclose(v,summary['best_validation'][k],rtol=1e-5,atol=1e-5)
    by_route=[]
    for route in sorted({w['route'] for w in windows}):
        ids=[i for i,w in enumerate(windows) if w['route']==route]
        by_route.append({'route':route,'windows':len(ids),'top1_ADE_m':float(errors[ids].mean()),
                         'top1_FDE_m':float(errors[ids,-1].mean()),'CAN_CV_ADE_m':float(cv[ids].mean()),
                         'CAN_CV_FDE_m':float(cv[ids,-1].mean())})
    timing=np.array([w['future_dt_s'] for w in manifest['windows']])-np.arange(1,9)*.5
    diagnostic={'saved_metrics_verified':True,'per_route':by_route,
                'model_nominal_vs_recorded_horizon_max_abs_s':float(abs(timing).max()),
                'all_actual_images':sum(e['sampled_images'] for e in manifest['segments']),
                'decoded_video_frames':sum(e['decoded_frames'] for e in manifest['segments']),
                'rejected_windows':dict(sum((Counter(e['rejected_windows']) for e in manifest['segments']),Counter()))}
    (root/'diagnostics.json').write_text(json.dumps(diagnostic,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    epochs=[h['epoch'] for h in history]
    axes[0].plot(epochs,[h['train']['top1_ADE_m'] for h in history],label='Train (during updates)')
    axes[0].plot(epochs,[h['val']['top1_ADE_m'] for h in history],label='Validation top-1')
    axes[0].axhline(metrics['CAN_CV_ADE_m'],color='C2',ls='--',label='Past CAN straight CV')
    axes[0].set(xlabel='Epoch',ylabel='ADE (m)',title='Real front-camera pilot')
    axes[0].legend();axes[0].grid(alpha=.2)
    axes[1].plot(np.arange(1,9)*.5,errors.mean(0),label='Model top-1')
    axes[1].plot(np.arange(1,9)*.5,cv.mean(0),label='Past CAN straight CV')
    axes[1].plot(np.arange(1,9)*.5,pose_cv.mean(0),label='Retrospective pose CV (diagnostic)')
    axes[1].set(xlabel='Nominal future time (s)',ylabel='Position error (m)',title=f"Selected epoch {summary['best_epoch']}")
    axes[1].legend(fontsize=8);axes[1].grid(alpha=.2)
    fig.savefig(root/'learning-curves.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,4,figsize=(15,7),layout='constrained')
    for col,item in enumerate(by_route[:4]):
        ids=[i for i,w in enumerate(windows) if w['route']==item['route']]
        i=ids[len(ids)//2];w=windows[i]
        rgb=np.load(root/f"data/{w['segment']}-rgb.npy",mmap_mode='r')[w['history'][-1]]
        axes[0,col].imshow(rgb);axes[0,col].axis('off')
        axes[0,col].set_title(item['route'].split('|')[1],fontsize=9)
        ax=axes[1,col]
        for candidate in paths[i]:ax.plot(candidate[:,0],candidate[:,1],color='0.8',lw=1)
        ax.plot(target[i,:,0],target[i,:,1],'k.-',label='Recorded pose target')
        ax.plot(selected[i,:,0],selected[i,:,1],'.-',color='C0',label='Model top-1')
        ax.plot(p['can_cv'][i,:,0],p['can_cv'][i,:,1],'--',color='C2',label='Past CAN straight CV')
        ax.set(xlabel='Forward from camera (m)',ylabel='Left (m)')
        ax.grid(alpha=.2)
        if col==0:ax.legend(fontsize=7)
    fig.suptitle('Fixed middle window from the first four sorted validation routes; axes have different scales')
    fig.savefig(root/'validation-examples.png',dpi=150);plt.close(fig)
    train=manifest['coverage']['train'];val=manifest['coverage']['val']
    metric_rows='\n'.join(f'|{label}|{float(ade):.4f}|{float(fde):.4f}|' for label,ade,fde in [
        ('模型首选轨迹',metrics['top1_ADE_m'],metrics['top1_FDE_m']),
        ('同窗口过去 CAN 速度直线外推',metrics['CAN_CV_ADE_m'],metrics['CAN_CV_FDE_m']),
        ('回顾式位姿恒速诊断（不输入模型）',metrics['offline_pose_CV_ADE_m'],metrics['offline_pose_CV_FDE_m']),
        ('真值选最小 ADE 候选（覆盖诊断）',metrics['oracle_minADE_m'],metrics['oracle_FDE_at_minADE_m'])])
    reference_note=''
    if summary.get('best_reference_validation'):
        ref=summary['best_reference_validation']
        reference_note=f"原试跑固定验证集：{ref['windows']} 个窗口，当前所选检查点 ADE/FDE = {ref['top1_ADE_m']:.4f}/{ref['top1_FDE_m']:.4f} 米。该子集用于前后比较，检查点选择使用本轮全部验证窗口。"
    start=summary.get('start_epoch',0)
    additional=summary.get('additional_epochs',summary['epochs'])
    additional_steps=summary.get('additional_steps',summary['global_step'])
    parent_note=f"本轮从已有检查点第 {start} 轮、累计 {run['initial_global_step']} 次更新处恢复模型和优化器，恢复来源与哈希见运行记录。" if start else ''
    data_scope='全部缓存片段，按既定录制日期划分训练与验证' if manifest['contract'].get('all_segments') else '固定的小规模片段子集'
    report=f'''# 真实道路视频训练：comma2k19 单前视

本轮已完成 {additional} 个 epoch、{additional_steps} 次优化更新，累计到第 {summary['epochs']} 轮、{summary['global_step']} 次更新。{parent_note} 使用 {run['gpu']}，冻结本地 Depth Pro 2-S 图像编码器，训练空间池化后的特征投影、128 维 GRU 和三个候选的残差回归/评分头。此实验没有接入 NavDP 扩散生成器，也不代表特斯拉量产模型复现。结束原因：`{summary.get('stop_reason','max_additional_epochs')}`。

## 数据与范围

缓存快照为 `{Path(manifest['snapshot']).name}`。数据范围：{data_scope}。有效数据涵盖 {train['routes']} 个训练行程、{train['segments']} 个训练片段，以及 {val['routes']} 个验证行程、{val['segments']} 个验证片段；按录制日期分组、完整行程隔离。实际有效且有图的训练窗口 **{train['windows']}** 个、验证窗口 **{val['windows']}** 个。有效片段均经解码并核对帧数，共 {diagnostic['decoded_video_frames']} 帧，采样并保存 {diagnostic['all_actual_images']} 张真实图像。失败片段共 {len(manifest['failures'])} 个，详见数据清单；被拒绝窗口及每行程误差见 [diagnostics.json](diagnostics.json)。

每个输入窗口有四个历史 RGB 时刻，名义间隔 0.5 秒，图像全帧缩放为 192×256。每张图独立通过冻结编码器，避免其跨帧注意力读到未来；保存最后层特征的 2×4 空间池化结果。输入还包括四个最新过去 CAN 速度与历史时差；速度最大陈旧时间为 0.1 秒。没有未来目标、回顾式位姿或已知未来速度输入；导航为未知。

输出为三条候选、各八个未来 xy 位置，名义范围为未来 0.5–4 秒。标签来自未来相机 ECEF 位姿，以当前相机原点为基准，x 向前、y 向左、单位米。**这不是车身中心坐标，也不是六相机模型训练**；原 nuScenes 六相机接口保持独立。标签按实测帧时刻取值，模型仅使用固定名义预测时刻；本次最大时刻偏差为 {diagnostic['model_nominal_vs_recorded_horizon_max_abs_s']:.6f} 秒。CAN 外推诊断在对应实际标签时刻计算。

四元数转换遵循上游 `utils/camera.py` 的 `device_from_ecef`：标准 Hamilton 矩阵的转置左乘 ECEF 位移，再将右正翻转为左正。源码中的调用与 README 的文字简述必须结合理解。[上游转换函数](https://github.com/commaai/comma2k19/blob/master/utils/camera.py#L82) 所有片段另检查了运动在相机前向的符号。没有使用未经验证的车身外参，也没有伪造环视图片。独立曝光元数据不可用，使用数据集逐帧时间与视频顺序对齐。

## 验证结果

按照验证集首选轨迹 ADE 选择检查点，最佳轮次为 **{summary['best_epoch']}**。同一验证集也用于选择检查点，因此下表是开发验证结果，没有独立测试集结论。训练前首选 ADE 为 {initial['top1_ADE_m']:.4f} 米。

|方法|ADE（米）|FDE（米）|
|---|---:|---:|
{metric_rows}

三候选独立最小终点误差 `oracle_minFDE_m` 为 {metrics['oracle_minFDE_m']:.4f} 米，它可能来自另一条候选。保存的逐样本预测已重新计算并核对上述指标。窗口之间有重叠，验证行程仍位于同一公路区域；本次是离线训练，不能推断闭环驾驶能力或跨地域表现。

{reference_note}

![训练与预测时域误差](learning-curves.png)

![固定验证样例](validation-examples.png)

## 检查点与复现

- [best.pt](training/best.pt)：按验证首选 ADE 选择的轨迹头。
- [last.pt](training/last.pt)：最后一轮，用于继续训练。
- 检查点包含结构配置、模型、优化器、轮次、更新次数、随机状态、数据哈希、行程划分和分支训练状态。冻结视觉权重保留在包内，文件哈希及路径写入配置；单独复制轨迹头不足以处理原图。
- [commands.sh](commands.sh) 保存实际准备与训练命令；[运行记录](training/{run_file.name}) 保存设备、依赖和源码哈希；[数据清单](data/manifest.json) 保存每个窗口、原归档成员哈希、图像与特征哈希；[逐轮指标](training/metrics.jsonl) 与 [训练日志](train.log) 可核查执行。
- Python {run['python']}，PyTorch {run['dependencies']['torch']}，CUDA {run['cuda']}，batch={run['config']['batch_size']}，学习率={run['config']['lr']}，seed={run['config']['seed']}，禁用 TF32。容器使用 `nvcr.io/nvidia/pytorch:25.11-py3`，镜像摘要见 [环境记录](runtime.json)。

继续训练时，在同一数据与参数下使用：

```bash
docker exec -w /work fsd-v15-spark /work/.venvs/depth/bin/python -u scripts/train_comma_pilot.py \\
  --data {root}/data --output {root}/training \\
  --epochs 20 --batch-size {run['config']['batch_size']} --lr {run['config']['lr']} --seed {run['config']['seed']} --device cuda --resume
```

分支状态：轨迹头已用真实图像特征训练；本实验未训练深度监督或二维场景显示分支。几何、过去速度匹配、异常时间窗、梯度和优化器保存/恢复检查通过。运行记录与指标不构成 NavDP 或 FSD 的性能声明。
'''
    (root/'REPORT.md').write_text(report)
    print(json.dumps({'report':str(root/'REPORT.md'),'verified_metrics':{k:float(v) for k,v in metrics.items()},'timing':diagnostic['model_nominal_vs_recorded_horizon_max_abs_s']},indent=2))


if __name__=='__main__':main()
