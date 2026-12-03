"""Generate results only from completed, independently checked experiments."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.navdp_intern_data import save_json


def paired(left,right):
    with np.load(left/'predictions.npz') as a,np.load(right/'predictions.npz') as b:
        if not np.array_equal(a['tokens'],b['tokens']):raise ValueError('Paired windows differ')
        np.testing.assert_array_equal(a['target'],b['target'])
    with np.load(left/'per-window-errors.npz') as a,np.load(right/'per-window-errors.npz') as b:
        if not np.array_equal(a['groups'],b['groups']):raise ValueError('Group identities differ')
        delta=b['ade_m']-a['ade_m'];groups=a['groups'];unique=np.unique(groups)
        sums=np.array([delta[groups==g].sum() for g in unique]);counts=np.array([(groups==g).sum() for g in unique])
        draw=np.random.default_rng(17).integers(0,len(unique),(2000,len(unique)))
        estimates=sums[draw].sum(1)/counts[draw].sum(1)
        interval=np.quantile(estimates,[.025,.975]).tolist()
        return {'right_minus_left_ADE_m':float(delta.mean()),'cluster_bootstrap_95pct_m':interval,
                'groups':len(unique),'windows':len(delta),'lower_is_better':True,
                'interpretation':'right improves within this validation comparison' if interval[1]<0 else
                    'right worsens within this validation comparison' if interval[0]>0 else 'direction uncertain'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);args=p.parse_args();run=args.run
    names=['road-regression-verified','road-navdp-verified','intern-reference-verified','intern-matched-verified','intern-full-verified']
    summaries={name:json.loads((run/name/'summary.json').read_text()) for name in names}
    road=paired(run/names[0],run/names[1]);intern=paired(run/names[2],run/names[3])
    if summaries[names[0]]['global_step']!=summaries[names[1]]['global_step']:
        raise ValueError('Road training update budget differs')
    if summaries[names[2]]['global_step']!=summaries[names[3]]['global_step']:
        raise ValueError('Intern matched training update budget differs')
    results={'experiments':summaries,'road_paired':road,'intern_paired':intern,
        'fine_tuning':'not performed; frozen UVE; decide from these validation results',
        'limits':['No untouched independent test set','Single-front road branch; six-view visual windows remain unavailable',
                  'No collision labels or driving safety claim','One training seed; intervals sample scenes/routes, not training-seed variability']}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    fonts=[Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'),run/'NotoSansCJK-Regular.ttc']
    for font in fonts:
        if font.exists():
            font_manager.fontManager.addfont(str(font));plt.rcParams['font.family']='Noto Sans CJK JP';break
    plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(1,2,figsize=(12,4),dpi=150)
    for axis,dirs,title in [(axes[0],names[:2],'道路：同为 5 轮训练'),(axes[1],names[2:4],'室内：同为 2,000 次更新')]:
        labels=['回归模型','NavDP'] if axis is axes[0] else ['原 RGB 特征','Depth Pro 2']
        vals=[summaries[d]['metrics']['top1_ADE_m'] for d in dirs]
        axis.bar(labels,vals,color=['#8a98a6','#197d99']);axis.set_ylabel('首选轨迹 ADE（米）');axis.set_title(title)
        for i,v in enumerate(vals):axis.text(i,v,f'{v:.4f}',ha='center',va='bottom')
        axis.set_ylim(0,max(vals)*1.2)
    fig.text(.04,.01,'来源：各 verified/summary.json。两个面板的任务和预测范围不同，不能跨面板比较数值。',fontsize=9)
    fig.tight_layout(rect=(0,.06,1,1));fig.savefig(run/'paired-results.png');plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,7),dpi=150)
    for row,(directory,label) in enumerate([('road-navdp','道路 NavDP'),('intern-navdp','室内 NavDP')]):
        rows=[json.loads(line) for line in (run/directory/'metrics.jsonl').read_text().splitlines()]
        rows=[r for r in rows if r.get('phase')=='epoch_complete']
        axes[row,0].plot([r['global_step'] for r in rows],[r['train_loss_for_this_session'] for r in rows],'o-',label=label)
        axes[row,1].plot([r['global_step'] for r in rows],[r['validation_subset']['top1_ADE_m'] for r in rows],'o-',label=label)
        axes[row,0].set_ylabel('训练损失（无物理单位）');axes[row,1].set_ylabel('验证 ADE（米）')
    for ax in axes.flat:ax.set_xlabel('累计更新次数（步）');ax.legend();ax.grid(alpha=.2)
    fig.text(.04,.01,'来源：训练 metrics.jsonl。只看各任务自身趋势；不同任务的损失和误差不可直接排名。',fontsize=9)
    fig.tight_layout(rect=(0,.06,1,1));fig.savefig(run/'learning-curves.png');plt.close(fig)
    examples=[]
    for name in ['road-navdp-verified','intern-full-verified']:
        with np.load(run/name/'predictions.npz') as data,np.load(run/name/'per-window-errors.npz') as errors:
            order=np.argsort(errors['ade_m']);chosen=[order[len(order)//2],order[int((len(order)-1)*.95)],order[-1]]
            fig,axes=plt.subplots(1,3,figsize=(12,4),dpi=150)
            for ax,index,label in zip(axes,chosen,['中位误差','95% 分位误差','最大误差']):
                top=data['scores'][index].argmax();paths=data['predictions'][index];target=data['target'][index]
                for k,path in enumerate(paths):ax.plot(path[:,1],path[:,0],color='#197d99' if k==top else '#b8c4ca',lw=2 if k==top else 1)
                ax.plot(target[:,1],target[:,0],color='#c65c34',lw=2,label='真实轨迹');ax.scatter([0],[0],c='black',s=15)
                ax.set_title(f'{label}：{errors["ade_m"][index]:.3f} 米');ax.set_xlabel('向左 y（米）');ax.set_ylabel('向前 x（米）');ax.axis('equal')
                examples.append({'experiment':name,'rule':label,'token':str(data['tokens'][index]),'ADE_m':float(errors['ade_m'][index]),
                    'oracle_ADE_m':float(np.linalg.norm(paths-target[None],axis=-1).mean(-1).min())})
            fig.text(.04,.01,'蓝色为模型首选，灰色为其他候选，橙色为标签。按误差排序选取，不人工挑选成功案例。',fontsize=9)
            fig.tight_layout(rect=(0,.06,1,1));fig.savefig(run/f'{name}-examples.png');plt.close(fig)
    save_json(run/'example-selection.json',examples)
    rows='\n'.join(f"|{n}|{s['windows']:,}|{s['metrics']['top1_ADE_m']:.4f}|{s['metrics']['top1_FDE_m']:.4f}|" for n,s in summaries.items())
    report=f'''# Depth Pro 2 UVE 与 NavDP 实验结果

全部计划实验及独立指标复算已完成。Depth Pro 2 是实际的冻结视觉编码器。
道路配对差值（NavDP − 回归模型）：{road['right_minus_left_ADE_m']:.4f} 米，按路线抽样的 95% 区间为 {road['cluster_bootstrap_95pct_m']} 米。
室内配对差值（Depth Pro 2 − 原特征）：{intern['right_minus_left_ADE_m']:.4f} 米，按场景抽样的 95% 区间为 {intern['cluster_bootstrap_95pct_m']} 米。
负差值表示右侧模型误差更小。区间跨零时，当前证据不能确认改进方向。

|实验|验证窗口|首选 ADE（米）|首选 FDE（米）|
|---|---:|---:|---:|
{rows}

![配对结果](paired-results.png)
关注同一个面板内的变化。道路预测 0.5–4 秒；室内预测 24 个记录动作步。

![训练曲线](learning-curves.png)
关注各自验证误差是否随着训练改善。训练损失下降不等于未见场景能力提高。

![道路案例](road-navdp-verified-examples.png)
按中位、95% 分位和最大误差选取，关注首选与其他候选的差距。

![室内案例](intern-full-verified-examples.png)
标签和候选都没有障碍物安全监督，轨迹匹配误差不能证明避障能力。

准确命令见 pipeline-status.json；结构、依赖、设备、恢复起点见各 run-start-*.json；独立复算与检查点哈希见各 verified/summary.json。
原始预测、样本标识和逐窗口误差保留在各 verified 目录。模型、优化器、学习率和随机状态保留在各 last.pt。
来源与方法差异见 STATUS.md；数据版本、排除原因、场景划分见 data/manifest.json 和既有 comma 数据清单。

本次未进行 UVE 正式微调、深度监督训练或二维场景显示训练。现有六相机真实窗口不足，未进行六相机能力验证。
验证集用于选模型，不是独立测试集。仅一个训练随机种子；区间反映路线或场景抽样变化，不反映训练随机性。
室内与道路实验不能直接合并评分。这些结果不证明 Tesla FSD 能力等价或道路安全。
'''
    (run/'REPORT.md').write_text(report)
    save_json(run/'results.json',results)


if __name__=='__main__':main()
