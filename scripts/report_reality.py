"""Publish measured curves and preselected failure cases, without invented scores."""
import argparse
from datetime import datetime,timezone
import html
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.navdp_intern_data import save_json
from scripts.reality_data import RealityPairs


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--smoke',action='store_true');args=p.parse_args()
    run=args.run;tag='smoke' if args.smoke else 'full';output=run/f'report-{tag}';output.mkdir(parents=True,exist_ok=True)
    font=ROOT/'runs/depthpro2-uve-20261203/NotoSansCJK-Regular.ttc'
    if font.exists():fontManager.addfont(str(font));plt.rcParams['font.family']=FontProperties(fname=font).get_name()
    plt.rcParams['axes.unicode_minus']=False
    labels={'regression':'普通解码器','diffusion':'单帧扩散','temporal':'时间条件扩散'}
    results={k:json.loads((run/f'eval-{tag}-{k}'/'summary.json').read_text()) for k in labels}
    data=RealityPairs(run/f'{tag}-data','val');ablation={}
    for key in ['none','zero_uve','shuffle_uve','no_geometry','no_history']:
        path=run/f'ablation-{tag}-{key}'/'summary.json'
        if path.exists():ablation[key]=json.loads(path.read_text())
    if args.smoke:ablation['none']=results['temporal']
    fig,axes=plt.subplots(1,2,figsize=(12,4.3),layout='constrained')
    training={}
    for kind,label in labels.items():
        lines=[json.loads(s) for s in (run/f'{tag}-{kind}'/'metrics.jsonl').read_text().splitlines()]
        training[kind]=json.loads((run/f'{tag}-{kind}'/'summary.json').read_text())
        losses=[x for x in lines if x.get('phase')=='training'];vals=[x for x in lines if 'validation' in x]
        axes[0].plot([x['global_step'] for x in losses],[x['loss'] for x in losses],label=label,alpha=.8)
        axes[1].plot([x['global_step'] for x in vals],[x['validation']['mean_frame_PSNR_dB'] for x in vals],'o-',label=label)
    axes[0].set(xlabel='本阶段优化步数',ylabel='训练均方误差（无量纲）',title='实际训练记录')
    axes[1].set(xlabel='本阶段优化步数',ylabel='验证 PSNR（dB）',title='固定验证子集；用于选择检查点')
    for ax in axes:ax.grid(alpha=.2);ax.legend()
    fig.savefig(output/'curves.png',dpi=140);plt.close(fig)
    ev=run/f'eval-{tag}-temporal';per=np.load(ev/'per-frame-metrics.npz');order=np.argsort(per['values'][:,1])
    for kind in labels:
        other=np.load(run/f'eval-{tag}-{kind}'/'per-frame-metrics.npz')
        if not np.array_equal(other['tokens'],per['tokens']):raise ValueError('Comparison samples differ')
    chosen=[int(order[len(order)//2]),int(order[int(.05*(len(order)-1))]),int(order[0])]
    chosen_names=['中位案例','较差案例：第 5 百分位','最低 PSNR 案例']
    pred={k:np.load(run/f'eval-{tag}-{k}'/'predictions.npy',mmap_mode='r') for k in labels}
    truth=np.load(ev/'targets.npy',mmap_mode='r');fig,axes=plt.subplots(3,6,figsize=(13.2,6.9),layout='constrained')
    cases=[]
    for row,(j,name) in enumerate(zip(chosen,chosen_names)):
        sample=data[int(per['indices'][j])]
        images=[sample['source'].numpy(),truth[j],sample['geometry_rgb'].numpy(),pred['regression'][j],pred['diffusion'][j],pred['temporal'][j]]
        cases.append({'selection':name,'token':str(per['tokens'][j]),'PSNR_dB':float(per['values'][j,1]),'dataset_index':int(per['indices'][j])})
        for col,(image,label) in enumerate(zip(images,['源画面','目标参考','几何投影',*labels.values()])):
            axes[row,col].imshow(image,interpolation='nearest');axes[row,col].set_xticks([]);axes[row,col].set_yticks([])
            if row==0:axes[row,col].set_title(label)
            if col==0:axes[row,col].set_ylabel(name)
    fig.suptitle(f'按时间条件扩散的 PSNR 选例；原始尺寸 64×48 像素；{len(data)} 个验证配对')
    fig.savefig(output/'cases.png',dpi=140);plt.close(fig);save_json(output/'cases.json',cases)
    geom=results['diffusion']['geometry_baseline']
    table=''
    for label,metric in [('几何重投影',geom)]+[(labels[k],v['metrics']) for k,v in results.items()]:
        table+=f"<tr><td>{label}</td><td>{metric['PSNR_dB']:.3f}</td><td>{metric['SSIM_7x7']:.3f}</td><td>{metric['observed_PSNR_dB']:.3f}</td></tr>"
    ablation_rows=''.join(f"<tr><td>{html.escape(k)}</td><td>{v['metrics']['PSNR_dB']:.3f}</td><td>{v['pairs']}</td></tr>" for k,v in ablation.items())
    replay=run/f'replay-{tag}';replay_summary=json.loads((replay/'summary.json').read_text()) if (replay/'summary.json').exists() else None
    profile=run/f'profile-{tag}'/'summary.json';profile_summary=json.loads(profile.read_text()) if profile.exists() else None
    result={'measured_at':datetime.now(timezone.utc).isoformat(),'stage':tag,'data_coverage':data.manifest['coverage'],
        'results':results,'training':training,'ablations':ablation,'cases':cases,'replay':replay_summary,'profile':profile_summary}
    save_json(output/'results.json',result)
    conclusion=('已实现生成与回放。小样本验证未达到可靠画面质量。全量流程另行运行。' if args.smoke else
        '全量图像训练与配对验证已完成。结果见下表。连续回放的状态单独列出。')
    replay_link=f'<a href="../replay-{tag}/index.html">打开真实模型回放</a>' if replay_summary else '完整轨迹检查点尚未就绪，正式联合回放待完成。'
    document=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Reality View 实验报告</title>
<style>body{{font-family:system-ui,"Noto Sans CJK SC";max-width:1120px;margin:auto;padding:32px;color:#17313f;background:#f5f8fa;line-height:1.7}}h1{{font-size:28px}}table{{border-collapse:collapse;width:100%;background:white}}td,th{{border:1px solid #cbd7dd;padding:10px;text-align:left}}img{{width:100%;background:white;border:1px solid #dde5e9}}pre{{white-space:pre-wrap;font-size:12px;background:white;padding:16px}}.notice{{border-left:5px solid #147f72;background:#e3f0eb;padding:18px}}.diagram{{display:flex;flex-wrap:wrap;gap:12px;align-items:center;padding:20px;background:#17313f;color:white}}.box{{padding:12px;border:1px solid #77baaf;border-radius:8px}}a{{color:#086c8b}}</style>
<h1>Reality View：实现与实测</h1><p class="notice">{conclusion}</p><p>{replay_link}</p>
<div class="diagram"><div class="box">当前 RGB<br>Depth Pro 2 UVE：冻结</div>→<div class="box">同一份 8×8 视觉特征</div>→<div class="box">NavDP → 首选轨迹<br>图像扩散 → 场景画面</div>→<div class="box">离线 Reality View<br>未知区域与轨迹独立显示</div></div>
<p>图示说明：两个分支共享 UVE 特征。图像生成采用 DDPM 加噪与 DDIM 采样。几何条件使用数据记录的深度。没有新增深度监督训练。</p>
<p>本次范围是模拟室内相机之间的当前视角生成。不是任意车辆上方视角，也不是未来预测。几何标定使用上游 79° 水平视场角，并进行配对光度核查。记录动作步不能当作道路秒数。</p>
<h2>配对图像结果</h2><p>来源：本机 InternData-N1 记录。验证配对数：{len(data)}。验证场景数：{results['diffusion']['scenes']}。PSNR 衡量像素误差，单位为 dB，越高越好。SSIM 衡量局部结构相似程度，没有物理单位。</p>
<table><tr><th>方法</th><th>全画面 PSNR / dB</th><th>SSIM / 无量纲</th><th>共同观测区域 PSNR / dB</th></tr>{table}</table>
<p>几何投影的未知区域填零，因此全画面指标会受空洞影响。所有方法的观测区域指标使用同一掩码。生成纹理没有改变观测有效性。LPIPS 未测量。验证场景参与检查点选择，不是独立测试集。</p>
<h2>实际曲线与案例</h2><img src="curves.png" alt="实际训练和验证曲线"><p>图示说明：横轴是各阶段优化步数。时间条件阶段从单帧扩散初始化，另有训练预算。普通解码器与单帧扩散使用相同样本、随机种子和训练预算。不同目标的损失值不能直接比较。</p>
<img src="cases.png" alt="中位、较差和失败案例"><p>图示说明：案例按时间条件模型的验证 PSNR 排序选择。请关注几何投影中仍可辨认、生成模型中却被抹去的物体边界。图像来源、样本标识和选择规则见 cases.json。</p>
<h2>条件消融</h2><table><tr><th>条件变更</th><th>PSNR / dB</th><th>验证配对数</th></tr>{ablation_rows}</table><p>当前帧的噪声固定。历史生成使用独立随机数。zero_uve 表示移除视觉特征；shuffle_uve 表示换成其他样本特征；no_geometry 表示移除生成器的深度与有效区域通道；时间条件模型仍保留历史对齐使用的源深度；no_history 表示移除生成历史。这些是推理时诊断，不等于分别重训的因果贡献估计。</p>
<h2>证据与限制</h2><p>NumPy 独立程序复算保存图像的均方误差和 PSNR。恢复检查逐项比较模型权重。回放逐点使用模型评分最高的轨迹。未来数组修改、历史隔离和驾驶分支对照均有独立检查记录。</p><p>尚未验证：任意俯视相机、道路多相机生成、动态物体时序、长期漂移、多个训练种子、LPIPS 和 GPU 端到端显示频率。没有声称复建 Tesla 内部网络。</p>
<details><summary>范围、训练步数、运行耗时、检查点和验证记录</summary><pre>{html.escape(json.dumps(result,ensure_ascii=False,indent=2))}</pre></details></html>'''
    (output/'index.html').write_text(document)
    print(output/'index.html')


if __name__=='__main__':main()
