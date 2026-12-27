"""Recompute recorded V4 timing and consistency evidence without starting a GPU."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

import numpy as np

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[1]
RUN = ROOT/'runs/v4-recover-20261214'
REF = RUN.parent/'v4-trace-20261214/adaptive'
STEPS = {'tr2':2, 'curve-07':4}
PARTS = ('observation_uve_drive','source','camera_clip_noise','flashrender','wan_decode')


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(ok, note):
    if not ok:
        raise ValueError(note)


def validate_times(s, ref):
    require(all(math.isfinite(t) and t>=0 for t in s.values()),'invalid seconds')
    require(s['detector_cpu']==ref['seconds']['detector_cpu'] and s['lookup_s']<=s['source']
            and abs(s['observed_pipeline']-sum(s[k] for k in PARTS))<1e-7
            and abs(s['total']-s['observed_pipeline']-s['detector_cpu'])<1e-7,'timing scope')


def audit():
    init = sorted(RUN.glob('init-*.json'))[0]
    env = read(init)
    names = ['profile','profile-ffn','linear','linear-verify','linear-paired']
    data = [RUN/(n+'.json') for n in names]
    profile,ffn,micro,verify,paired = map(read,data)
    files = [Path(__file__).resolve(),init,*data,ROOT/'V3/common.py',ROOT/'V4/trace/predict.py',
             *(CODE/p for p in ('run.sh','profile.py','check.py','bench.py','linear.py','timing.py'))]
    require(all(sha(ROOT/p)==h for p,h in env['sources'].items()),'worker sources')
    files.extend(ROOT/p for p in env['sources'])
    tasks = ['profile','check','bench','bench verify','bench paired']
    commands = [(RUN/n) for n in env['argv'][1:] if n.startswith('wait-') and (RUN/n).is_file()]
    if commands:
        commands = [f for f in commands if f.read_text().strip() in tasks][:5]
        files.extend(commands)
        require([p.read_text().strip() for p in commands]==tasks,'worker task order')
    else:
        require(env['argv'][1:]==tasks,'unexpected worker arguments')
    ref = {}
    for k,n in STEPS.items():
        meta,rgb = REF/k/'result.json',REF/k/'rgb.npy'
        files.extend((meta,rgb))
        r = ref[k] = read(meta)
        a = np.load(rgb,allow_pickle=False)
        require(r['seed']==17 and r['steps']==n and a.shape==(9,256,448,3)
                and a.dtype==np.uint8 and sha256(a.tobytes()).hexdigest()==r['rgb_sha256'],k+' reference')
    details = {}
    for filename,block,keys in [('profile.py',profile,list(STEPS)),('check.py',ffn,['tr2'])]:
        require(block['code']==sha(CODE/filename) and block['warmup']=='tr2'
                and [w['key'] for w in block['rows']]==keys,filename+' reference')
        for w in block['rows']:
            k = w['key']
            validate_times(w['observed_s'],ref[k])
            require(w['sha']==ref[k]['rgb_sha256'] and w['steps']==STEPS[k],k+' profile identity')
            t = w['timings']
            require(t['model_fn_wan_video']['calls']==STEPS[k] and
                    all(t[a]['calls']==STEPS[k]*30 for a in ('ffn','block'))
                    and all(math.isfinite(v['ms']) and v['ms']>0 for v in t.values()),k+' timers')
            require(t['ffn']['ms']<=t['block']['ms']<=t['model_fn_wan_video']['ms'],k+' nested timers')
            row = dict(steps=STEPS[k],calls=t['ffn']['calls'],forward_ms=t['model_fn_wan_video']['ms'],
                       ffn_ms=t['ffn']['ms'],ffn_fraction=t['ffn']['ms']/t['model_fn_wan_video']['ms'])
            if block is ffn:
                require(all(t[f'ffn.{i}']['calls']==60 for i in range(3))
                        and sum(t[f'ffn.{i}']['ms'] for i in range(3))<=row['ffn_ms'],'FFN stages')
                row.update(projection_ms=t['ffn.2']['ms'],projection_fraction=t['ffn.2']['ms']/row['forward_ms'])
            details[filename+'/'+k] = row

    # The extra dispatch to timing.run was added after the single-activation test.
    dispatch = '    if args:\n        from .timing import run as timed\n        return timed(model,*args)\n'
    original = (CODE/'bench.py').read_text().replace(dispatch,'')
    require(micro['script'] in (sha(CODE/'bench.py'),sha256(original.encode()).hexdigest())
            and micro['key']=='tr2' and micro['cutoff']==ref['tr2']['cutoff']
            and micro['shape']==[1,2688,8960] and micro['dtype']=='torch.bfloat16','microbenchmark')
    kernels = {}
    for q in micro['tests']:
        times = q['series']
        require(len(times)==6 and min(times)>0 and median(times)==q['ms']
                and (q['changed']==0)==q['exact']==(q['maximum']==0),'kernel '+q['name'])
        kernels[q['name']] = {f:q[f] for f in ('ms','changed','maximum','exact')}
    require(len(kernels)==9 and kernels['bias_full']['exact'],'microbenchmark coverage')
    summary,exact = {},{}
    for packet,order in [(verify,['broadcast','transpose']),
                         (paired,['broadcast','original','broadcast','broadcast','original'])]:
        require(packet['code']==sha(CODE/'timing.py') and packet['layer']==sha(CODE/'linear.py')
                and [(w['key'],w['mode']) for w in packet['rows']]==[(k,m) for k in STEPS for m in order],
                'paired order')
        for k,n in STEPS.items():
            group = [w for w in packet['rows'] if w['key']==k]
            for i,w in enumerate(group):
                require(w['warmup']==(packet is paired and i==0) and w['exact'] and w['latent']
                        and w['rgb']==ref[k]['rgb_sha256'],k+' output or warmup')
                validate_times(w['seconds'],ref[k])
                if packet is verify:
                    p = w['projections']
                    require([j for j,_,_ in p]==list(range(30))*n
                            and sum(count for _,count,_ in p)==w['differences']==0
                            and all(count==gap==0 for _,count,gap in p),k+' projection mismatch')
                    exact[k+'/'+w['mode']] = len(p)
            if packet is verify:
                continue
            output = {}
            for mode in ('original','broadcast'):
                sample = [w['seconds'] for w in group if w['mode']==mode and not w['warmup']]
                require(len(sample)==2,'paired sample size')
                output[mode] = dict(within_08=sum(s['total']<.8 for s in sample))
                for field in ('flashrender','total'):
                    v = [s[field] for s in sample]
                    output[mode][field] = dict(raw_s=v,median_s=median(v),p95_s=float(np.percentile(v,95)))
            for field in ('flashrender','total'):
                a,b = [output[m][field]['median_s'] for m in ('original','broadcast')]
                output[field+'_saving'] = dict(seconds=a-b,fraction=(a-b)/a)
            summary[k] = dict(cutoff=ref[k]['cutoff'],route=ref[k]['route'],steps=n,
                              warmup_s=group[0]['seconds']['total'],**output)
    return dict(environment={k:env[k] for k in ('device','python','torch','cuda','init_seconds')},
                profile=details,kernels=kernels,projections_checked=exact,
                paired=summary,verified_forecasts=len(verify['rows'])+len(paired['rows']),
                sha256={str(f.relative_to(ROOT)):sha(f) for f in files})


def markdown(d):
    env,p = d['environment'],d['profile']
    a,b,f = p['profile.py/tr2'],p['profile.py/curve-07'],p['check.py/tr2']
    kernels = d['kernels']
    faster = sum(w['total_saving']['seconds']>0 for w in d['paired'].values())
    ontime = sum(w['broadcast']['within_08'] for w in d['paired'].values())
    lines = []
    for name,w in d['paired'].items():
        cell = [f"{name}，原帧 {w['cutoff']}，{w['steps']} 步"]
        for field in ('flashrender','total'):
            cell += [f"{w[m][field]['median_s']:.3f}" for m in ('original','broadcast')]
            cell += [f"{w[field+'_saving']['fraction']:.1%}"]
        lines.append('| '+' | '.join(cell)+' |')
    return f"""# V4 自适应版的速度复核

**整链提速 {faster}/2 窗。优化版在 0.8 秒内完成 {ontime}/4 次。** 这里只改变 FlashRender 内的一步矩阵计算。车辆运动策略保持不变。

| 窗口 | FlashRender 原版 | 优化 | 节省 | 整链原版 | 优化 | 节省 |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(lines)}

[同进程记录](linear-paired.json)以秒为单位。每窗先预热优化版一次，整链分别为 {d['paired']['tr2']['warmup_s']:.3f}、{d['paired']['curve-07']['warmup_s']:.3f} 秒。随后依次运行原版、优化、优化、原版。每格为两次的中位数。样本太少，不能估计长期波动。[明细](speed.json)保留原始时长和样本 P95。

整链包含历史编码、驾驶、草稿、渲染和 Wan 解码，并加上已记录的检测关联时间。首次加载 {env['init_seconds']:.2f} 秒另计。未计评分、网络和显示。背景负载可能影响差值。

## 哪一步变快

[原始计时](profile.json)显示，前馈网络负责变换每个位置的特征。它占两窗生成器前向时间的 {a['ffn_fraction']:.1%} 和 {b['ffn_fraction']:.1%}。[另跑一次 tr2](profile-ffn.json)，其中末层投影共调用 {f['calls']} 次，用了 {f['projection_ms']:.1f} 毫秒，占前向的 {f['projection_fraction']:.1%}。这些 GPU 计时有嵌套，不能相加。

[单层实测](linear.json)取 tr2 第 9 块第一次调用的真实输入。每种写法测 6 组，每组 4 次。把偏置扩展成多行共享的视图后，单次时间的组中位数从 {kernels['linear']['ms']:.3f} 降至 {kernels['bias_full']['ms']:.3f} 毫秒。拆开矩阵乘法和偏置加法的 mm 写法改变了 {kernels['mm']['changed']:,} 个值，未采用。

[逐层核对](linear-verify.json)中，广播和转置两种写法共检查 {sum(d['projections_checked'].values())} 次投影。记录的差异数和最大绝对差均为零。验证和交替计时共 {d['verified_forecasts']} 次回放。RGB 摘要均与原始无损文件一致。压缩特征一致仅能核对运行时标志。未保存每次中间张量。不能推断其他输入或设备上都逐值相等。

## 复查

使用 {env['device']}、Python {env['python']}、PyTorch {env['torch']}、CUDA {env['cuda']}。两窗来自 comma2k19，种子 17。首次单层测试后 bench.py 增加三行任务分派，去掉这三行即可核对原摘要。

在项目根目录只读复核。

```bash
python3 -B -m V4.recover.speed_review --check
```

仅在本轮输出目录为空的副本中重新计时。需要原权重、原回放和本机容器镜像。

```bash
bash V4/recover/run.sh profile check bench 'bench verify' 'bench paired'
python3 -B -m V4.recover.speed_review
```
"""


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check',action='store_true')
    args = cli.parse_args()
    data = audit()
    for name,body in [('speed.json',json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+'\n'),
                      ('speed.md',markdown(data))]:
        path = RUN/name
        if args.check or path.exists():
            require(path.read_text()==body,'evidence drift '+name)
        else:
            with path.open('x') as out:
                out.write(body)
    print('verified projections',sum(data['projections_checked'].values()),'forecasts',data['verified_forecasts'])
