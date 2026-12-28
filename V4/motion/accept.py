"""Fixed decision rule. Do not conflate the B motion gate with real-time readiness."""
import argparse
import json
from pathlib import Path
import numpy as np
from V4.motion.metrics import RUN, A, read, write, sha, ROOT


def check(arm):
    folder=RUN/arm
    scored=read(folder/'score.json')
    comparison=read(folder/'compare.json')
    index=read(folder/'index.json')
    assert len(comparison['windows'])==47
    for f,h in comparison['sources'].items():
        assert sha(ROOT/f)==h,f
    for f,h in index['code41'].items():
        assert sha(ROOT/f)==h,f
    modes={}
    identical=[]
    for row in comparison['windows']:
        k=row['key']
        meta=read(folder/k/'result.json')
        assert meta['code41']==index['code41'] and sha(folder/k/'result.json')==index['records'][k]
        receipt=meta['intervention']
        if receipt.get('looked'):
            path=RUN/'observations'/(k+'.json')
            obs=read(path)
            assert sha(path)==receipt['observation_sha256']
            assert obs['ids']==meta['history'][-4:] and obs['ids'][-1]==meta['cutoff']
            assert receipt['lk_seconds']==obs['seconds'] and receipt['cpu_seconds']>=obs['seconds']
        if receipt.get('motion'):
            modes[k]=receipt.get('mode','residual')
        old=read(A/'soft'/k/'result.json')
        if meta['rgb_sha256']==old['rgb_sha256']:
            identical.append(k)
        else:
            assert k in modes
    groups=comparison['groups']
    x=groups['all']['trial']
    ref=groups['all']['soft']
    extra=groups['all']['surface']
    right=groups['large_right']['trial']
    series=[]
    w=next(row for row in scored['windows'] if row['key']=='curve-15')
    for boxes,t in zip(w['truth_boxes'],w['transitions'],strict=True):
        inds=[i for i,b in enumerate(boxes) if b['xyxy'][0]<3 and b['xyxy'][2]>40]
        assert len(inds)==1
        res=t['boxes'][inds[0]]['rgb']
        series.append(dict(status=res['status'],iou=res['best_iou']))
    gates=dict(curve14=groups['curve-14']['trial']['end']['matched']>=3,
               curve15=groups['curve-15']['trial']['end']['matched']>=6,
               left_car=all(v['status']=='matched' for v in series),
               end=x['end']['matched']>max(ref['end']['matched'],extra['end']['matched']),
               late=x['late']['matched']>max(ref['late']['matched'],extra['late']['matched']),
               strict=x['end']['strict']>=ref['end']['strict'],
               unmatched=x['end']['extra']<=ref['end']['extra'],
               right=right['end']['matched']>=8 and right['late']['matched']>=35,
               ssim=x['images']['ssim']>=ref['images']['ssim'],
               lpips=x['images']['lpips']<=ref['images']['lpips'],
               tracking=x['angle']['valid_windows']>=46 and
                        x['angle']['tracking_mae_deg']<=ref['angle']['tracking_mae_deg'],
               frozen=all(comparison['verified'].values()),
               median=x['latency_s']['total']['median']<=1.05*ref['latency_s']['total']['median'],
               p95=x['latency_s']['total']['p95']<=1.05*ref['latency_s']['total']['p95'])
    legacy=dict(ssim=x['images']['ssim']>=.8,lpips=x['images']['lpips']<=.15,
                end=x['end']['recall']>=.50,late=x['late']['recall']>=.55,
                median=x['latency_s']['total']['median']<=.8,all_on_time=x['latency_s']['within_08s']==47)
    return dict(arm=arm,passed=all(gates.values()),motion_gate=gates,project_goals=legacy,
                changed=modes,identical=identical,left_car=series,compare_sha256=sha(folder/'compare.json'),
                policy_sha256=sha(Path(__file__)),plan_sha256=sha(Path(__file__).with_name('PLAN.md')))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm')
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    report=check(args.arm)
    write(RUN/args.arm/'decision.json',report,args.check)
    print(report['arm'],report['motion_gate'],report['changed'],report['project_goals'])
