"""Read-only evidence checks. Run after the complete replay; no model selection."""
import argparse,json,math
from collections import defaultdict
from pathlib import Path
from statistics import mean
import torch
import numpy as np
from V3.common import read,sha,digest,save,ROOT
from V3.evaluate import JOINT
from .paths import RUN,BASE,ARMS
from .gate import LIMIT,CKPT,restore
from .vehicle_score import EXAMPLE
from .vehicle_labels import region

def checked(path,v,check):
    if path.exists() or check:
        assert read(path)==json.loads(json.dumps(v,allow_nan=False)),path
    else:save(path,v)

def training():
    z=torch.load(RUN/'fit/adapter.pt',weights_only=True,map_location='cpu')
    cfg=z['config']
    assert z['step']==len(z['history'])==50 and z['epoch']==1
    assert cfg==read(RUN/'fit/config.json') and read(RUN/'fit/steps.json')==z['history']
    assert cfg['weights_sha256']==sha(BASE/'fit/portable.pt')
    assert all(sha(Path(__file__).parent/k)==v for k,v in cfg['files'].items())
    assert all(sha(RUN/k)==v for k,v in cfg['inputs'].items())
    assert cfg['parameters']==sum(p.numel() for p in z['model'].values())==49248
    assert set(cfg['updated'])=={'control_adapter.rank.'+k for k in z['model']}
    assert all(int(r['step'])==50 for r in z['optimizer']['state'].values())
    samples={r['key']:r for r in read(RUN/'data/index.json')}
    assert len(samples)==32
    record=read(RUN/'data/requests.json')
    for i,(s,(k,flip)) in enumerate(zip(z['history'],cfg['order'],strict=True),1):
        assert s['step']==i and s['key']==k and s['flip']==flip and s['split']=='train'
        assert (not flip or samples[k]['angle_deg']< -13.61) and s['truth']==samples[k]['target_sha256']
        assert np.isfinite(s['loss']) and abs(sum(w*s[n] for n,w in cfg['weights'].items())-s['loss'])<1e-6
        assert s['history_sha']==sha(RUN/'history'/(k+'.npz'))
        assert all(np.all(np.asarray(record[k][name])<=np.array(record[k]['times_s'])) for name in ('steer_time_s','speed_time_s'))
        with np.load(RUN/'vehicles'/(k+'.npz')) as a:assert int(a['mask'].sum())==s['vehicle_pixels']
    assert len(set(k for k,b in cfg['order'] if not b))==32
    learned=torch.load(CKPT,map_location='cpu',weights_only=True)
    assert learned['config']['camera_sha']==sha(RUN/'fit/adapter.pt') and learned['epoch']==120
    assert all(sha(RUN/'fit/latents'/k)==v for k,v in learned['config']['source_files'].items())
    assert len(learned['config']['source_files'])==50
    restore('cpu')
    return dict(steps=50,nonzero_gradient=sum(s['grad_norm']>0 for s in z['history']),
                fit=read(RUN/'fit/summary.json'),readout=read(RUN/'readout/summary.json')['objective'])

def group_dict(rows,metric):
    data=defaultdict(list)
    for w in rows:
        y=metric(w)
        if y is not None:data[w['route']].append(y)
    return {r:mean(a) for r,a in data.items()}

def trip(rows,metric):
    scores=group_dict(rows,metric)
    return mean(scores.values()) if scores else None

def delta(rows,fn,arm):
    a=group_dict(rows,lambda w:fn(w,arm))
    b=group_dict(rows,lambda w:fn(w,'sensor'))
    assert a.keys()==b.keys()
    if not a:return None
    d=np.array([a[r]-b[r] for r in a])
    boot=np.random.default_rng(17).choice(d,(10000,len(d)),replace=True).mean(1)
    return dict(routes=len(a),lower=int((d<0).sum()),mean=float(d.mean()),lo_hi=np.percentile(boot,[2.5,97.5]).tolist())

def edge(w,a):
    m=w['outside']['mean']
    return None if m is None else m[a]['mae']
def perception(w,a):return w['images'][a]['mean']['lpips']
def angle(w,a):return w['stats'][a]['tracking_mae_deg']

def summarize(rows,arms,cars,actual,scope):
    common=[w for w in rows if all(w['stats'][k] is not None for k in ['real',*arms])]
    frames=[f for w in rows for f in w['outside']['frames'] if f['pixels']]
    n=sum(f['pixels'] for f in frames)
    res=dict(n=len(rows),routes=len({w['route'] for w in rows}),matched=len(common),
             match_routes=len({w['route'] for w in common}),outside_pixels=n,keys=[w['key'] for w in rows],
             excluded=[w['key'] for w in rows if w['key'] not in {c['key'] for c in common}],
             driver_yaw=trip(rows,lambda w:mean(actual[w['key']]['driving']['V3']['camera_yaw_errors_deg'])),
             driver_yaw_last=trip(rows,lambda w:actual[w['key']]['driving']['V3']['camera_yaw_errors_deg'][-1]),arms={})
    for a in arms:
        aff=dict(mae=trip(rows,lambda w:w['images'][a]['mean']['mae']),ssim=trip(rows,lambda w:w['images'][a]['mean']['ssim']),
                 lpips=trip(rows,lambda w:perception(w,a)),end_lpips=trip(rows,lambda w:w['images'][a]['frames'][-1]['lpips']),
                 outside=trip(rows,lambda w:edge(w,a)),angle=trip(common,lambda w:angle(w,a)),
                 pooled_outside=sum(f['metrics'][a]['mae']*f['pixels'] for f in frames)/n if n else None,
                 matched=sum(w['stats'][a] is not None for w in rows),
                 duration=np.percentile([w['seconds'][a] for w in rows],[50,95]).tolist(),
                 within=sum(w['seconds'][a]<=.8 for w in rows))
        if a in cars:
            v=cars[a]['groups'][scope]
            aff.update(car_recall=v['route_mean']['recall']['mean'],car_mae=v['route_mean']['mae']['mean'],
                car_count=v['pooled']['real'],matches=v['pooled']['matched'],false_or_shifted=v['pooled']['extra'],
                car_valid_routes=v['route_mean']['recall']['routes'],car_valid_windows=v['with_real_windows'])
        if a!='sensor':
            aff.update(intervals=dict(lpips=delta(rows,perception,a),outside=delta(rows,edge,a),angle=delta(common,angle,a)))
        res['arms'][a]=aff
    return res

def independent(data,cars,ref):
    results=[]
    for w in data['windows']:
        k=w['key']
        assert ref[k]['raw_frame_indices']==[w['cutoff']+2*i for i in range(9)]
        truth=np.load(JOINT/'truth'/(k+'.npy'))
        assert digest(truth)==w['truth_sha256']
        base=read(BASE/'sensor'/k/'driver.json')
        for arm in [*ARMS,'guard']:
            root=RUN/arm/k
            d=read(root/'driver.json')
            assert all(d[name]==base[name] for name in ('trajectories','scores','selected','heading','joint','camera','checkpoint_sha256'))
            rgb=np.load(root/'rgb.npy')
            assert digest(rgb)==read(root/'result.json')['rgb_sha256']
            err=np.subtract(rgb[1:],truth[1:],dtype=np.float64)
            psnr=20*np.log10(255/np.sqrt(np.mean(err**2,axis=(1,2,3))))
            old=np.array([f['psnr_db'] for f in w['images'][arm]['frames']])
            assert abs(psnr-old).max()<.0001
            with np.load(root/'masks.npz') as f:outside=f['outside']
            for i,fr in enumerate(w['outside']['frames']):
                if fr['pixels']:
                    assert abs(abs(err[i][outside[i]]).mean()-fr['metrics'][arm]['mae'])<1e-6
            if w['stats'][arm] is not None:
                deg=np.cumsum([a['deg'] for a in w['flow'][arm]['steps']])
                assert abs(abs(deg-w['request_deg']).mean()-angle(w,arm))<1e-6
            results.append(dict(key=k,arm=arm,max_psnr_diff=float(abs(psnr-old).max())))
    return dict(matches=len(results),frames=len(results)*8,max_psnr_diff=max(w['max_psnr_diff'] for w in results))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    opt=p.parse_args()
    cars={k:read(RUN/'vehicles'/(k+'-scores.json')) for k in ('sensor',*ARMS,'guard')}
    arms=['aligned',*cars]
    master=read(RUN/'guard/metrics.json')
    orig={r['key']:r for r in read(ROOT/'runs/v3-flashrender-20261213/replay/scores.json')['windows']}
    result=dict(training=training(),independent=independent(master,cars,orig),groups={},acceptance={})
    assert len(master['windows'])==47
    for name,scope in cars['sensor']['groups'].items():
        seq=[w for w in master['windows'] if w['key'] in scope['keys']]
        result['groups'][name]=summarize(seq,arms,cars,orig,name)
    right=result['groups']['large_right']['arms']
    for k in (*ARMS,'guard'):
        s=read(RUN/k/'metrics.json')['groups']['curves']['comparisons']['sensor']
        b=dict(gates=s['checks'],lost=s['lost_keys'],recovered=s['recovered_keys'],
             matched=s['valid_windows'],right_color=right[k]['car_mae']<right['sensor']['car_mae'],
             right_match=right[k]['car_recall']>=right['sensor']['car_recall'],example=cars[k]['example_success'])
        b['passed']=bool(b['gates']['passed'] and b['right_color'] and b['right_match'] and b['example'])
        result['acceptance'][k]=b
    checked(RUN/'summary.json',result,opt.check)
    print(result['independent'],{k:v['passed'] for k,v in result['acceptance'].items()})
if __name__=='__main__':main()
