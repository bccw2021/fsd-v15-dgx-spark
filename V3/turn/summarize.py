"""Frozen acceptance figures plus descriptive, post-hoc checks by full trip and support area."""
import argparse
from collections import defaultdict
import numpy as np
from V3.common import read,save
from .paths import RUN
from .verify import ARMS

def grouped(rows, function):
    routes=defaultdict(list)
    for w in rows:
        x=function(w)
        if x is not None:routes[w['route']].append(x)
    return {route:float(np.mean(x)) for route,x in sorted(routes.items())}


def compare(data,a,b):
    assert set(data[a])==set(data[b])
    v=np.array([data[a][k]-data[b][k] for k in sorted(data[a])])
    if not len(v):return None
    r=np.random.default_rng(17)
    spread=r.choice(v,size=(10000,len(v)),replace=True).mean(1)
    return dict(delta=float(v.mean()),lower=int((v<0).sum()),routes=len(v),lo_hi=np.percentile(spread,[2.5,97.5]).tolist())


def describe(rows):
    if not rows:return None
    arms=[*ARMS,'I','V3','repeat']
    ok=[w for w in rows if all(w['stats'][a] is not None for a in arms) and w['flow']['real']['angles_deg'] is not None]
    out=dict(n=len(rows),n_routes=len({w['route'] for w in rows}),matched=len(ok),
             matched_routes=len({w['route'] for w in ok}),keys=[w['key'] for w in rows],
             excluded=[w['key'] for w in rows if w not in ok])
    metrics={
      'lpips':{a:grouped(rows,lambda w:w['images'][a]['mean']['lpips']) for a in arms},
      'outside':{a:grouped(rows,lambda w:w['outside']['mean'][a]['mae'] if w['outside']['mean'] else None) for a in arms},
      'tracking':{a:grouped(ok,lambda w:w['stats'][a]['tracking_mae_deg']) for a in arms},
      'new_direction':{a:grouped(rows,lambda w:w['edge_proxy']['mean'][a]['mae'] if w['edge_proxy']['mean'] else None) for a in arms},
    }
    frames=[f for w in rows for f in w['outside']['frames'] if f['pixels']]
    out['future_positions']=len(rows)*8
    out['pixels']=sum(f['pixels'] for f in frames)
    out['valid_frames']=len(frames)
    out['pooled_rgb_mae']={a:(sum(f['pixels']*f['metrics'][a]['mae'] for f in frames)/out['pixels']
                                if out['pixels'] else None) for a in arms}
    out['route_mean']={name:{a:(float(np.mean(list(v.values()))) if v else None) for a,v in table.items()} for name,table in metrics.items()}
    out['paired']={a+'-'+b:{name:compare(table,a,b) for name,table in metrics.items()}
                 for a,b in [('mask','aligned'),('search','mask'),('tuned','search'),('tuned','aligned'),
                             ('sensor','tuned'),('sensor','aligned')]}
    return out


def main():
    blocks={a:read(RUN/a/'metrics.json') for a in ARMS[1:]}
    w=blocks['sensor']['windows']
    curves=[r for r in w if r['key'].startswith('curve-')]
    routine=[r for r in w if not r['key'].startswith('curve-')]
    assert len(curves)==24 and len(routine)==23
    groups={'curves':curves,'original':routine}
    angle=float(np.degrees(np.arctan(415.5/650.5432366)-np.arctan(223.5/650.5432366)))
    groups['beyond_horizontal_limit']=[r for r in curves if abs(r['request_deg'][-1])>angle]
    for name,d in (('left',-1.),('right',1.)):
        groups[name+'_large']=[w for w in groups['beyond_horizontal_limit'] if w['request_deg'][-1]*d>0]
    summary=dict(groups={k:describe(windows) for k,windows in groups.items()},large_threshold_deg=angle,
        note='Route bootstrap, 10000 draws seed 17. Exploratory. Pooled colour counts each pixel, not acceptance.',
        temporal_source={},training=read(RUN/'fit/summary.json'),timing={})
    for arm,d in blocks.items():
        m=d['groups']['curves']['outside']
        summary['temporal_source'][arm]={k:m[k] for k in ('pixels','current_pixels','retrieved_pixels','void_pixels','valid_frames')}
        stages=d['stages_s'][arm]
        summary['timing'][arm]={k:[v['median'],v['p95']] for k,v in stages.items()}
        summary['timing'][arm]['within']=d['latency_s'][arm]['within_horizon']
        primary=summary['groups']['curves']['route_mean']
        assert abs(primary['lpips'][arm]-d['groups']['curves']['route_mean']['images'][arm]['lpips'])<1e-7
        assert abs(primary['outside'][arm]-m['route_mean'][arm]['mae'])<1e-7
    for key in ('curves','original'):
        d=summary['groups'][key]
        print(key,d['n'],d['matched'],d['excluded'])
        print({k:{a:round(x,4) for a,x in v.items()} for k,v in d['route_mean'].items()})
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    result=main()
    if args.check:assert read(RUN/'summary.json')==result
    else:save(RUN/'summary.json',result)
