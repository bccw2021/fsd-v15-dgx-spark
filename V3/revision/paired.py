"""Compare complete pairs, including a descriptive route bootstrap on the common support."""
from collections import defaultdict
import argparse
import json
from pathlib import Path

import numpy as np
from V3.evaluate import read,require,sha
from .paths import RUN,OLD,KEYS

PAIRS=(('aligned','V3'),('memory','aligned'),('fast','memory'),('basefast','V3'),('meanflow','V3'),
       ('memory','V3'),('fast','V3'),('aligned','I'),('memory','I'),('fast','I'))


def contrast(rows,metric):
    values=defaultdict(list)
    for route,candidate,reference in rows:
        a,b=metric(candidate),metric(reference)
        if a is not None and b is not None:
            values[route].append((a,b))
    if not values:return None
    mat=np.stack([np.mean(values[k],0) for k in sorted(values)])
    change=mat[:,0]-mat[:,1]
    gen=np.random.default_rng(17)
    spread=gen.choice(change,size=(10000,len(change)),replace=True).mean(1)
    return dict(n=sum(map(len,values.values())),routes=len(change),candidate=float(mat[:,0].mean()),
         control=float(mat[:,1].mean()),delta=float(change.mean()),interval=np.percentile(spread,[2.5,97.5]).tolist(),
         by_route_delta=dict(zip(sorted(values),change.tolist())),lower_routes=int((change<0).sum()))


def collect(arms):
    tables={}
    lookup={}
    for a in arms:
        doc=read(RUN/a/'metrics.json')
        require(doc['arm']==a and doc['driver_matches_V3']==doc['n_windows'],a)
        require(doc['n_windows']==(8 if a=='basefast' else 47),'wrong count')
        tables[a]={w['key']:w for w in doc['windows']}
        lookup[a]={}
        for key,w in tables[a].items():
            entry=RUN/a/key
            meta=read(entry/'result.json')
            require(sha(entry/'result.json')==doc['files_sha256'][key]['result.json'],'results changed')
            require(sha(entry/'rgb.npy')==doc['files_sha256'][key]['rgb.npy'],'render changed')
            lookup[a][key]=meta
            require(all(sha(Path(__file__).parent/f)==h for f,h in meta['code'].items()),'code changed')
    return tables,lookup


def report(arms):
    tables,look=collect(arms)
    rows={}
    for a,b in PAIRS:
        if a not in tables or (b not in tables and b not in ('I','V3')):continue
        matched=[]
        for key,w in sorted(tables[a].items()):
            other=tables[b][key] if b in tables else w
            require(w['truth_sha256']==other['truth_sha256'] and w['request_deg']==other['request_deg'] and
                    w['input_sha256']==other['input_sha256'] and w['route']==other['route'],'unpaired')
            if a=='fast' and b=='memory':
                one,two=look[a][key]['trace'],look[b][key]['trace']
                for f in ('source_sha256','noise_sha256','clip_sha256','camera_hashes','target_c2w_m'):
                    require(one[f]==two[f],'changed '+f)
            def point(data,name):
                return dict(**data['images'][name]['mean'],
                    yaw=data['stats'][name]['tracking_mae_deg'] if data['stats'][name] else None,
                    end_gap=data['stats'][name]['last_gap_deg'] if data['stats'][name] else None,
                    edge=data['edge_proxy']['mean'][name]['mae'] if data['edge_proxy']['mean'] else None,
                    seconds=data['seconds'][name])
            matched.append((key,w['route'],point(w,a),point(other,b)))
        pair=rows[a+'-'+b]={}
        for curve in [True,False]:
            sel=[(r,c,d) for k,r,c,d in matched if k.startswith('curve-')==curve]
            pair['curves' if curve else 'original']={m:contrast(sel,lambda z:z[m])
                for m in ('lpips','ssim','psnr_db','last_lpips','yaw','end_gap','edge','seconds')}
    warm={}
    for key in ('tr2','curve-04'):
        r=RUN/'warmup'/key
        old=OLD/key
        s=read(r/'result.json')
        base=read(old/'result.json')
        same={n:s['trace'][n]==base['trace'][n] for n in ('source_sha256','clip_sha256','noise_sha256',
              'camera_hashes','target_c2w_m','latent_sha256')}
        same['rgb']=sha(r/'rgb.npy')==sha(old/'rgb.npy')
        require(all(same.values()),'cached control mismatch')
        warm[key]=same
    memory={}
    if {'memory','aligned'}<=set(arms):
        mem=[(k,r['trace']['shared']['memory']) for k,r in look['memory'].items()]
        changed=[k for k,r in mem if look['memory'][k]['trace']['source_sha256']!=look['aligned'][k]['trace']['source_sha256']]
        memory=dict(source_changed=len(changed),windows=len(mem),
            feature_rms_median=float(np.median([r['feature_delta_rms'] for _,r in mem])),
            depth_change_m_median=float(np.median([r['depth_delta_m'] for _,r in mem])),
            mean_past_weight=float(np.mean([sum(h['feature_weight'] for h in r['history']) for _,r in mem])),
            all_old_keys=[k for k,r in mem if min(h['feature_weight'] for h in r['history'])>0])
    return dict(bootstrap='10000 whole-route resamples, seed 17, percentiles 2.5/97.5, descriptive only',
                warmup=warm,memory=memory,pairs=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arms',nargs='+')
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    obj=report(args.arms)
    path=RUN/('paired-'+'-'.join(args.arms)+'.json')
    if args.check:
        require(obj==read(path),'changed summary')
    else:
        path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print(path)
    for k,v in obj['pairs'].items():
        print(k,'curves: candidate minus control', {m:round(d['delta'],6) if d else None for m,d in v['curves'].items()})
