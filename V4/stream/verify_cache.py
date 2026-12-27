"""Recompute scope, hit counts and timing from saved observations and runtime receipts."""
from pathlib import Path
import argparse,json
import numpy as np
from .audit import RUN,sha,read,digest,summary,require

HERE=Path(__file__).parent

def check():
    data=RUN/'overlap'
    records=read(data/'index.json')
    index=records['items']
    keys=read(RUN/'fast-47.json')['keys']
    require(len(keys)==47 and set(keys)==set(index),'scope')
    require(records['code']==sha(HERE/'previous.py'),'extraction code')
    hits=[]
    delays=[]
    for k in keys:
        item=index[k]
        expected=read(RUN/'fast'/k/'result.json')
        if not item['used']:
            require(item['reason']=='segment_start' and expected['cutoff']<46,k)
            continue
        f=data/(k+'.npz')
        require(item['sha']==sha(f) and item['route']==expected['route'],k)
        with np.load(f,allow_pickle=False) as z:
            require(z['ids'][4:].tolist()==expected['history'][:12],k)
            require(z['ids'][-1]==expected['cutoff']-10 and digest(z['rgb'][4:])==item['overlap_sha'],k)
        hits.append(k)
    pairs=[json.loads(x) for x in (RUN/'prefix-pair.log').read_text().splitlines() if x.startswith('{"key":')]
    require(len(hits)==43 and [p['key'] for p in pairs]==hits,'prefix pair count')
    for i,row in enumerate(pairs):
        require(row['order']==(['fresh','reuse'] if i%2==0 else ['reuse','fresh']) and len(row['digest'])==64,'pair')
    result=dict(eligible=len(hits),reused_frames=12*len(hits),cold=[k for k in keys if k not in hits],
                prefix={a:summary([p[a] for p in pairs]) for a in ('fresh','reuse')},
                prefix_faster=sum(p['fresh']>p['reuse'] for p in pairs))
    for name in ('rolling','guarded'):
        record=read(RUN/(name+'.json'))
        rows=record['rows']
        require(record['sha']==sha(data/'index.json') and [r['key'] for r in rows]==keys,'scope')
        for src,h in record['scripts'].items():
            f=RUN/'first-pass'/src if name=='rolling' and src in ('rolling.py','bench.py') else HERE/src
            require(sha(f)==h,str(f))
        for row in rows:
            k=row['key']
            f=RUN/'fast'/k/'result.json'
            m=read(f)
            s=row['seconds']
            prior=row['stream']['prior']
            require(sha(f)==row['reference'] and len(row['equal'])==13 and all(row['equal'].values()),k)
            require(row['eligible']==(k in hits) and prior['cache_ids']==(m['history'][:12] if k in hits else []),k)
            require(m['cutoff']==row['driver_frame']==prior['cutoff'] and m['history'][:-1]==prior['ids'],k)
            require(prior['wide_ids']==m['history'][-4:-1] and max(prior['timestamps'])<prior['cutoff_s'],k)
            require(s['detector_cpu']==m['seconds']['detector_cpu'] and s['first4']<=s['total'],k)
            if k in hits and name=='guarded':
                with np.load(data/(k+'.npz')) as old:
                    require(old['times'][4:].tolist()==prior['timestamps'][:12],k)
                    delays.append(prior['cutoff_s']-float(old['times'][-1]))
            if name=='guarded':
                wall=row['elapsed']
                require(s['first4']<=wall['first4']<=wall['last_batch']<=wall['end'],k)
                require(abs(wall['end_observed']+s['detector_cpu']-wall['end'])<1e-6 and
                        abs(wall['prior_plus_end']-row['prior_load_and_compute']-wall['end'])<1e-6,k)
        result[name]={}
        for label,grp in [('all',rows),('reuse',[r for r in rows if r['eligible']]),('cold',[r for r in rows if not r['eligible']])]:
            fields=dict(before=[r['prior_load_and_compute'] for r in grp],
                        after_prepare=[r['seconds']['total'] for r in grp],
                        end=[r['current_wall_including_setup_and_postcheck'] for r in grp])
            if name=='guarded':
                for field in grp[0]['elapsed']:fields[field]=[r['elapsed'][field] for r in grp]
            result[name][label]={a:summary(b) for a,b in fields.items()}
    result['actual_delay_s']=summary(delays)
    return result

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check',action='store_true')
    args=cli.parse_args()
    result=check()
    path=RUN/'cache-audit.json'
    if args.check or path.exists():require(read(path)==result,'summary differs')
    else:
        with path.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    print('eligible',result['eligible'],'reused',result['reused_frames'],'faster',result['prefix_faster'])
    for k,entries in result['guarded'].items():
        print(k,{f:[round(v[t],4) for t in ('median','p95')] for f,v in entries.items()})
