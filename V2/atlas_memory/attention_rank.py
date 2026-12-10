"""Post-hoc parameter-free readout diagnostics. Choose before opening any labels."""
import argparse
import json
from statistics import mean
import numpy as np
from .attention_trace import OUT,TEST,sha,read


def pick(ids,weights):
    assert ids.shape==weights.shape==(60,448,100)
    # A single group consists of 25 neighbouring spatial patch IDs from one exposure.
    valid=ids>=0
    v=valid.reshape(60,448,4,25)
    w=np.where(valid,weights,0.).reshape(60,448,4,25)
    top=np.where(valid,weights,-np.inf).argmax(-1)
    t_best=np.where(v.any(-1),w.sum(-1),-np.inf).argmax(-1)
    t_first=v.any(-1).argmax(-1)
    first_centre=valid[...,12::25].argmax(-1)
    best=np.where(v,w,-np.inf).argmax(-1)
    def at(x,k):return np.take_along_axis(x,k[...,None],axis=-1)[...,0]
    return {name:at(ids,idx) for name,idx in dict(attention=top,centre=25*first_centre+12,
            geo_time=t_first*25+at(best,t_first),sum_time=t_best*25+at(best,t_best)).items()}


def independent_hits(choice,positive):
    assert choice>=0
    t,p=divmod(int(choice),448)
    exact,near=False,False
    for source in positive:
        h,k=divmod(source,448)
        if h!=t:continue
        exact|=(p==k)
        near|=(abs(k//28-p//28)<=1 and abs(k%28-p%28)<=1)
    return [int(exact),int(near)]


def ratios(sets):
    return {key:dict(n=len(rows),exact=sum(x[0] for x in rows),near=sum(x[1] for x in rows)) for key,rows in sets.items()}


def run():
    choices={}
    for case in TEST:
        d=OUT/'gpu'/case/'memory'
        assert read(d/'info.json')['trace']==sha(d/'trace.npz')
        with np.load(d/'trace.npz') as z:choices[case]=pick(z['ids'],z['weights'])
    data=read(OUT/'gpu-summary.json')
    total={label:[] for label in choices[TEST[0]]}
    out={}
    for case,signals in choices.items():
        bucket={label:[] for label in total}
        for row in data['cases'][case]['rows']:
            if not row['memory']:continue
            for k,v in signals.items():
                idx=int(v[row['frame']-1,row['patch']])
                sets=independent_hits(idx,row['positive'])
                if k in ('attention','centre'):
                    reference=row['memory']
                    metric='top' if k=='attention' else 'centre'
                    assert idx==reference[metric]
                    assert sets==[reference['exact'][metric],reference['near'][metric]]
                bucket[k].append(sets);total[k].append(sets)
        out[case]=ratios(bucket)
    macro={}
    for method in total:
        subset=[v[method] for v in out.values() if v[method]['n']]
        macro[method]={metric:mean(x[metric]/x['n'] for x in subset) if subset else None for metric in ('exact','near')}
    return dict(cases=out,total=ratios(total),macro=macro,plan=sha(OUT/'RANK.md'))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    results=run()
    dest=OUT/'rank.json'
    if args.check:assert read(dest)==results
    else:dest.write_text(json.dumps(results,indent=2)+'\n')
    print(results['total']);print(results['macro'])
