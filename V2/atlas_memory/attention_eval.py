"""Compare captured attention to independently matched, past-only source locations."""
from __future__ import annotations
import argparse
import json
from collections import defaultdict
from statistics import mean
import numpy as np
from .attention_trace import OUT, TEST, PRIOR, read, sha

NATIVE=np.array([[910.,0.,582.],[0.,910.,437.],[0.,0.,1.]])
ARMS={'base':'old','memory':'past'}


def token(x,y):
    return int((x+.5)//16)+28*int((y+.5)//16)


def group_points(obs,poses,K):
    """Group by target ray token. One source can be confirmed in multiple past views."""
    refs=defaultdict(lambda:dict(anchors=set(),positives=set()))
    assert len(set(len(obs[k]) for k in ['u','v','h','x','y','id']))==1
    rays=np.stack([obs['u'],obs['v'],np.ones(len(obs['u']))],axis=1)@np.linalg.inv(NATIVE).T
    src=rays@K.T
    assert np.all((src[:,0]<-.5)|(src[:,0]>=447.5)|(src[:,1]<-.5)|(src[:,1]>=255.5))
    for t,pose in enumerate(poses[1:]):
        # The old pixel represents a ray in the same camera centre.
        assert not pose[:3,3].any()
        xyz=rays@pose[:3,:3]@K.T
        uv=xyz[:,:2]/xyz[:,2,None]
        use=(xyz[:,2]>0)&(uv[:,0]>=-.5)&(uv[:,0]<447.5)&(uv[:,1]>=-.5)&(uv[:,1]<255.5)
        for j in np.flatnonzero(use):
            ref=refs[t,token(*uv[j])]
            h=int(obs['h'][j])
            assert 0<=h<15 and 0<=obs['x'][j]<448 and 0<=obs['y'][j]<256
            ref['anchors'].add(int(obs['id'][j]))
            ref['positives'].add(448*h+token(obs['x'][j],obs['y'][j]))
    return refs


def inspect(ids,weights,positive):
    """One valid read. Matching requires time agreement in both spatial tests."""
    valid=ids>=0
    assert valid.any() and abs(float(weights.sum())-1)<2e-6 and not (weights[~valid]!=0).any()
    centres=np.flatnonzero(valid[12::25])*25+12
    assert len(centres)>0
    ids=ids.astype(np.int32)
    assert len(np.unique(ids[valid]))==valid.sum()
    top=int(np.argmax(weights))
    exact=np.isin(ids,positive)
    temporal=(ids[:,None]//448==positive[None,:]//448)&valid[:,None]
    dx=np.abs((ids[:,None]%28)-(positive[None,:]%28))
    dy=np.abs((ids[:,None]%448//28)-(positive[None,:]%448//28))
    near=(temporal&(dx<=1)&(dy<=1)).any(1)
    assert not (exact&~near).any()
    other=ids[top]//448
    result=dict(top=int(ids[top]),top_h=int(other),peak=float(weights[top]),
                centre=int(ids[centres[0]]),valid=int(valid.sum()),time_hit=bool(temporal.any()))
    for tag,hit in [('exact',exact),('near',near)]:
        result[tag]=dict(offered=bool(hit.any()),top=bool(hit[top]),uniform=float(hit.sum()/valid.sum()),
                         centre=bool(hit[centres[0]]),mass=float(weights[hit].sum()))
    return result


def summary(rows,arm):
    n=len(rows)
    active=[r[arm] for r in rows if r[arm] is not None]
    def avg(values):return mean([float(v) for v in values]) if active else None
    result=dict(queries=n,reads=len(active),coverage=len(active)/n if n else None,
                time_hit=avg(a['time_hit'] for a in active),mean_candidates=avg(a['valid'] for a in active),
                top_hist=np.bincount([a['top_h'] for a in active],minlength=16).tolist())
    for test in ('exact','near'):
        r=[a[test] for a in active]
        result[test]={key:avg(a[key] for a in r) for key in ('offered','top','uniform','centre','mass')}
        result[test].update(offered_count=sum(a['offered'] for a in r),top_count=sum(a['top'] for a in r),
                            centre_count=sum(a['centre'] for a in r))
    return result


def summarize(rows):
    both=[r for r in rows if r['base'] and r['memory']]
    return {key:{arm:summary(subset,arm) for arm in ARMS} for key,subset in [('all',rows),('common',both)]}


def load(case,arm,source,traces):
    label=ARMS[arm]
    fp=OUT/f'{case}-{label}.npz'
    assert traces['cases'][case][label]['sha']==sha(fp)
    cpu=dict(np.load(fp))
    y=cpu['outside']
    assert np.array_equal(cpu['poses'],np.load(PRIOR/case/'both/poses.npy'))
    gate=cpu['gate']>0
    data=cpu
    check={}
    if source=='gpu':
        fp=OUT/'gpu'/case/arm/'trace.npz'
        data=dict(np.load(fp))
        assert data['ids'].shape==data['weights'].shape==(60,448,100)
        q=data['pre_gate']>0
        if arm=='base':
            q&=np.repeat(y.reshape(15,4,448).any(1),4,axis=0)
        else:
            assert not (data['ids']>=15*448).any()
            assert not q[~y].any()
            assert not ((data['pre_gate']>0)&(data['pre_gate']<.25)).any()
        common=gate&q
        matched=(data['ids']==cpu['ids']).all(-1)&common
        check=dict(gate_delta=int((gate!=q).sum()),same_active=int(common.sum()),same_ids=int(matched.sum()),
                  max_weight_delta=float(np.abs(data['weights'][matched]-cpu['weights'][matched]).max()) if matched.any() else None)
        gate=q
    ids=data['ids'].astype(np.int32)
    weights=data['weights']
    assert not (weights[ids<0]!=0).any()
    assert np.allclose(weights.sum(-1)[gate],1,atol=2e-6)
    active=gate&y
    chosen=np.take_along_axis(ids[active],weights[active].argmax(1)[:,None],axis=1)[:,0]
    assert not (chosen<0).any()
    dist=np.bincount(chosen//448,minlength=16).tolist()
    n=int(active.sum()); assert sum(dist)==n
    meta=dict(trace_sha=sha(fp),new_centres=int(y.sum()),read_centres=n,source_hist=dist,
              cutoff_fraction=dist[-1]/n if n else None,check=check)
    return dict(gate=gate,ids=ids,w=weights,poses=cpu['poses'],K=cpu['K'],meta=meta)


def evaluate(case,source,traces):
    src=case.split('-')[0]
    evidence=OUT.parent/'evidence'/f'{src}.npz'
    obs=dict(np.load(evidence))
    signals={arm:load(case,arm,source,traces) for arm in ARMS}
    refs=group_points(obs,signals['base']['poses'],signals['base']['K'])
    rows=[]
    for (t,p),ref in sorted(refs.items()):
        labels=np.array(sorted(ref['positives']),dtype=np.int32)
        row=dict(case=case,frame=t+1,patch=p,ids=sorted(ref['anchors']),positive=labels.tolist())
        for arm,a in signals.items():
            row[arm]=inspect(a['ids'][t,p],a['w'][t,p],labels) if a['gate'][t,p] else None
        rows.append(row)
    distinct=len(set(j for r in rows for j in r['ids']))
    return dict(evidence_sha=sha(evidence),observations=len(obs['u']),anchors=distinct,
                by_source={a:b['meta'] for a,b in signals.items()},summary=summarize(rows),rows=rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cpu',action='store_true')
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    source='cpu' if args.cpu else 'gpu'
    traces=read(OUT/'trace.json')
    assert traces['plan']==sha(OUT/'PLAN.md')
    cases={k:evaluate(k,source,traces) for k in TEST}
    all_rows=[r for c in cases.values() for r in c['rows']]
    summary=summarize(all_rows)
    payload=dict(source=source,cases=cases,summary=summary,trace=sha(OUT/'trace.json'),plan=traces['plan'])
    for case,c in cases.items():
        print(case,c['anchors'],len(c['rows']),[(a,v['reads'],v['exact']['offered_count'],v['exact']['top_count'])
              for a,v in c['summary']['all'].items()])
    for a,v in summary['all'].items():
        print(a,v)
    fp=OUT/f'{source}-summary.json'
    if args.check:assert payload==read(fp)
    else:fp.write_text(json.dumps(payload,indent=1,allow_nan=False)+'\n')

if __name__=='__main__':main()
