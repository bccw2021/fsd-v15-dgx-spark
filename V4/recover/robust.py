"""Fixed-frame threshold sensitivity, track-change concentration and timing floors."""
import argparse
import json
from pathlib import Path
from .verify import RUN,PREV,read,sha,np

def analyze():
    dst=RUN/'cruise'
    sources=[PREV/'score47.json',dst/'score47.json',dst/'audit.json',RUN/'single/score7.json']
    old,new,audit,small=map(read,sources)
    tables={label:{w['key']:w for w in data['windows']} for label,data in (('adaptive',old),('cruise',new))}
    right=old['groups']['large_right']['keys']
    assert len(right)==5 and set(right)==set(new['groups']['large_right']['keys'])
    for w in small['windows']:
        other=tables['cruise'][w['key']]
        for name in ('rgb_sha256','stats','images','outside','predictions','vehicle'):
            assert other[name]==w[name]
    result={}
    for start in (1,5,8):
        by={}
        for label,rows in tables.items():
            boxes=[(key,i,item) for key in right for i,item in enumerate(rows[key]['vehicle'],start=1) if i>=start]
            hits={(k,i,p['real_index']):p['overlap'] for k,i,b in boxes for p in b['pairs']}
            hist={f'{t/100:.2f}':sum(v>=t/100 for v in hits.values()) for t in (50,55,60,65,70,75)}
            ref=(old if label=='adaptive' else new)['groups']['large_right'][{1:'all_frames',5:'late',8:'end'}[start]]
            assert hist['0.50']==ref['matched'] and hist['0.60']==ref['strict']
            by[label]=dict(real=sum(b['real'] for _,_,b in boxes),matched=hist,
                          per_window={k:[sum(b['matched'] for x,_,b in boxes if x==k),sum(b['real'] for x,_,b in boxes if x==k)] for k in right})
            if label=='adaptive':
                prior=hits
            else:
                for name,change in [('new',hits.keys()-prior.keys()),('lost',prior.keys()-hits.keys())]:
                    by[name]=[dict(key=k,frame=i,real_index=r,overlap=(hits if name=='new' else prior)[k,i,r],route=rows[k]['route']) for k,i,r in sorted(change)]
                    assert len(by[name])==len(audit['hits'][str(start)]['gained' if name=='new' else 'lost'])
                by['trips_gaining']=len(set(x['route'] for x in by['new']))
        result[str(start)]=by
    def timing(a):
        return dict(count=len(a),median=float(np.median(a)),p95=float(np.percentile(a,95)),minimum=float(min(a)),below_800ms=sum(t<.8 for t in a))
    stages={}
    for arm,rows in tables.items():
        stages[arm]={}
        for n in (0,2,4):
            items=[r['seconds'] for k,r in rows.items() if not n or ((4 if k in old['groups']['large']['keys'] else 2)==n)]
            assert len(items)=={0:47,2:40,4:7}[n]
            stage={k:timing([r[k] for r in items]) for k in items[0]}
            stage['except_renderer']=timing([r['total']-r['flashrender'] for r in items])
            stages[arm][str(n)]=stage
    speed={k:{metric:stages['cruise']['0'][k][metric]<stages['adaptive']['0'][k][metric] for metric in ('median','p95')} for k in ('total','flashrender')}
    return dict(frames=result,times_s=stages,faster=speed,paired_screen=7,sources=[sha(x) for x in sources],script_sha=sha(Path(__file__)),
                limits='On frozen detector matches; thresholds >=0.50 filter descending greedy pairs. '
                       'except_renderer is subtraction for diagnosis, not a separate model run. 0 means all step counts.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    report=analyze()
    path=RUN/'cruise/robust.json'
    if args.check or path.exists():assert read(path)==report
    else:
        with path.open('x') as f:json.dump(report,f,indent=2,allow_nan=False)
    print(report['faster'],report['frames']['8']['cruise'])
