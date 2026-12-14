"""Frozen late-frame gates. Partial reports may never be accepted."""
from collections import defaultdict
import argparse,json
from statistics import mean
from pathlib import Path
from V3.evaluate import read,require,sha
from .identity import RUN,OLD
from V3.late.identity import RUN as PRIOR

def zones(rows,arm,field='metrics',start=4,end=8):
    routes=defaultdict(list)
    pixels=frames=0
    vals={}
    for w in rows:
        selected=[t for t in w['outside']['frames'][start:end] if t[field] is not None]
        if not selected: continue
        pixels+=sum(t[field.replace('metrics','pixels')] for t in selected)
        frames+=len(selected)
        vals[w['key']]=[mean(t[field][arm][k] for t in selected) for k in ('mae','grad_mae')]
        routes[w['route']].append(vals[w['key']])
    per={r:[mean(x) for x in zip(*v)] for r,v in routes.items()}
    return dict(routes=len(routes),windows=len(vals),frames=frames,pixels=pixels,by_route=per,
                mae=mean(v[0] for v in per.values()) if per else None,
                gradients=mean(v[1] for v in per.values()) if per else None)

def evaluate(arm,partial):
    tag='-partial' if partial else ''
    trial=RUN/arm/('partial.json' if partial else 'metrics.json')
    m=read(trial)
    require(m['partial']==partial and m['arm']==arm and m['driver_matches_V3']==m['n_windows']==(7 if partial else 47),'scope')
    base=read(OLD/'stable/metrics.json')
    assert m['keys']==(base['active'] if partial else base['keys'])
    g=m['groups']['curves']
    c=g['comparisons']['stable']
    groups={}
    for k in ('stable',arm):
        folder=OLD if k=='stable' else RUN
        suf='' if k=='stable' else tag
        v=read(folder/'vehicles'/f'{k}{suf}-scores.json')
        ids=read((PRIOR if k=='stable' else RUN)/'identity'/f'{k}{tag}.json')
        r=ids['groups']['large_right']
        require(r['end']['real']==14 and r['late']['detection']['real']==60 and
                r['detection']['real']==115 and r['windows']==5 and r['routes']==4,'late detection denominator')
        require(v['groups']['large_right']['pooled']['matched']==r['detection']['matched'] and
                v['pred_boxes_sha']==sha(folder/'vehicles'/f'{k}{suf}-boxes.json'),'vehicle files')
        summary={}
        for category in ('curves','large_right','large','all'):
            cohort=m if category=='all' else m['groups'][category]
            rows=[w for w in m['windows'] if w['key'] in cohort['keys']]
            summary[category]=dict(
                images=cohort['route_mean']['images'][k],elapsed=cohort['latency_s'][k],
                full=zones(rows,k,start=0),late=zones(rows,k),last=zones(rows,k,start=7),
                void=zones(rows,k,'void_metrics'),retrieved=zones(rows,k,'retrieved_metrics'),
                steps=[zones(rows,k,start=i,end=i+1) for i in range(8)])
        groups[k]=dict(vehicle=r['detection'],late=r['late']['detection'],end=r['end'],
            late_identity=r['late']['pooled'],identity=r['pooled'],
            review=ids['review']['large_right']['late']['pooled'],hard=v['example']['8']['generated_best_iou'],
            curves_common_angle=c['route_mean'][k],regions=summary)
    x,y=groups[arm],groups['stable']
    a,b=[q['regions']['curves'] for q in (x,y)]
    gates={s+'_'+stat:x[s][stat]>y[s][stat] for s in ('end','late') for stat in ('matched','route_mean')}
    gates.update(late_precision=x['late']['precision']>=y['late']['precision'],
        recall=x['vehicle']['route_mean']>=y['vehicle']['route_mean'],hard=x['hard']>=.5,
        lpips=a['images']['lpips']<=b['images']['lpips'],ssim=a['images']['ssim']>=b['images']['ssim'],
        yaw=x['curves_common_angle']['tracking_mae_deg']<=y['curves_common_angle']['tracking_mae_deg'],
        coverage=not c['lost_keys'],full_outside=a['full']['mae']<=b['full']['mae'],
        late_outside=a['late']['mae']<b['late']['mae'],
        right_outside=x['regions']['large_right']['late']['mae']<y['regions']['large_right']['late']['mae'])
    previous=PRIOR/'smooth'/('diagnostic.json' if partial else 'verdict.json')
    known=read(previous)['values']['smooth']
    scores=read(RUN/'vehicles'/f'{arm}{tag}-scores.json')
    def matches(doc):
        keys=doc['groups']['large_right']['keys']
        return {(w['key'],i,q['real_index']):q['overlap'] for w in doc['windows'] if w['key'] in keys
                for i,f in enumerate(w['frames'],1) for q in f['pairs']}
    ref=matches(read(PRIOR/'vehicles/smooth-scores.json'))
    now=matches(scores)
    assert sum(i==8 for _,i,_ in ref)==5 and sum(i>=5 for _,i,_ in ref)==20
    strict=sum(i==8 and v>=.60 for (_,i,_),v in now.items())
    summary=dict(end_strict=strict,
        end_thresholds={str(t):sum(i==8 and v>=t for (_,i,_),v in now.items()) for t in [.50,.55,.60,.70]},
        gained=sorted(now.keys()-ref.keys()),lost=sorted(ref.keys()-now.keys()))
    left,right=(t['regions']['large_right']['late'] for t in (x,known))
    gates.update(more_end=x['end']['matched']>5,strict_end=strict>2,more_late=x['late']['matched']>20,
           late_accuracy=x['late']['precision']>=20/51,continuity=x['late_identity']['continuous_pairs']>=10,
           right_color=left['mae']<right['mae'],right_edges=left['gradients']<right['gradients'],
           turn_color=a['late']['mae']<=known['regions']['curves']['late']['mae'])
    groups['smooth']=known
    unchanged=sum(w['rgb_sha256']==ref['rgb_sha256'] for w,ref in zip(m['windows'],base['windows']) if not w['gate_applied']) if not partial else None
    require(partial or unchanged==40,'small turns')
    return dict(trial=arm,partial=partial,vs_smooth=summary,passes=None if partial else all(gates.values()),
        checks=gates,unchanged=unchanged,common=c['valid_windows'],lost=c['lost_keys'],values=groups,
        sha256=dict(smooth=sha(previous),metrics=sha(trial),plan=sha(Path(__file__).with_name('PLAN.md')),stable=sha(OLD/'stable/metrics.json')))

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('arms',nargs='+')
    cli.add_argument('--partial',action='store_true')
    cli.add_argument('--check',action='store_true')
    args=cli.parse_args()
    for a in args.arms:
        result=evaluate(a,args.partial)
        dest=RUN/a/('diagnostic.json' if args.partial else 'verdict.json')
        data=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
        if args.check or dest.exists():require(dest.read_text()==data,'changed verdict')
        else:dest.write_text(data)
        x=result['values'][a]
        u=x['regions']['large_right']['late']
        print(a,x['end']['matched'],result['vs_smooth']['end_strict'],x['late']['matched'],x['late_identity']['continuous_pairs'],round(u['mae'],5),round(u['gradients'],5),round(x['curves_common_angle']['tracking_mae_deg'],6))
        print(a,result['passes'],'failed checks',[k for k,v in result['checks'].items() if not v])
