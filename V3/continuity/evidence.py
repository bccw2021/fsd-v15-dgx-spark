"""Compare complete runs using the sealed scoring protocol. No predictions here."""
from collections import Counter
import sys,json,argparse
from .chart import measured
from .pairs import turns
from .identity_eval import RUN,PREV,read,sha,require

def differences(values,arm,name,smaller=True):
    diffs={route:(d[arm][name]-d['object'][name]) for route,d in values.items()}
    sign=-1 if smaller else 1
    return dict(routes=len(diffs),improved=sum(sign*d>0 for d in diffs.values()),
        unchanged=sum(d==0 for d in diffs.values()),worse=sum(sign*d<0 for d in diffs.values()),
        trial_minus_object=diffs)

def row(arm):
    base=arm=='object'
    root=PREV if base else RUN
    m=read(root/arm/'metrics.json')
    v=read(root/'vehicles'/f'{arm}-scores.json')
    i=read(RUN/'identity'/f'{arm}.json')
    ref='sensor' if base else 'object'
    require(len(m['keys'])==m['driver_matches_V3']==47 and m['future_frames']==376,'wrong scope')
    if not base:measured(arm)
    parts={}
    for name,g in dict(all=m,**m['groups']).items():
        p=g['comparisons'][ref]
        o=g['outside']
        c=v['groups'][name]
        ident=i['groups'][name]
        parts[name]=dict(size=[g['n_windows'],g['n_routes']],**g['route_mean']['images'][arm],
            angle_pair=ref,angle_windows=p['valid_windows'],angle_trips=p['valid_routes'],
            angles={k:p['route_mean'][k] for k in [ref,arm]},outside_size=[o['valid_windows'],o['valid_routes']],
            outside=o['route_mean'][arm],recall=c['route_mean']['recall']['mean'],
            car_mae=c['route_mean']['mae']['mean'],recall_routes=c['route_mean']['recall']['routes'],
            pooled=c['pooled'],continuous=ident['pooled'],continuous_route=ident['route_mean'])
    pair=turns(arm)
    require(pair['detector']==parts['large_right']['continuous'],'unpaired detection counts')
    review=i['review']['summary']['pooled']
    evidence=dict(groups=parts,latency_s=m['latency_s'][arm],flash_s=m['stages_s'][arm]['flashrender'],
            reviewed=review,large_right_review=pair['reviewed'],examples=pair['examples'],
            hard_iou=v['example']['8']['generated_best_iou'])
    if not base:
        g=m['groups']['curves']
        images={k:d['images'] for k,d in g['by_route'].items()}
        evidence.update(pass_sensor=m['acceptance']['sensor']['passed'],pass_guard=m['acceptance']['guard']['passed'],
            pass_object=m['strict_vs_object']['passed'],steps=Counter(w['method']['steps'] for w in m['windows']),
            routes=dict(lpips=differences(images,arm,'lpips'),ssim=differences(images,arm,'ssim',False),
              outside=differences(g['outside']['by_route'],arm,'mae'),
              yaw=differences(g['comparisons']['object']['by_route'],arm,'tracking_mae_deg')),
            same_as_previous=sum(w['rgb_sha256']==read(PREV/'object'/w['key']/'result.json')['rgb_sha256'] for w in m['windows']))
        if arm=='rotate':require(all(all(w['identical_to_object'].values()) for w in m['windows']),'rotation drift')
    return evidence

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('arms',nargs='+')
    cli.add_argument('--check',action='store_true')
    a=cli.parse_args()
    out={k:row(k) for k in ['object',*a.arms]}
    file=RUN/'comparison.json'
    data=json.dumps(out,ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    if file.exists() or a.check:require(file.read_text()==data,'comparison drift')
    else:file.write_text(data)
    print(sha(file),list(out))

if __name__=='__main__':main()
