"""Create or independently recompute the small, repo-local research record."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from collections import defaultdict

HERE=Path(__file__).resolve().parent
RUN=HERE.parents[1]/'runs/v41c-depth-20261230'
FILE=HERE/'results.json'
DEFAULT='pavement_ramp_ascent'


def read(f):
    return json.loads(f.read_bytes())


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def collect(arm):
    path=RUN/arm
    pair=read(path/'compare.json')
    times=read(path/'timing.json')
    assert times['code_sha256']==sha(HERE/'timing.py') and times['candidate']==arm
    assert not pair['steps_changed'] and all(pair['verified'].values())
    for p,h in pair['sources'].items():
        assert sha(HERE.parents[1]/p)==h,p
    timing={row['base']['key']:row for row in times['rows']}
    assert len(timing)==len(times['rows'])==len(pair['windows'])==47
    record=[]
    trips=sorted(pair['by_route'])
    group=pair['groups']
    for i,w in enumerate(pair['windows']):
        key=w['key']
        row=dict(key=key if key.startswith('curve-') else f'original-{i+1:02d}',trip=trips.index(w['route'])+1,
                 steps=w['trial']['steps'],end_counts=w['transition']['end'],target=w['request_deg'])
        row['real']=[f['real'] for f in w['base']['vehicle']]
        for n,tag in (('B','base'),('C','trial')):
            x=w[tag]
            t=timing[key]['base' if n=='B' else arm]
            assert t['key']==key and t['sealed_sha256']==x['result_sha256']
            row[n]=dict(matched=[f['matched'] for f in x['vehicle']],image=x['images']['mean'],
                angles=x['angles_deg'],rgb=t['rgb_sha256'],first4=t['first4'],total=t['total'],
                **{k:t['measurement'][k] for k in ['flashrender','wan_decode']})
        record.append(row)
    a=group['all']
    b,c=a['base'],a['trial']
    candidate=times['median_p95_s'][arm]
    base=times['median_p95_s']['base']
    road=group['curves']
    right=group['large_right']['trial']
    protected=next(i for i in pair['windows'] if i['key']=='curve-15')
    hits=[]
    for boxes,frame in zip(protected['truth_boxes'],protected['trial']['vehicle'],strict=True):
        match=[i for i,box in enumerate(boxes) if box['xyxy'][0]<3 and box['xyxy'][2]>40]
        assert len(match)==1
        hits.append(next((p['overlap'] for p in frame['pairs'] if p['real_index']==match[0]),0.))
    tests=dict(curve14=group['curve-14']['trial']['end']['matched']>=4,
               curve15=group['curve-15']['trial']['end']['matched']>=6 and min(hits)>=.50,
               recall=c['end']['matched']>=93 and c['late']['matched']>=414 and
                      (c['end']['matched']>93 or c['late']['matched']>414),
               strict=c['end']['strict']>=76,unpaired=c['end']['extra']<=32,
               large_right=right['end']['matched']>=8 and right['late']['matched']>=35,
               ssim=c['images']['ssim']>=b['images']['ssim'],lpips=c['images']['lpips']<=b['images']['lpips'],
               yaw=c['angle']['valid_windows']>=46 and c['angle']['tracking_mae_deg']<=b['angle']['tracking_mae_deg'],
               road=road['trial']['road']['late']['edge_f1']>road['base']['road']['late']['edge_f1'],
               frozen=all(pair['verified'].values()),median=candidate['total'][0]<=base['total'][0],
               p95=candidate['total'][1]<=base['total'][1])
    legacy=dict(ssim=c['images']['ssim']>=.8,lpips=c['images']['lpips']<=.15,
                end=c['end']['recall']>=.5,late=c['late']['recall']>=.55,total=candidate['total'][0]<=.8)
    files=[path/'timing.json',path/'compare.json',path/'geometry.json',path/'score.json',RUN/'verification.json']
    compact={}
    for g in ('all','curves','original','large_right','curve-14','curve-15'):
        scores=group[g]
        compact[g]={n:scores[n] for n in ('windows','routes','edge','small','transition')}
        for n,t in (('B','base'),('C','trial')):
            compact[g][n]={k:scores[t][k] for k in ('images','angle','end','late','all_frames')}
            compact[g][n]['late_road']=scores[t]['road']['late']
    return dict(candidate=arm,development_only=True,verified=pair['verified'],tests=tests,
                legacy=legacy,protected_car_iou=hits,windows=record,groups=compact,
                timing={k:times[k] for k in ('median_p95_s','module_median_p95_s','paired_delta_s','method')},
                verification=read(RUN/'verification.json'),source={str(f.relative_to(RUN)):sha(f) for f in files})


def quantile(values,p):
    seq=sorted(values)
    h=(len(seq)-1)*p
    i=math.floor(h)
    return seq[i]+(seq[math.ceil(h)]-seq[i])*(h-i)


def check(data):
    rows=data['windows']
    assert len(rows)==len({w['key'] for w in rows})==47 and len({w['trip'] for w in rows})==24
    assert sum(w['steps']==2 for w in rows)==40 and sum(w['steps']==4 for w in rows)==7
    for n in ('B','C'):
        x=data['groups']['all'][n]
        for g,start in [('end',7),('late',4),('all_frames',0)]:
            assert sum(sum(w[n]['matched'][start:]) for w in rows)==x[g]['matched']
            assert sum(sum(w['real'][start:]) for w in rows)==x[g]['real']
        for k in ('ssim','lpips','psnr_db','tracking_mae_deg'):
            trips=defaultdict(list)
            for w in rows:
                assert len(w[n]['angles'])==len(w[n]['matched'])==len(w['target'])==8
                angle=mean(abs(p-q) for p,q in zip(w['target'],w[n]['angles'],strict=True))
                trips[w['trip']].append(w[n]['image'].get(k,angle))
            measured=mean(mean(t) for t in trips.values())
            ref=x['angle' if k=='tracking_mae_deg' else 'images'][k]
            assert math.isclose(measured,ref,abs_tol=1e-10)
        for k in ('first4','total','flashrender','wan_decode'):
            labels='median_p95_s' if k in ('first4','total') else 'module_median_p95_s'
            ref=data['timing'][labels]['base' if n=='B' else data['candidate']][k]
            for p,r in zip((.5,.95),ref,strict=True):
                assert math.isclose(quantile([w[n][k] for w in rows],p),r)
    assert set(data['verification']['changed'])=={w['key'] for w in rows if w['B']['rgb']!=w['C']['rgb']}
    print('47 paired windows, 24 trips, 376 frames. Development gates',data['tests'])
    print('Long-term targets',data['legacy'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--source',action='store_true')
    mode.add_argument('--export',action='store_true')
    parser.add_argument('--arm',default=DEFAULT)
    args=parser.parse_args()
    if not __debug__:
        raise ValueError('Requires Python assertions')
    rec=collect(args.arm) if args.export else read(FILE)
    check(rec)
    if args.source:
        assert collect(rec['candidate'])==rec
    if args.export:
        with FILE.open('x') as handle:
            json.dump(rec,handle,indent=2,allow_nan=False)
            handle.write('\n')
