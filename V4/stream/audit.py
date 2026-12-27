"""Read-only CPU verification of interleaved V4 replays.

python3 -B -m V4.stream.audit fast [--check]

Only audit.json is created, and only on a first successful read of the records.
No model modules, cached labels or runtime timers are imported by this verifier.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'runs/v4-stream-20261221'
OLD = RUN.parent / 'v4-recover-20261214'
PLAN = Path(__file__).with_name('PLAN.md')
PIN = {
    PLAN: '97fc5e84cd65ac1bcb2a715f867f7ede4c24e45aae97912816094ad3bf01e23d',
    OLD/'cruise-47.json': '8227659ef7d04fe6709fa4c8a7cc6e678c2b2eaa23fcfe8a6fd0db26c4d313cc',
    OLD/'cruise/score47.json': 'a88bb1bb174a39e0c70e1f96c63aff29d0b265fd262318a1500493f923cf0d78',
    OLD/'cruise/verdict.json': 'c62351f2917d49faf0b1b7ed5b2e733355b30955cc5d7623e120057e538e8578',
}
STAGES = ('observation_uve_drive','source','camera_clip_noise','flashrender','wan_decode')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def read(path):
    return json.loads(path.read_text())


def check_index(index, expected, name):
    require(index['arm']==name and len(index['keys'])==len(expected)==47 and
            set(index['keys'])==set(index['records'])==set(expected), name+' incomplete pairing')
    require(bool(index['code']), name+' missing code manifest')
    for rel,h in index['code'].items():
        require(not Path(rel).is_absolute() and '..' not in Path(rel).parts and sha(ROOT/rel)==h,
                name+' source drift '+rel)


def check_driver(driver, m):
    # Discard only wall time and the process-specific numbering after checking all calls.
    d = dict(driver)
    d.pop('at',None)
    shared = d['shared'] = dict(d['shared'])
    n = shared.pop('call')
    k = d['key']
    trace = m['trace']['shared']
    require(shared.pop('calls')==list(range(n-15,n+1)) and
            shared.pop('endpoint_calls')==list(range(n-12,n+1,4)) and n==trace['call'],
            k+' feature-call mismatch')
    require(trace['same_storage'] and shared['same_storage'] and
            trace['feature_used']==trace['shared_sha256']==shared['sha256'], k+' feature mismatch')
    h=d['history_ids']
    require(k==m['key'] and h==m['history']==sorted(set(h)) and len(h)==16 and
            h[3::4]==shared['endpoint_ids'] and h[-1]==m['cutoff']==d['cutoff_frame'],
            k+' history or cutoff')
    require(all(x<=y for x,y in zip(d['speed_timestamp_s'],d['history_timestamp_s'],strict=True))
            and d['joint']['recording_day']==m['route'].split('|')[-1][:10], k+' CAN or date mismatch')
    require(d['selected']==int(np.argmax(d['scores']))==d['camera']['selected'] and
            np.shape(d['trajectories'])==(3,8,2) and len(d['scores'])==3, k+' candidate selection')
    require(d['horizon_seconds']==[i/2 for i in range(1,9)] and
            d['camera']['times_s']==[i/10 for i in range(9)], k+' timing grid')
    return d


def check_timing(s, detector, legacy=False):
    require(all(math.isfinite(s[k]) and s[k]>=0 for k in (*STAGES,'detector_cpu',
            'observed_pipeline','total','lookup_s')), 'invalid stage timing')
    require(abs(s['detector_cpu']-detector)<1e-7 and
            abs(sum(s[k] for k in STAGES)-s['observed_pipeline'])<1e-6 and
            abs(s['observed_pipeline']+detector-s['total'])<1e-6 and s['lookup_s']<=s['source']+1e-6,
            'timing scope changed')
    if not legacy:
        require(s['total']-s['wan_decode']-1e-6<=s['first1']<=s['first4']<=s['total']+1e-6,
                'inconsistent order of output availability')


def check_history(m):
    # Warm GPU graphs are legitimate. A past observation already encoded for
    # this request is not part of the paired total and must be reported apart.
    h=m['stream']['history']
    if h:
        require(h['prefix_hits']==0 and h['computed']>=16, m['key']+' prepaid observations')
        expected=12 if h['mode']=='graph' else 0
        require(h['depth_skipped']==expected,m['key']+' unexpected depth skip')
    return h


def images(p, expected):
    a=np.load(p,allow_pickle=False)
    require(a.shape==(9,256,448,3) and a.dtype==np.uint8 and digest(a)==expected, str(p)+' array drift')
    return a


def packet(directory, key, index, ref):
    path=directory/key
    m=read(path/'result.json')
    tag=index['arm']+'/'+key
    require(sha(path/'result.json')==index['records'][key] and m['code']==index['code']
            and m['arm']==index['arm'] and sha(path/'driver.json')==m['driver_sha256'],
            tag+' record drift')
    require(m['key']==key and m['route']==ref['route'] and m['cutoff']==ref['cutoff']
            and m['noncausal'] is False and m['seed']==17, tag+' scope')
    if index['arm']!='cruise':check_history(m)
    d=check_driver(read(path/'driver.json'),m)
    t=m['trace']
    require(t['direct_decode'] and t['target_c2w_m']==m['target_c2w_m']
            and t['method']['steps']==m['steps'] and t['source_sha256']==t['shared']['source_initial_sha']
            and t['source_sha256']==t['control']['native_sha'] and t['control']['output']==t['latent_sha256']
            and t['control']['current_before']==t['control']['current_sha'],tag+' source or forecast')
    track=t['shared']['retrieval']['tracking']
    half=track['half']
    require(half['enabled']==(m['steps']==4),tag+' extra history')
    if half['enabled']:
        require(half['ids']==[m['cutoff']-1,m['cutoff']] and half['times'][0]<half['times'][1]
                and half['times'][1]==d['history_timestamp_s'][-1],tag+' extra frame timing')
    check_timing(m['seconds'],track['seconds'],index['arm']=='cruise')
    draft=images(path/'draft.npy',m['draft_sha256'])
    require(digest(draft[0])==m['input_sha256'],tag+' draft origin')
    require(sha(path/'signals.npz')==m['signals_sha256'],tag+' signal drift')
    with np.load(path/'signals.npz',allow_pickle=False) as signals:
        control={k:digest(signals[k]) for k in signals.files}
    return m,d,images(path/'rgb.npy',m['rgb_sha256']),control


def pixel_delta(a,b):
    err=np.abs(a.astype(np.int16)-b.astype(np.int16))
    n=np.any(err!=0,axis=-1).sum(axis=(1,2))
    return dict(current=int(n[0]),future=int(n[1:].sum()),per_frame=n.tolist(),
                future_max=int(err[1:].max()),future_mae=float(err[1:].mean()))


def compare(trial,old):
    m,d,rgb,control=trial
    ref,driver,orig,signals=old
    t,s=m['trace'],ref['trace']
    check={}
    for section,x,y,fields in (
        ('',m,ref,('input_sha256','wide_sha256','history','steps','draft_sha256')),
        ('trace.',t,s,('target_c2w_m','camera_hashes','noise_sha256','clip_sha256',
                       'source_sha256','latent_sha256','control','regional_control')),
        ('shared.',t['shared'],s['shared'],('depth_sha256','mask_counts','visual_sha256',
                                           'geometry_sha256','feature_used'))):
        check.update({section+f:x[f]==y[f] for f in fields})
    check.update(driver=d==driver,signals=control==signals,
                 times=t['method']['times']==s['method']['times'],
                 half=t['shared']['retrieval']['tracking']['half']==s['shared']['retrieval']['tracking']['half'],
                 detector_cpu=m['seconds']['detector_cpu']==ref['seconds']['detector_cpu'])
    delta=pixel_delta(rgb,orig)
    check['rgb']=not (delta['future'] or delta['current'])
    return dict(failed=[name for name,ok in check.items() if not ok],pixels=delta)


def summary(values):
    x=np.asarray(values,dtype=np.float64)
    return dict(n=len(x),minimum=float(x.min()),median=float(np.median(x)),p95=float(np.percentile(x,95)),
                maximum=float(x.max()),mean=float(x.mean()))


def deadlines(seconds):
    # The first tranche is available as a unit. The last four arrive together at total.
    results=[]
    for i in range(1,9):
        stage='first1' if i==1 else 'first4' if i<=4 else 'total'
        elapsed=np.asarray([s[stage] for s in seconds])
        target=i/10
        results.append(dict(target_s=target,ready_s=summary(elapsed),
                            late_s=summary(np.maximum(0,elapsed-target)),
                            before=int((elapsed<target).sum()),late=int((elapsed>target).sum()),
                            late_ratio=float(np.mean(elapsed>target))))
    return results


def aggregate(rows,name):
    scopes={}
    for arm in ('cruise','base',name):
        values=[r['seconds'][arm] for r in rows]
        keys=(*STAGES,'lookup_s','detector_cpu','observed_pipeline','total')
        if arm!='cruise':
            keys+=('first1','first4')
        scopes[arm]=dict(seconds={k:summary([s[k] for s in values]) for k in keys},
                         targets=deadlines(values) if arm!='cruise' else None,
                         below_800ms=sum(s['total']<.8 for s in values))
    paired={}
    for k in scopes[name]['seconds']:
        a,b=[scopes[arm]['seconds'][k] for arm in ('base',name)]
        diffs=[v['seconds'][name][k]-v['seconds']['base'][k] for v in rows]
        paired[k]=dict(delta_s=summary(diffs),faster=sum(t<0 for t in diffs),
                       median_delta_s=b['median']-a['median'],p95_delta_s=b['p95']-a['p95'])
    return dict(windows=len(rows),routes=len({v['route'] for v in rows}),timings=scopes,paired=paired)


def analysis(name):
    require(re.fullmatch('[a-z][a-z0-9_]*',name) and name not in ('cruise','base'),'invalid arm')
    sources={**PIN,Path(__file__):sha(Path(__file__))}
    for p,h in sources.items():
        require(sha(p)==h,'source changed '+str(p))
    score=read(OLD/'cruise/score47.json')
    verdict=read(OLD/'cruise/verdict.json')
    labels={w['key']:w for w in score['windows']}
    indexes={}
    for arm in ('cruise','base',name):
        f=(OLD if arm=='cruise' else RUN)/(arm+'-47.json')
        indexes[arm]=read(f)
        check_index(indexes[arm],labels,arm)
        sources[f]=sha(f)
    rows={}
    for k,w in labels.items():
        original=packet(OLD/'cruise',k,indexes['cruise'],w)
        m=original[0]
        require(w['result_sha256']==indexes['cruise']['records'][k] and w['seconds']==m['seconds'] and
                w['rgb_sha256']==m['rgb_sha256'] and w['input_sha256']==m['input_sha256']
                and (m['steps']==4)==(k in score['groups']['large']['keys']),k+' old score drift')
        row=dict(key=k,route=m['route'],cutoff=m['cutoff'],steps=m['steps'],history={},seconds={'cruise':m['seconds']})
        for arm in ('base',name):
            trial=packet(RUN/arm,k,indexes[arm],w)
            row[arm]=compare(trial,original)
            row['history'][arm]=check_history(trial[0])
            row['seconds'][arm]=trial[0]['seconds']
        rows[k]=row
    require(Counter(v['steps'] for v in rows.values())=={2:40,4:7},'sampling support')
    prefix_hits={arm:sum(v['history'][arm].get('prefix_hits',0) for v in rows.values())
                 for arm in ('base',name)}
    by=defaultdict(list)
    for v in rows.values():by[v['route']].append(v)
    days={r.split('|')[-1][:10] for r in by}
    require(len(by)==24 and len(days)==19,'route/date support')
    groups={g:aggregate([rows[k] for k in group['keys']],name) for g,group in score['groups'].items()}
    groups['two_steps']=aggregate([v for v in rows.values() if v['steps']==2],name)
    trips={k:aggregate(v,name) for k,v in sorted(by.items())}
    diff=np.array([t['paired']['total']['delta_s']['mean'] for t in trips.values()])
    samples=np.random.default_rng(17).choice(diff,(20000,len(diff))).mean(1)
    route_effect=dict(n=len(diff),faster=int((diff<0).sum()),mean_s=float(diff.mean()),
                      range95_s=np.quantile(samples,[.025,.975]).tolist(),seed=17,samples=len(samples))
    mismatches={arm:{v['key']:v[arm]['failed'] for v in rows.values() if v[arm]['failed']} for arm in ('base',name)}
    equivalent=not any(mismatches.values())
    quality=None
    if equivalent:
        curves=score['groups']['curves']
        right=score['groups']['large_right']
        quality=dict(origin='Frozen Cruise score. Only for identical outputs, without a new detector run.',
                     driving=verdict['groups']['all']['heading_and_positions_unchanged']['route_mean'],
                     curves=dict(images=curves['images'],yaw_deg=curves['angle']['tracking_mae_deg'],
                                 angle_count=curves['angle']['valid_windows'],outside=curves['late_outside']['mae']),
                     large_right={f:{k:right[f][k] for k in ('real','matched','strict','predicted')}
                                  for f in ('all_frames','late','end')})
    both=groups['all']['paired']['total']
    checks=dict(equivalent=equivalent,median_lower=both['median_delta_s']<0,p95_no_worse=both['p95_delta_s']<=0)
    return dict(arm=name,n=len(rows),routes=len(by),days=len(days),checks=checks,
                paired_pass=all(checks.values()),mismatches=mismatches,quality=quality,prefix_hits=prefix_hits,
                groups=groups,by_route=trips,route_effect=route_effect,windows=rows,
                sources={str(path.relative_to(ROOT)):h for path,h in sources.items()},
                scope='Seconds to CPU RGB plus stored detector and association costs. No preloading credit, '
                      'playback, disk output, scoring or browser. Only base and trial share this run. '
                      'Cruise has no separate first-frame timestamps. Timing percentiles weight windows '
                      'equally. Paired bootstrap uses equal route means on development data.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    report=analysis(args.name)
    dest=RUN/args.name/'audit.json'
    body=json.dumps(report,indent=2,allow_nan=False)+'\n'
    if args.check or dest.exists():
        require(dest.read_text()==body,'changed audit')
    else:
        with dest.open('x') as f:f.write(body)
    print('checks',report['checks'],'routes',report['route_effect'])
    for arm,v in report['groups']['all']['timings'].items():
        print(arm,v['seconds']['total'],'below 0.8s',v['below_800ms'])
    if not report['checks']['equivalent']:
        raise SystemExit('Non-identical predictions, cannot reuse Cruise quality scores.')


if __name__=='__main__':main()
