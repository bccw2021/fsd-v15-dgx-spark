"""CPU-only paired evaluation after each V4.1-B forecast has been sealed.

python3 -B -m V4.motion.metrics ARM --jobs 3 --wait 600
--partial scores the completed probes only. --check verifies saved evidence,
reusing image/flow/detector scores by pixel hash. --rescore recomputes them.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import math
from multiprocessing import get_context
from pathlib import Path
import re
import time

from V4.diagnose import score as a
from V4.diagnose import geometry
from V4.score import canonical, ready, write, ROOT, np, sha, require, read

RUN = ROOT / 'runs/v41b-motion-20261228'
A = ROOT / 'runs/v41-diagnose-20261228'
PINS = {
    A/'soft/score.json': '7d0faccc95a2936199e85c7029f84170ddbf0ac9a2b107bf975f6950a6c3ec54',
    A/'surface/score.json': 'a4f23cbaca24c3ce2c6c38b73d39991c76c05494ab91cfa1654a98ff6280726c',
    A/'soft/geometry.json': 'bee3ae66363604427b3e76e4b1e75350d8eea7b8c05df620b27a2630c755a5eb',
    A/'surface/geometry.json': '8035f39821911737f45650f8d21cefb5262714e8795606b48a7b86eaff724713',
}
REFERENCE_NAMES = ('soft', 'surface')
SIDES = (*REFERENCE_NAMES, 'trial')
PARTS = {'all_frames': (0,8), 'late': (4,8), 'end': (7,8)}
ANGLE_KEYS = ('tracking_mae_deg','observed_mae_deg','amplitude_deg','request_deg','last_gap_deg')


def table(score):
    return {w['key']:w for w in score['windows']}


def sources():
    paths = {**a.FIXED, **PINS}
    for p,h in paths.items():
        require(sha(p)==h, 'reference changed '+str(p))
    # Use A's exact raw RGB and detector implementation.
    for path in (a.__file__,geometry.__file__,__file__):
        p = Path(path).resolve()
        paths[p] = sha(p)
    return {str(p.relative_to(ROOT)):h for p,h in paths.items()}


def references():
    refs = {name:read(A/name/'score.json') for name in REFERENCE_NAMES}
    for name,s in refs.items():
        require(s['arm']==name and not s['partial'] and len(s['keys'])==47
                and s['keys']==refs['soft']['keys'], 'reference window list')
        for p,h in s['sources'].items():
            require(sha(ROOT/p)==h,'reference scorer changed '+p)
    return refs


def latency(meta):
    s = meta['seconds']
    extra = meta['intervention'].get('cpu_seconds',0.)
    require(math.isfinite(extra) and extra>=0 and 0<s['first4']<=s['total']<math.inf,
            'invalid measured latency')
    return dict(total=s['total']+extra,first4=s['first4']+extra,extra_cpu=extra,
                measured_without_extra=s['total'])


def receipt(folder,row):
    key = row['key']
    root = folder/key
    m = read(root/'result.json')
    require(sha(root/'result.json')==row['result_sha256'] and
            sha(root/'driver.json')==m['files41']['driver.json'],key+' changed receipt')
    driver = canonical(root/'driver.json')
    common = m['trace']['shared']
    require(m['key']==key and m['seed']==17 and m['noncausal'] is False and
            m['seconds']==row['seconds'] and m['history']==driver['history_ids'] and
            m['cutoff']==max(m['history'])==driver['cutoff_frame'] and
            common['same_storage'] and common['shared_sha256']==driver['shared']['sha256']
            ==common['feature_used'], key+' invalid history or shared encoding')
    return driver, m


def match_receipts(items):
    driver, ref = items['soft']
    for name,(d,m) in items.items():
        # canonical() strips the timestamp and request-local call numbers after
        # checking call order. All candidates, scores and selected index remain.
        require(d==driver and all(m[k]==ref[k] for k in (
            'route','cutoff','history','seed','steps','input_sha256','wide_sha256','target_c2w_m')),
            name+' driver or observations changed')
        require(all(m['trace'][k]==ref['trace'][k] for k in (
            'camera_hashes','noise_sha256','clip_sha256','target_c2w_m','method'))
            and all(m['trace']['shared'][k]==ref['trace']['shared'][k] for k in
                    ('depth_sha256','shared_sha256','same_storage','feature_used')),
            name+' camera, UVE or sampler drift')


def _worker(directory,models):
    # Only runs inside a spawned CPU scoring worker, never in the GPU process.
    a.RUN = directory
    if models is not None:
        a.init_models(*models)


def _cache(meta,choices):
    cache={}
    for stage in a.STAGES:
        for w in choices:
            s=w['stages'][stage]
            if s['sha256']==meta[stage+'_sha256']:
                cache[stage]=s
                break
    return cache


def evaluate(args,refs,sources_map,path):
    arm = args.arm
    base = RUN/arm
    ref,truth = read(a.REF),read(a.TRUTH)
    require(dict(truth['model'],threads=2)==ref['detector'] and truth['side']=='truth','truth labels')
    for s in refs.values():
        require(all(s[f]==ref[f] for f in ('detector','environment','lpips')), 'scorer identity')
    shots = table(ref)
    angles = {w['key']:w['flow']['real']['angles_deg'] for w in read(a.METRICS)['windows']}
    keys=refs['soft']['keys']
    require(len(set(keys))==47 and set(keys)==set(shots)==set(angles), 'window list')
    cached = [table(s) for s in refs.values()]
    if args.check:
        previous=read(path)
        require(previous['sources']==sources_map and previous['arm']==arm,'evaluation provenance')
        cached=[table(previous)]
    if args.rescore:
        cached=[]
    deadline=time.monotonic()+args.wait
    if args.partial:
        if args.check:
            keys=previous['keys']
        else:
            while not any((base/k/'result.json').is_file() for k in keys):
                a.pause(deadline,'no probes')
            keys=[k for k in keys if (base/k/'result.json').is_file()]
    require(keys and set(keys)<=set(shots), 'invalid keys')
    models = None if args.check and not args.rescore else (ref['environment'],ref['lpips'],ref['detector'])
    values={}
    with ProcessPoolExecutor(max_workers=args.jobs,mp_context=get_context('spawn'),
                             initializer=_worker,initargs=(RUN,models)) as pool:
        pending=[]
        for key in ready(base,keys,deadline):
            m=read(base/key/'result.json')
            cache=_cache(m,[c[key] for c in cached])
            require(models is not None or len(cache)==len(a.STAGES), 'check cannot reuse changed pixels')
            pending.append(pool.submit(a.score_window,arm,shots[key],truth['windows'][key],angles[key],cache))
        for task in as_completed(pending):
            w=task.result()
            values[w['key']]=w
            print(arm,len(values),'/',len(keys),w['key'],
                  [w['stages'][s]['vehicle'][-1]['matched'] for s in a.STAGES],flush=True)
    rows=[values[k] for k in keys]
    if not args.partial:
        while not (base/'index.json').is_file():
            a.pause(deadline,'no manifest')
        require(read(base/'index.json')['records']=={w['key']:w['result_sha256'] for w in rows},
                'capture manifest mismatch')
    for w in rows:
        k=w['key']
        selections={name:receipt(A/name,table(s)[k]) for name,s in refs.items()}
        match_receipts(dict(selections,trial=receipt(base,w)))
    groups={name:a.summarize([w for w in rows if w['key'] in g['keys']])
            for name,g in refs['soft']['groups'].items() if set(keys).intersection(g['keys'])}
    legacy=None if args.partial else a.gates(groups,ref['groups']['all']['images'])
    return dict(arm=arm,partial=args.partial,keys=keys,groups=groups,windows=rows,
                gates=legacy,gates_scope='V4.1-A vs Stream only. See compare.json for B vs A.',
                sources=sources_map,environment=ref['environment'],lpips=ref['lpips'],
                detector=ref['detector'],pattern_order=list(a.STAGES),protocol=ref['protocol'])


def distribution(values):
    med,upper=np.percentile(values,[50,95])
    return dict(median=float(med),p95=float(upper))


def counts(clips,start,end):
    frames=[f for w in clips for f in w['vehicle'][start:end]]
    c=a.cars.aggregate(frames)
    strict=sum(p['overlap']>=.60 for f in frames for p in f['pairs'])
    return {**{k:c[k] for k in ('real','predicted','matched','extra','precision','recall')},
            'strict':strict,'strict_recall':strict/c['real'] if c['real'] else None,
            'strict_precision':strict/c['predicted'] if c['predicted'] else None}


def paired_angles(clips,common):
    valid=[w for w in clips if w['key'] in common]
    paired=a.old.paired(valid,lambda w:w['stats'])
    return dict(valid_windows=len(valid),valid_routes=paired['valid_routes'],
                **(paired['route_mean'] or dict.fromkeys(ANGLE_KEYS)))


def summarize(clips,common):
    images=a.old.paired(clips,lambda r:r['images']['mean'])
    delay={s:distribution([r['latency_s'][s] for r in clips]) for s in clips[0]['latency_s']}
    delay['within_08s']=sum(w['latency_s']['total']<=.8 for w in clips)
    return dict(images=images['route_mean'],angle=paired_angles(clips,common),
                failed_angles=[w['key'] for w in clips if w['stats'] is None],
                latency_s=delay,**{p:counts(clips,*span) for p,span in PARTS.items()},
                series=[counts(clips,i,i+1) for i in range(8)])


def transition(pairs,start,end):
    before,after=set(),set()
    for w in pairs:
        for ids,side in ((before,'soft'),(after,'trial')):
            for i in range(start,end):
                ids.update((w['key'],i,p['real_index']) for p in w[side]['vehicle'][i]['pairs'])
    return dict(kept=len(before&after),lost=len(before-after),gained=len(after-before),
                delta=len(after)-len(before))


def paired_group(items):
    common=[w['key'] for w in items if all(w[n]['stats'] is not None for n in ('trial','soft'))]
    # The supplementary surface result uses its own intersection with this common set.
    paired={}
    for name in SIDES:
        clips=[w[name] for w in items]
        valid=[w['key'] for w in clips if w['stats'] is not None and w['key'] in common]
        paired[name]=summarize(clips,valid)
    return dict(windows=len(items),routes=len({w['route'] for w in items}),common_keys=common,
                transition={p:transition(items,*span) for p,span in PARTS.items()},**paired)


def compare(score,refs,geo,base):
    tables={n:table(r) for n,r in refs.items()}
    tables['trial']=table(score)
    items=[]
    for key in score['keys']:
        trial=tables['trial'][key]
        frames=geo['windows'][key]['frames']
        raw=[f['raw_frame'] for f in frames]
        require(raw==[trial['cutoff']+2*i for i in range(1,9)],key+' raw frames')
        pair=dict(key=key,route=trial['route'],cutoff=trial['cutoff'],raw_frame_indices=raw,
                  alignment_ms=[f['alignment_ms'] for f in frames],request_deg=trial['request_deg'])
        for name in SIDES:
            w=tables[name][key]
            require(all(w[k]==trial[k] for k in ('truth_boxes','truth_sha256','route','input_sha256',
                                                'cutoff','request_deg','steps')),key+' target drift')
            rgb=w['stages']['rgb']
            folder=base if name=='trial' else A/name
            m=read(folder/key/'result.json')
            pair[name]=dict(key=key,route=w['route'],stats=rgb['stats'],images=rgb['images'],
                            vehicle=rgb['vehicle'],angles_deg=rgb['flow']['angles_deg'],
                            latency_s=latency(m),result_sha256=w['result_sha256'])
        pair['transition']={p:transition([pair],*span) for p,span in PARTS.items()}
        items.append(pair)
    groups={name:paired_group([w for w in items if w['key'] in g['keys']])
            for name,g in score['groups'].items()}
    for key in ('curve-14','curve-15'):
        groups[key]=paired_group([w for w in items if w['key']==key])
    by_route={r:paired_group([w for w in items if w['route']==r])
              for r in sorted({w['route'] for w in items})}
    require(len(items)==47 and len(by_route)==24 and len({r.split('|')[1][:10] for r in by_route})==19,
            'route coverage changed')
    for name,s in {**refs,'trial':score}.items():
        for g,old in s['groups'].items():
            values=groups[g][name]
            ref=old['stages']['rgb']
            require(values['images']==ref['images'] and all(
                values[p][k]==ref[p][k] for p in PARTS for k in ('real','predicted','matched','strict','extra')),
                'summary mismatch '+name+'/'+g)
    return dict(arm=score['arm'],groups=groups,by_route=by_route,windows=items,
        sources={**score['sources'],**{str((base/f).relative_to(ROOT)):sha(base/f)
                                       for f in ('score.json','geometry.json','index.json')}},
        verified=dict(driver_candidates_scores_selected_camera=True,shared_encoding=True,
                      history_noise_steps=True,all_raw_frames=376),
        protocol=['All eight future outputs, excluding frame zero. Counts pooled by frame.',
                  'Trial and soft angle means use common tracked windows, then equal trips. Surface excludes any further tracking failures.',
                  'Latency in seconds to CPU, plus intervention.cpu_seconds for offline auxiliary work. P95 via linear interpolation.',
                  'IoU >=0.50, strict >=0.60 using the same greedy one-to-one matches. Detector boxes are not identity labels.',
                  'Transitions compare matched real indices within each frame, never across frames.'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('arm')
    p.add_argument('--jobs',type=int,default=3)
    p.add_argument('--wait',type=int,default=0)
    p.add_argument('--partial',action='store_true')
    p.add_argument('--check',action='store_true')
    p.add_argument('--rescore',action='store_true')
    args=p.parse_args()
    require(re.fullmatch('[a-z0-9_]+',args.arm) and args.jobs>0 and args.wait>=0,'invalid options')
    folder=RUN/args.arm
    path=folder/('score.partial.json' if args.partial else 'score.json')
    pins=sources()
    refs=references()
    result=evaluate(args,refs,pins,path)
    require(sources()==pins,'scorer changed while running')
    write(path,result,args.check)
    print(path,flush=True)
    if args.partial:
        return
    dest=folder/'geometry.json'
    geo=read(dest) if args.check and not args.rescore else geometry.analyze(folder)
    require(geo['complete'] and geo['arm']==args.arm and set(geo['keys'])==set(result['keys'])
            and all(sha(ROOT/k)==v for k,v in geo['sources'].items()),'geometry audit')
    write(dest,geo,args.check)
    paired=compare(result,refs,geo,folder)
    write(folder/'compare.json',paired,args.check)
    for n in SIDES:
        g=paired['groups']['all'][n]
        print(n, 'end / late', g['end']['matched'],g['late']['matched'],
              g['images'],g['angle'],g['latency_s']['total'])


if __name__=='__main__':
    main()
