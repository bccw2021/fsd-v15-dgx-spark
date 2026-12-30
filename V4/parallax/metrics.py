"""V4.1-C CPU audit against frozen B, after publication of each forecast.

python3 -B -m V4.parallax.metrics ARM --partial --jobs 2
python3 -B -m V4.parallax.metrics ARM --jobs 3 --wait 600
python3 -B -m V4.parallax.metrics ARM --check --rescore --jobs 4

Only the CPU scoring process reads the future images and vehicle labels.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import re
import time

from V4.motion import metrics as b
from V4.diagnose import score as a, geometry
from V4.score import ROOT, ready, write, sha, require, read

RUN = ROOT / 'runs/v41c-depth-20261230'
BASE = ROOT / 'runs/v41b-motion-20261228/stabilize_wide'
PINS = {
    BASE/'score.json': '927af8877ea287a571c2a37107e53c9fc9dd14c65c11bff3e16393e7e73bef86',
    BASE/'geometry.json': '5c0470a5f788bd2b5cc1d7956548d2143e3b5c57272f6c9e61b4a9ce71a89d83',
    BASE/'index.json': '5ebea81dd7d47a1276788c977087ef4d2ac2cc3ce70c1919eed59861e42b31dd',
}
SIDES = ('base','trial')
PARTS = b.PARTS
ROAD = {'all':(0,8),'late':(4,8),'end':(7,8)}


def sources():
    for path,h in PINS.items():
        require(sha(path)==h,'changed V4.1-B reference '+str(path))
    files = {str(p.relative_to(ROOT)):h for p,h in PINS.items()}
    files.update(read(BASE/'score.json')['sources'])
    files.update(read(BASE/'geometry.json')['sources'])
    files.update(read(BASE/'index.json')['code41'])
    files[str(Path(__file__).resolve().relative_to(ROOT))] = sha(Path(__file__))
    for name,h in files.items():
        require(sha(ROOT/name)==h,'changed scoring source '+name)
    return files


def check_pair(previous,current):
    driver,ref = previous
    actual,m = current
    key = ref['key']
    # The driver has already had its execution-local call IDs checked by b.receipt.
    require(driver==actual and all(m[k]==ref[k] for k in (
        'key','route','cutoff','history','input_sha256','wide_sha256','seed',
        'target_c2w_m','source_record')),key+' driver, source or input drift')
    require(all(m['trace'][k]==ref['trace'][k] for k in (
        'camera_hashes','noise_sha256','clip_sha256','target_c2w_m'))
        and all(m['trace']['shared'][k]==ref['trace']['shared'][k] for k in
                ('depth_sha256','shared_sha256','same_storage','feature_used')),
        key+' camera, noise, CLIP or UVE drift')
    require(type(m['steps']) is int and m['steps']>0,key+' invalid step count')


def score_window(arm,ref,real,angles,cache):
    """Use B labels, predictions and provenance. Step counts are allowed to change."""
    key=ref['key']
    folder=RUN/arm
    root=folder/key
    m=read(root/'result.json')
    h=sha(root/'result.json')
    require(m['arm41']==arm and m['key']==key,key+' wrong capture')
    check_pair(b.receipt(BASE,ref),b.receipt(folder,dict(key=key,seconds=m['seconds'],result_sha256=h)))
    require(m['source_record']==sha(a.STREAM/key/'result.json'),key+' stream manifest')
    require(all(sha(root/f)==m['files41'][f] for f in
                ('draft.npy','rgb.npy','wan.npy','projection.npz','driver.json')),key+' files')
    truth=a.pixels(a.JOINT/'truth'/(key+'.npy'))
    labels=real['frames']
    require(real['digest']==ref['truth_sha256']==a.digest(truth) and len(labels)==8
            and labels==ref['truth_boxes'] and ref['input_sha256']==a.digest(truth[0])
            and real['route']==ref['route'] and sha(a.REFERENCE/key/'masks.npz')==ref['mask_sha256'],
            key+' truth or region mask changed')
    masks=a.turn.masks(a.REFERENCE/key,'anchor')
    stages={}
    for stage in a.STAGES:
        x=a.pixels(root/(stage+'.npy'))
        pixel_hash=a.digest(x)
        require(pixel_hash==m[stage+'_sha256'],key+' '+stage+' pixel digest')
        old=cache.get(stage)
        if old is not None and pixel_hash==old['sha256']:
            images,pred,flow=(old[k] for k in ('images','predictions','flow'))
        else:
            images=a.measure_images(x,truth,a.replay,a.lp)
            pred=[a.detector(frame) for frame in x[1:]]
            flow=a.track.measure(x)
        stats=a.tracking(flow,ref['request_deg'],angles)
        vehicles=[a.cars.frame(key,i,truth[i],x[i],labels[i-1],pred[i-1],masks['outside'][i-1])
                  for i in range(1,9)]
        for boxes,detected,v in zip(labels,pred,vehicles,strict=True):
            require(a.assign(boxes,detected)==v['pairs'],key+' independent IoU')
        stages[stage]=dict(sha256=pixel_hash,images=images,predictions=pred,vehicle=vehicles,
                           flow=flow,stats=stats,outside=a.turn.regions({'trial':x},truth,**masks))
        if pixel_hash==ref['stages'][stage]['sha256']:
            require(stages[stage]==ref['stages'][stage],key+' changed score for identical pixels')
    base=ref['stages']['rgb']
    return dict(key=key,route=m['route'],cutoff=m['cutoff'],steps=m['steps'],
                request_deg=ref['request_deg'],input_sha256=m['input_sha256'],
                truth_sha256=real['digest'],result_sha256=h,mask_sha256=ref['mask_sha256'],
                baseline_stats=base['stats'],seconds=m['seconds'],truth_boxes=labels,stages=stages,
                transitions=a.transitions(labels,stages,base['vehicle']))


def evaluate(args,ref,pins,path):
    arm=args.arm
    folder=RUN/arm
    truth=read(a.TRUTH)
    require(dict(truth['model'],threads=2)==ref['detector'] and truth['side']=='truth','truth labels')
    shots=b.table(ref)
    angles={w['key']:w['flow']['real']['angles_deg'] for w in read(a.METRICS)['windows']}
    keys=ref['keys']
    require(len(keys)==47 and set(keys)==set(shots)==set(angles) and not ref['partial'],'window list')
    require(read(BASE/'index.json')['records']=={k:w['result_sha256'] for k,w in shots.items()},
            'B manifest mismatch')
    deadline=time.monotonic()+args.wait
    cached=shots
    if args.check:
        previous=read(path)
        require(previous['sources']==pins and previous['arm']==arm,'evaluation provenance')
        cached=b.table(previous)
    if args.partial:
        if args.check:
            keys=previous['keys']
        else:
            while not any((folder/k/'result.json').is_file() for k in keys):
                a.pause(deadline,'no probes')
            keys=[k for k in keys if (folder/k/'result.json').is_file()]
    require(keys and set(keys)<=set(shots),'invalid keys')
    models=None if args.check and not args.rescore else (ref['environment'],ref['lpips'],ref['detector'])
    values={}
    with ProcessPoolExecutor(max_workers=args.jobs,mp_context=get_context('spawn'),
                             initializer=b._worker,initargs=(RUN,models)) as pool:
        pending=[]
        for key in ready(folder,keys,deadline):
            meta=read(folder/key/'result.json')
            cache={} if args.rescore else b._cache(meta,[cached[key]])
            require(models is not None or len(cache)==len(a.STAGES),'check cannot reuse changed pixels')
            pending.append(pool.submit(score_window,arm,shots[key],truth['windows'][key],angles[key],cache))
        for task in as_completed(pending):
            row=task.result()
            values[row['key']]=row
            print(arm,len(values),'/',len(keys),row['key'],
                  [row['stages'][s]['vehicle'][-1]['matched'] for s in a.STAGES],flush=True)
    rows=[values[k] for k in keys]
    if not args.partial:
        while not (folder/'index.json').is_file():
            a.pause(deadline,'no manifest')
        require(read(folder/'index.json')['records']=={w['key']:w['result_sha256'] for w in rows},
                'capture manifest mismatch')
    groups={name:a.summarize([w for w in rows if w['key'] in g['keys']])
            for name,g in ref['groups'].items() if set(keys).intersection(g['keys'])}
    return dict(arm=arm,partial=args.partial,keys=keys,groups=groups,windows=rows,
                sources=pins,environment=ref['environment'],lpips=ref['lpips'],
                detector=ref['detector'],pattern_order=list(a.STAGES),protocol=ref['protocol'],
                transition_baseline='V4.1-B stabilize_wide RGB')


def box_bins(box):
    l,_,r,_=box['xyxy']
    require(0<=l<r<=448,'bad box bounds')
    return dict(edge=l<=40 or r>=408,small=r-l<=24)


def transitions(items,start,end,subset=None):
    """Keep each reference box's identity local to one frame and window."""
    counts=dict(real=0,base=0,trial=0,kept=0,lost=0,gained=0)
    for w in items:
        for i in range(start,end):
            truth=w['truth_boxes'][i]
            allowed={j for j,box in enumerate(truth) if subset is None or box_bins(box)[subset]}
            ids=[]
            for name in SIDES:
                f=w[name]['vehicle'][i]
                matched={p['real_index'] for p in f['pairs']}
                require(len(matched)==f['matched'] and len(truth)==f['real']
                        and all(0<=j<f['real'] for j in matched),'duplicate or unpaired detection')
                ids.append(matched & allowed)
            x,y=ids
            counts['real']+=len(allowed)
            counts['base']+=len(x)
            counts['trial']+=len(y)
            counts['kept']+=len(x&y)
            counts['lost']+=len(x-y)
            counts['gained']+=len(y-x)
    counts['delta']=counts['trial']-counts['base']
    return counts


def paired_counts(items):
    return {name:{p:transitions(items,*span,subset) for p,span in PARTS.items()}
            for name,subset in [('transition',None),('edge','edge'),('small','small')]}


def paired_group(items,geos):
    common=[w['key'] for w in items if all(w[n]['stats'] is not None for n in SIDES)]
    result=dict(windows=len(items),routes=len({w['route'] for w in items}),common_keys=common,
                **paired_counts(items))
    for name in SIDES:
        clips=[w[name] for w in items]
        result[name]=b.summarize(clips,common)
        result[name]['road']={k:geometry.aggregate([f['rgb']['road'] for w in items
                              for f in geos[name]['windows'][w['key']]['frames'][s:e]])
                              for k,(s,e) in ROAD.items()}
    return result


def same_reference(prev,cur):
    # The in-memory tracker emits tuples. JSON round trips give lists.
    # Compare coordinates exactly, preserving order and every mask.
    a,b=prev['refs']['road'],cur['refs']['road']
    return (all(prev[k]==cur[k] for k in ('raw_frame','alignment_ms','camera_xy_m','camera_yaw_deg'))
            and all(a[k]==b[k] for k in ('mask_sha','candidates'))
            and [tuple(p) for p in a['points']]==[tuple(p) for p in b['points']])


def compare(score,ref,geo,folder):
    tables={'base':b.table(ref),'trial':b.table(score)}
    geos={'base':read(BASE/'geometry.json'),'trial':geo}
    items=[]
    for key in score['keys']:
        trial=tables['trial'][key]
        frames=geo['windows'][key]['frames']
        original=geos['base']['windows'][key]['frames']
        raw=[f['raw_frame'] for f in frames]
        require(raw==[trial['cutoff']+2*i for i in range(1,9)],key+' raw frames')
        for prev,cur in zip(original,frames,strict=True):
            require(same_reference(prev,cur),key+' geometry reference drift')
        pair=dict(key=key,route=trial['route'],cutoff=trial['cutoff'],raw_frame_indices=raw,
                  alignment_ms=[f['alignment_ms'] for f in frames],request_deg=trial['request_deg'],
                  truth_boxes=trial['truth_boxes'])
        for name in SIDES:
            w=tables[name][key]
            require(all(w[k]==trial[k] for k in ('truth_boxes','truth_sha256','route','input_sha256',
                                                'cutoff','request_deg')),key+' target drift')
            rgb=w['stages']['rgb']
            src=folder if name=='trial' else BASE
            m=read(src/key/'result.json')
            require(sha(src/key/'result.json')==w['result_sha256'],key+' changed receipt')
            pair[name]=dict(key=key,route=w['route'],stats=rgb['stats'],images=rgb['images'],
                            vehicle=rgb['vehicle'],angles_deg=rgb['flow']['angles_deg'],
                            latency_s=b.latency(m),steps=w['steps'],result_sha256=w['result_sha256'])
        pair.update(paired_counts([pair]))
        items.append(pair)
    groups={name:paired_group([w for w in items if w['key'] in g['keys']],geos)
            for name,g in score['groups'].items()}
    for key in ('curve-14','curve-15','curve-18','curve-22'):
        groups[key]=paired_group([w for w in items if w['key']==key],geos)
    by_route={r:paired_group([w for w in items if w['route']==r],geos)
              for r in sorted({w['route'] for w in items})}
    require(len(items)==47 and len(by_route)==24 and len({r.split('|')[1][:10] for r in by_route})==19,
            'route coverage changed')
    for name,s in zip(SIDES,(ref,score),strict=True):
        for g,old in s['groups'].items():
            values=groups[g][name]
            baseline=old['stages']['rgb']
            require(values['images']==baseline['images'] and all(
                values[p][k]==baseline[p][k] for p in PARTS for k in ('real','predicted','matched','strict','extra')),
                'summary mismatch '+name+'/'+g)
    return dict(arm=score['arm'],groups=groups,by_route=by_route,windows=items,
        sources={**score['sources'],**{str((folder/f).relative_to(ROOT)):sha(folder/f)
                                       for f in ('score.json','geometry.json','index.json')}},
        verified=dict(driver_candidates_scores_selected_camera=True,shared_encoding=True,
                      history_noise=True,all_raw_frames=376),
        steps_changed=[w['key'] for w in items if w['base']['steps']!=w['trial']['steps']],
        protocol=['All eight future outputs, excluding frame zero. Counts pooled by frame.',
                  'Common tracked windows for both angles. Equal trips for image and angle summaries.',
                  'Latency in seconds to CPU, plus intervention.cpu_seconds for auxiliary work. Use interleaved replays to assess speed.',
                  'Greedy one-to-one detection matches at IoU >=0.50. Strict threshold >=0.60.',
                  'Edge: left <=40 or right >=408 px. Small: width <=24 px. Same truth frame, subsets can overlap.',
                  'Image position and box width are proxies only. No verified distance, heading or identity labels.',
                  'Road stats use the same real points and masks. Common point subsets are within-arm across stages only.'])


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
    ref=read(BASE/'score.json')
    result=evaluate(args,ref,pins,path)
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
    paired=compare(result,ref,geo,folder)
    write(folder/'compare.json',paired,args.check)
    g=paired['groups']['all']
    for n in SIDES:
        print(n,'end / late',g[n]['end']['matched'],g[n]['late']['matched'],
              g[n]['images'],g[n]['angle'],g[n]['latency_s']['total'])
    print('end edge / small',g['edge']['end'],g['small']['end'])


if __name__=='__main__':
    main()
