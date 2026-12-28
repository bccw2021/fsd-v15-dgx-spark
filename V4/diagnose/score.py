"""V4.1-A CPU score. Use --partial for probes, --check for audit, --rescore to repeat inference.

Example: python3 -B -m V4.diagnose.score baseline --jobs 3 --wait 1800
No scorer is imported by the inference process. Frames 1..8 only. Wan is
a parallel decode of the proposal latent, never an input to the RGB path.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import math
from multiprocessing import get_context
from pathlib import Path
import platform
import re
from statistics import mean
import time

from V4.score import (ROOT, JOINT, REFERENCE, TRUTH, cars, digest, group,
                      measure_images, np, old, pause, pixels, prior, read, require,
                      sha, tracking, turn, vehicle_detector, write)
from V3.official.score_audit import assign, overlap

RUN = ROOT / 'runs/v41-diagnose-20261228'
STREAM = ROOT / 'runs/v4-stream-20261221/fast'
REF = ROOT / 'runs/v4-recover-20261214/cruise/score47.json'
METRICS = REFERENCE / 'metrics.json'
STAGES = ('draft', 'wan', 'rgb')
FIXED = {REF: 'a88bb1bb174a39e0c70e1f96c63aff29d0b265fd262318a1500493f923cf0d78',
         TRUTH: prior.FROZEN[TRUTH], METRICS: prior.FROZEN[METRICS]}


def diagnose_box(real, predictions, matched):
    """Only matched centers are pooled. A nearby unmatched box can be another car."""
    best_iou, _, best = max(((overlap(real, p), -j, j) for j, p in enumerate(predictions)),
                            default=(0., 0, None))
    status = ('matched' if matched is not None else 'no_detection' if best is None
              else 'conflict' if best_iou >= .50 else 'near' if best_iou >= .30
              else 'weak' if best_iou > 0 else 'disjoint')
    idx = matched if matched is not None else best if best_iou > 0 else None
    out = dict(status=status, best_iou=best_iou, candidate=idx)
    if idx is not None:
        a,b,c,d = real['xyxy']
        x,y,u,v = predictions[idx]['xyxy']
        dx,dy = (x+u-a-c)/2, (y+v-b-d)/2
        out.update(dx_px=dx, dy_px=dy, center_px=math.hypot(dx,dy),
                   area_ratio=(u-x)*(v-y)/((c-a)*(d-b)))
    return out


def transitions(truth_boxes, stages, reference):
    """Each bit concerns the SAME reference box at the SAME instant. No identity assumptions."""
    rows = []
    for i, boxes in enumerate(truth_boxes):
        indices = {s:{p['real_index']:p['pred_index'] for p in stages[s]['vehicle'][i]['pairs']}
                   for s in STAGES}
        baseline = {p['real_index'] for p in reference[i]['pairs']}
        frame = []
        for j, box in enumerate(boxes):
            pattern = ''.join('1' if j in indices[s] else '0' for s in STAGES)
            details = {s:diagnose_box(box, stages[s]['predictions'][i], indices[s].get(j))
                       for s in STAGES}
            frame.append(dict(real_index=j, pattern=pattern, baseline=j in baseline, **details))
        rows.append(dict(t_ds=i+1, boxes=frame))
    return rows


def count_boxes(rows, start=0, end=8):
    boxes = [b for w in rows for f in w['transitions'][start:end] for b in f['boxes']]
    patterns = Counter(b['pattern'] for b in boxes)
    out = dict(real=len(boxes), patterns={f'{i:03b}':patterns[f'{i:03b}'] for i in range(8)})
    for x,y in [('draft','wan'),('draft','rgb'),('wan','rgb'),('baseline','rgb')]:
        pairs = [(b['baseline'] if x=='baseline' else b[x]['status']=='matched',
                  b[y]['status']=='matched') for b in boxes]
        out[x+'_vs_'+y] = dict(lost=pairs.count((True,False)), gained=pairs.count((False,True)),
                               kept=pairs.count((True,True)), neither=pairs.count((False,False)))
    for stage in STAGES:
        matched = [b[stage]['center_px'] for b in boxes if b[stage]['status']=='matched']
        out[stage] = dict(status=dict(Counter(b[stage]['status'] for b in boxes)),
                          matched_center_mae_px=mean(matched) if matched else None)
    return out


def summarize(rows):
    stages = {}
    for s in STAGES:
        values = [dict(key=w['key'], route=w['route'], seconds=w['seconds'],
                       anchor_stats=w['baseline_stats'], **w['stages'][s]) for w in rows]
        stages[s] = group(values)
        # No separate latency is attributed to intermediate views.
        stages[s].pop('latency_s')
    tr = dict(all_frames=count_boxes(rows), late=count_boxes(rows,4), end=count_boxes(rows,7),
              series=[dict(t_ds=i+1, **count_boxes(rows,i,i+1)) for i in range(8)])
    for s in STAGES:
        for part in ('all_frames','late','end'):
            n = tr[part][s]['status'].get('matched',0)
            require(stages[s][part]['matched']==n, f'{s} {part} match mismatch')
    return dict(windows=len(rows), routes=len({w['route'] for w in rows}),
                keys=[w['key'] for w in rows], stages=stages, transitions=tr)


def gates(groups, reference):
    rgb = groups['all']['stages']['rgb']
    right = groups['large_right']['stages']['rgb']
    require((rgb['end']['real'], rgb['late']['real'], right['end']['real'],
             right['late']['real']) == (170,683,14,60), 'fixed sample changed')
    checks = dict(end=rgb['end']['matched']>55, late=rgb['late']['matched']>277,
                  strict=rgb['end']['strict']>=47, right_end=right['end']['matched']>=8,
                  right_late=right['late']['matched']>=35,
                  lpips=rgb['images']['lpips']<=reference['lpips'],
                  ssim=rgb['images']['ssim']>=reference['ssim'])
    return dict(image_vehicle_checks=checks, image_vehicle_pass=all(checks.values()),
                requires_separate_driver_camera_audit=True)


def init_models(env, version, info):
    global replay, track, lp, detector
    replay, track = old.metrics()
    track.cv2.setNumThreads(1)
    lp, actual = old.perceptual()
    detector = vehicle_detector.Detector(threads=2)
    e = dict(device='CPU',python=platform.python_version(),numpy=np.__version__,
             torch=replay.torch.__version__,opencv=track.cv2.__version__)
    require(env==e and actual==version and lp is not None and detector.info==info, 'model drift')


def score_window(arm, row, real, angles, cache):
    key = row['key']
    root = RUN/arm/key
    m = read(root/'result.json')
    ref = read(STREAM/key/'result.json')
    require(m['arm41']==arm and m['seed']==17 and not m['noncausal']
            and m['source_record']==sha(STREAM/key/'result.json')
            and all(m[f]==row[f] for f in ('route','cutoff','key','input_sha256'))
            and all(m[f]==ref[f] for f in ('history','wide_sha256','steps','target_c2w_m'))
            and all(m['trace'][f]==ref['trace'][f] for f in ('camera_hashes','noise_sha256','clip_sha256'))
            and max(m['history'])==m['cutoff'], key+' changed conditions')
    require(all(sha(root/f)==m['files41'][f] for f in
                ('draft.npy','rgb.npy','wan.npy','projection.npz','driver.json')), key+' files')
    truth = pixels(JOINT/'truth'/(key+'.npy'))
    labels = real['frames']
    require(real['digest']==row['truth_sha256']==digest(truth) and len(labels)==8
            and row['input_sha256']==digest(truth[0]) and real['route']==row['route']
            and sha(REFERENCE/key/'masks.npz')==row['mask_sha256'], key+' truth')
    masks = turn.masks(REFERENCE/key,'anchor')
    stages = {}
    for stage in STAGES:
        x = pixels(root/(stage+'.npy'))
        h = digest(x)
        require(h==m[stage+'_sha256'],key+' '+stage+' pixels')
        if arm=='baseline' and stage!='wan':
            require(h==ref[stage+'_sha256'],key+' baseline')
        source = cache.get(stage, {})
        if h==source.get('sha256'):
            images, predictions, flow = (source[f] for f in ('images','predictions','flow'))
        else:
            images = measure_images(x,truth,replay,lp)
            predictions = [detector(frame) for frame in x[1:]]
            flow = track.measure(x)
        stats = tracking(flow, row['request_deg'], angles)
        vehicles = [cars.frame(key,i,truth[i],x[i],labels[i-1],predictions[i-1],
                               masks['outside'][i-1]) for i in range(1,9)]
        for boxes, detected, v in zip(labels,predictions,vehicles,strict=True):
            require(assign(boxes,detected)==v['pairs'],key+' independent IoU')
        if stage=='rgb' and h==row['rgb_sha256']:
            require(vehicles==row['vehicle'] and predictions==row['predictions']
                    and images==row['images'],key+' sealed RGB drift')
        stages[stage] = dict(sha256=h, images=images, predictions=predictions, vehicle=vehicles,
                             flow=flow, stats=stats, outside=turn.regions({'trial':x},truth,**masks))
    return dict(key=key, route=m['route'], cutoff=m['cutoff'], steps=m['steps'],
                request_deg=row['request_deg'], input_sha256=m['input_sha256'],
                truth_sha256=real['digest'], result_sha256=sha(root/'result.json'),
                mask_sha256=row['mask_sha256'], baseline_stats=row['stats'], seconds=m['seconds'],
                truth_boxes=labels, stages=stages, transitions=transitions(labels,stages,row['vehicle']))


def evaluate(args, out):
    arm = args.arm
    deadline = time.monotonic()+args.wait
    fixed = {**FIXED, Path(__file__).resolve():sha(Path(__file__))}
    sources = {str(path.relative_to(ROOT)):h for path,h in fixed.items()}
    require(all(sha(p)==h for p,h in fixed.items()),'source drift')
    ref = read(REF)
    truth = read(TRUTH)
    require(dict(truth['model'],threads=2)==ref['detector'] and truth['side']=='truth','labels')
    sealed = {w['key']:w for w in ref['windows']}
    angles = {w['key']:w['flow']['real']['angles_deg'] for w in read(METRICS)['windows']}
    folder = RUN/arm
    keys = sorted(ref['keys'], key=lambda k:k!='curve-15')
    cache = {}
    if args.check and not args.rescore:
        prev = read(out)
        require(prev['sources']==sources and prev['arm']==arm,'score provenance')
        cache = {w['key']:w['stages'] for w in prev['windows']}
    elif arm!='baseline' and not args.rescore and (RUN/'baseline/score.json').exists():
        prev = read(RUN/'baseline/score.json')
        if prev['sources']==sources and prev['arm']=='baseline':
            cache = {w['key']:w['stages'] for w in prev['windows']}
    if args.partial:
        keys = [k for k in keys if (folder/k/'result.json').is_file() and (not args.check or k in read(out)['keys'])]
        require(keys,'no windows to score')
    values = {}
    check_only = args.check and not args.rescore
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context('spawn'),
                             initializer=None if check_only else init_models,
                             initargs=(ref['environment'],ref['lpips'],ref['detector'])) as pool:
        pending = []
        for key in keys:
            while not (folder/key/'result.json').is_file():
                pause(deadline, 'awaiting '+key)
            pending.append(pool.submit(score_window,arm,sealed[key],truth['windows'][key],angles[key],
                                       cache.get(key,{})))
        for job in as_completed(pending):
            value = job.result()
            values[value['key']] = value
            print(arm,len(values),'/',len(keys),value['key'],
                  [value['stages'][s]['vehicle'][-1]['matched'] for s in STAGES], flush=True)
    rows = [values[k] for k in keys]
    if not args.partial:
        while not (folder/'index.json').is_file():
            pause(deadline,'missing index')
        require(read(folder/'index.json')['records']=={w['key']:w['result_sha256'] for w in rows},
                'capture manifest mismatch')
    sets = {k:set(ref['groups'][k]['keys']) for k in ('all','original','curves','large_right')}
    sets['other_curves'] = sets['curves']-sets['large_right']
    groups = {n:summarize([w for w in rows if w['key'] in ids])
              for n,ids in sets.items() if ids.intersection(keys)}
    gate = None if args.partial else gates(groups,ref['groups']['all']['images'])
    return dict(arm=arm, partial=args.partial, keys=keys, groups=groups, windows=rows,
                gates=gate, sources=sources, environment=ref['environment'], lpips=ref['lpips'],
                detector=ref['detector'], pattern_order=list(STAGES), protocol=ref['protocol'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm')
    parser.add_argument('--jobs',type=int,default=3)
    parser.add_argument('--wait',type=int,default=0)
    parser.add_argument('--partial',action='store_true')
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--rescore',action='store_true')
    args = parser.parse_args()
    require(re.fullmatch('[a-z0-9_]+',args.arm),'invalid arm')
    path = RUN/args.arm/('score.partial.json' if args.partial else 'score.json')
    out = evaluate(args,path)
    write(path,out,args.check)
    print(path,out['gates'])


if __name__=='__main__':
    main()
