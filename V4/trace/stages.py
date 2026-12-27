"""Five fixed large right turns, intermediate RGB probes. CPU scoring only.

python3 -B -m V4.trace.stages draft anchor zero region wan [--check]
Additional names use runs/v4-trace-20261214/NAME/KEY/rgb.npy in 8/9-frame
RGB uint8 form. Outputs are diagnostic. They cannot certify causal generation.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re

from V4.score import (ROOT, JOINT, REFERENCE, TRUTH, ANCHOR, ANCHOR_SHA, RUN as OLD,
                      cars, digest, np, pixels, prior, read, require, sha, turn,
                      vehicle_detector, write)
from V4 import vehicle
from V4.region.score import RUN as REGION, PIN
from V3.official.score_audit import assign

RUN = ROOT / 'runs/v4-trace-20261214'
FROZEN = {ANCHOR: ANCHOR_SHA, OLD/'zero/score47.json': PIN[OLD/'zero/score47.json'],
          REGION/'region/score47.json': '3705f47c8fea3eca67da7024966a6bb72ca6423a9c9b148eab829723476ebe4d'}
ORIGINS = dict(draft=REFERENCE, anchor=REFERENCE, zero=OLD/'zero', region=REGION/'region')


def row_for(name, ref, real, detector, stable, files):
    key = ref['key']
    src = ORIGINS.get(name, RUN/name) / key
    path = src / ('draft.npy' if name == 'draft' else 'rgb.npy')
    frames = np.load(path, allow_pickle=False)
    require(frames.dtype == np.uint8 and frames.shape in {(n,256,448,3) for n in (8,9)}, str(path))
    raw_digest = digest(frames)
    files.append(path)
    if name == 'draft':
        for p in (REFERENCE, OLD/'zero', REGION/'region'):
            evidence = p/key/'result.json'
            files.append(evidence)
            require(read(evidence)['draft_sha256']==raw_digest, key+' unmatched draft')
    elif (src/'result.json').is_file():
        evidence = src/'result.json'
        files.append(evidence)
        meta = read(evidence)
        require(meta['key']==key and meta['rgb_sha256']==raw_digest, key+' stale RGB')
    images = frames[-8:]
    truth = pixels(JOINT/'truth'/(key+'.npy'))
    require(digest(truth)==ref['truth_sha256']==real['digest'] and real['route']==ref['route']
            and digest(truth[0])==ref['input_sha256'] and len(real['frames'])==8, key+' unpaired truth')
    require(sha(REFERENCE/key/'masks.npz')==ref['mask_sha256'],key+' mask drift')
    masks = turn.masks(REFERENCE/key,'anchor')
    predictions = [detector(frame) for frame in images]
    detections = []
    for i, (a,b) in enumerate(zip(real['frames'],predictions,strict=True)):
        item = cars.frame(key,i+1,truth[i+1],images[i],a,b,masks['outside'][i])
        require(assign(a,b)==item['pairs'],key+' inconsistent IoU assignment')
        detections.append(item)
    result = dict(key=key,route=ref['route'],cutoff=ref['cutoff'],request_deg=ref['request_deg'],
                  input_sha256=ref['input_sha256'],truth_sha256=ref['truth_sha256'],
                  mask_sha256=ref['mask_sha256'],rgb_sha256=raw_digest,path=str(path.relative_to(ROOT)),
                  input_frames=len(frames),predictions=predictions,vehicle=detections)
    ident = vehicle.measure(result,vehicle.ids.boxes(real),vehicle.ids.boxes(dict(frames=predictions)),
                            vehicle.ids.boxes(stable),detections)
    require(digest(np.load(path,allow_pickle=False))==raw_digest, key+' RGB changed while scoring')
    return result,ident


def evaluate(name, detector):
    require(re.fullmatch('[A-Za-z][A-Za-z0-9_-]*',name), 'invalid stage name')
    for p,h in {**FROZEN, **vehicle.PINNED}.items():
        require(sha(p)==h,'frozen evidence drift '+str(p))
    _,sources = prior.controls(True)
    real = read(TRUTH)
    baseline = read(ANCHOR)
    keys = baseline['groups']['large_right']['keys']
    require(dict(real['model'],threads=2)==detector.info==baseline['detector']
            and real['side']=='truth' and len(keys)==5, 'detector or right turn cohort drift')
    ref = {w['key']:w for w in baseline['windows']}
    stable = read(vehicle.ids.RUN/'vehicles/stable-boxes.json')['windows']
    files = [Path(__file__).resolve(),Path(vehicle.__file__).resolve(),ROOT/'V3/official/score_audit.py',
             *FROZEN,*vehicle.PINNED]
    rows,identities = [],[]
    for key in keys:
        row,ident = row_for(name,ref[key],real['windows'][key],detector,stable[key],files)
        rows.append(row)
        identities.append(ident)
    if name in ('anchor','zero','region'):
        p = ANCHOR if name=='anchor' else ORIGINS[name]/'score47.json'
        frozen = {w['key']:w for w in read(p)['windows']}
        for w in rows:
            require(all(w[f]==frozen[w['key']][f] for f in ('predictions','vehicle','rgb_sha256')),
                    name+'/'+w['key']+' stage detector drift')
    group = dict(keys=keys,windows=len(keys),routes=len(set(r['route'] for r in rows)),
                 all_frames=prior.vehicle_summary(rows),late=prior.vehicle_summary(rows,4),
                 end=prior.vehicle_summary(rows,7),
                 series=[prior.vehicle_summary(rows,i,i+1) for i in range(8)])
    identity = vehicle.summary(identities)
    for group_name,summary in (('all_frames',identity['detection']), ('late',identity['late']['detection']),
                               ('end',identity['end'])):
        require(all(group[group_name][k]==summary[k] for k in ('real','matched','predicted','route_mean')),
                'association mismatch '+group_name)
    require((group['routes'],group['all_frames']['real'],group['late']['real'],group['end']['real'],
             identity['late']['pooled']['real_pairs'])==(4,115,60,14,37),'fixed sample count')
    sources.update({str(f.relative_to(ROOT)):sha(f) for f in files})
    return dict(arm=name,detector=detector.info,groups=dict(large_right=group),windows=rows,
                identity=dict(summary=identity,windows=identities),sources=sources,
                notes='CPU only. Five large right turns on four trips. Ignore frame 0. '
                      'Frame times +0.1 to +0.8 s. RGB absolute error in levels (0-255). '
                      'Positive matches require one-to-one IoU >=0.5, strict >=0.6. '
                      'Counts pool boxes. Route means average frames, windows, trips equally. '
                      'Frozen YOLOv5s pseudo-labels. A miss can reflect appearance, drift or detection error. '
                      'Intermediate reconstructions include decoder loss. This probe does not verify causality.')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('names',nargs='+')
    cli.add_argument('--check',action='store_true')
    args = cli.parse_args()
    detector = vehicle_detector.Detector(threads=2)
    for name in args.names:
        result = evaluate(name,detector)
        write(RUN/name/'stages.json',result,args.check)
        g = result['groups']['large_right']
        print(name,'all',g['all_frames']['matched'],'/115 late',g['late']['matched'],'/60 end',
              g['end']['matched'],'/14 strict',g['end']['strict'],'/14 continuity',
              result['identity']['summary']['late']['pooled']['continuous_pairs'],'/37 end by window',
              {w['key']:w['vehicle'][-1]['matched'] for w in result['windows']},flush=True)


if __name__=='__main__':
    main()
