"""CPU-only probes of large right turns against the frozen adaptive replay.

python3 -B -m V4.recover.stages NAME ... [--draft] [--check]
Reads 8 or 9 lossless frames at NAME/KEY/rgb.npy or NAME/KEY/draft.npy.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
from unittest.mock import patch

from V4 import vehicle
from V4.score import (ROOT, TRUTH, REFERENCE, JOINT, ANCHOR, read, write, require,
                      sha, digest, pixels, np, cars, turn, prior, vehicle_detector)
from V4.trace import stages as previous
from V3.official.score_audit import assign

RUN = ROOT/'runs/v4-recover-20261214'
ADAPT = previous.RUN/'adaptive'
SCRIPT = Path(__file__).resolve()
PLAN = SCRIPT.with_name('PLAN.md')
PIN = {
    PLAN:'31c1c4fb85b91fb859fe5146e9269bc439a012441a330bdc67c5ba9eac92060a',
    ROOT/'V4/trace/stages.py':'c90fc743933ca30f08e8d57d111bd6310315742768ae932dfea1f34d17c7e7f1',
    ADAPT/'score47.json':'1f9e7e9d659bf64cc6886d742de9b05a01e454b16c832228243baf0abaf9b0b5',
    ADAPT/'identity.json':'a80e5611ee9a8698506f917a36988d86f0bddfdf1f2ecf92134442809cfde7ab',
    ADAPT/'verdict.json':'659e7c1186b2b59f6f0298fa51e24bc457875b28acaeaf627d0c245dc9e6cc50',
}


def trial_name(name):
    require(re.fullmatch('[A-Za-z][A-Za-z0-9_-]*',name)
            and name not in (*previous.ORIGINS,'adaptive'), 'invalid trial name '+name)


def checks(group, continuous):
    late,end = group['late'],group['end']
    require((late['real'],end['real'])==(60,14),'reference count drift')
    return dict(late=late['matched']>30,end=end['matched']>7,strict_end=end['strict']>=5,
                continuity=continuous>=19,late_precision=late['predicted']>0
                and late['matched']*50>=30*late['predicted'])


def _edges(items):
    result = {}
    for w in items:
        for tr in w['late']['tracks']:
            for i,state in enumerate(tr['edges']):
                k = (w['key'],tr['start']+i,tr['real'][i],tr['real'][i+1])
                require(k not in result,'duplicate real edge')
                result[k] = state
    return result


def _summary(rows):
    return dict(reference=len(rows),adaptive=sum(r['adaptive'] is not None for r in rows),
                trial=sum(r['trial'] is not None for r in rows),
                retained=sum(r['status']=='retained' for r in rows),
                gained=sum(r['status']=='gained' for r in rows),
                lost=sum(r['status']=='lost' for r in rows),
                absent=sum(r['status']=='absent' for r in rows))


def vehicle_delta(rows, identities):
    """Pair by fixed reference box index, not by model-specific detections."""
    labels = read(TRUTH)['windows']
    adaptive = read(ADAPT/'score47.json')
    right = set(adaptive['groups']['large_right']['keys'])
    before = {w['key']:w for w in adaptive['windows']}
    keys = {w['key'] for w in rows}
    require(right<=keys and len(keys)==len(rows)==len(identities)
            and {w['key'] for w in identities}==keys, 'invalid vehicle cohort')
    old = _edges([w for w in read(ADAPT/'identity.json')['windows'] if w['key'] in keys])
    new = _edges(identities)
    require(old.keys()==new.keys(),'changed real pair set')
    edges = [dict(key=k[0],t_ds=k[1],from_index=k[2],to_index=k[3],adaptive=old[k],trial=new[k])
             for k in sorted(old)]
    subset = [e for e in edges if e['key'] in right]
    link = dict(reference=len(subset),adaptive=sum(r['adaptive']=='continuous' for r in subset),
                trial=sum(r['trial']=='continuous' for r in subset),
                gained=sum(r['adaptive']!='continuous' and r['trial']=='continuous' for r in subset),
                lost=sum(r['adaptive']=='continuous' and r['trial']!='continuous' for r in subset))
    boxes = []
    for row in rows:
        k = row['key']
        require(row['truth_sha256']==labels[k]['digest']==before[k]['truth_sha256'],
                k+' changed labels')
        for i,real in enumerate(labels[k]['frames']):
            matches = []
            for w in (before[k],row):
                pairs = assign(real,w['predictions'][i])
                require(pairs==w['vehicle'][i]['pairs'],k+' IoU mismatch')
                matches.append({p['real_index']:p for p in pairs})
            for j,box in enumerate(real):
                a,b = (m.get(j) for m in matches)
                status = ('retained' if b else 'lost') if a else ('gained' if b else 'absent')
                boxes.append(dict(key=k,t_ds=i+1,real_index=j,xyxy=box['xyxy'],
                                  adaptive=a,trial=b,status=status))
    target = [r for r in boxes if r['key'] in right]
    summary = {tag:_summary([r for r in target if r['t_ds']>=t])
               for tag,t in (('all_frames',1),('late',5),('end',8))}
    require((len(target),summary['late']['reference'],summary['end']['reference'],
             link['reference'],link['adaptive'])==(115,60,14,37,19), 'fixed denominator drift')
    summary['late_continuity'] = link
    return dict(all=_summary(boxes),large_right=summary,boxes=boxes,late_edges=edges,
                notes='Reference indices are local to each time and window. YOLOv5s pseudo-labels, '
                      'not measured identities. t_ds is in deciseconds. For edges it marks the first frame.')


def measure_rgb(ref,frames,detector):
    """Apply the original detector and identity rules to eight future images."""
    k = ref['key']
    real = read(TRUTH)['windows'][k]
    truth = pixels(JOINT/'truth'/(k+'.npy'))
    require(digest(truth)==real['digest']==ref['truth_sha256'] and real['route']==ref['route']
            and digest(truth[0])==ref['input_sha256'] and len(real['frames'])==8,k+' stale truth')
    require(sha(REFERENCE/k/'masks.npz')==ref['mask_sha256'],k+' changed mask')
    require(frames.dtype==np.uint8 and frames.shape in {(n,256,448,3) for n in (8,9)},k+' RGB shape')
    outside = turn.masks(REFERENCE/k,'anchor')['outside']
    pred = [detector(img) for img in frames[-8:]]
    scores = [cars.frame(k,i+1,truth[i+1],img,real['frames'][i],pred[i],outside[i])
              for i,img in enumerate(frames[-8:])]
    stable = read(vehicle.ids.RUN/'vehicles/stable-boxes.json')['windows'][k]
    row = {key:ref[key] for key in ('key','cutoff','route','input_sha256','truth_sha256',
                                      'request_deg','mask_sha256')}
    row.update(rgb_sha256=digest(frames),input_frames=len(frames),predictions=pred,vehicle=scores)
    ids = vehicle.measure(row,vehicle.ids.boxes(real),vehicle.ids.boxes(dict(frames=pred)),
                          vehicle.ids.boxes(stable),scores)
    return row,ids


def draft(name,detector):
    _,sources = prior.controls(True)
    anchor = read(ANCHOR)
    require(detector.info==anchor['detector'],'changed detector')
    files = []
    rows,ids = [],[]
    keys = anchor['groups']['large_right']['keys']
    for ref in anchor['windows']:
        if ref['key'] not in keys:
            continue
        folder = RUN/name/ref['key']
        path = folder/'draft.npy'
        row,identity = measure_rgb(ref,np.load(path,allow_pickle=False),detector)
        row['path'] = str(path.relative_to(ROOT))
        files.append(path)
        if (folder/'result.json').is_file():
            evidence = folder/'result.json'
            meta = read(evidence)
            require(meta['key']==row['key'] and meta['draft_sha256']==row['rgb_sha256'], 'draft SHA')
            files.append(evidence)
        rows.append(row)
        ids.append(identity)
    group = dict(keys=keys,windows=len(keys),routes=len(set(r['route'] for r in rows)),
                 all_frames=prior.vehicle_summary(rows),late=prior.vehicle_summary(rows,4),
                 end=prior.vehicle_summary(rows,7),
                 series=[prior.vehicle_summary(rows,i,i+1) for i in range(8)])
    sources.update({str(p.relative_to(ROOT)):sha(p) for p in files})
    return dict(arm=name,detector=detector.info,groups=dict(large_right=group),windows=rows,
                identity=dict(summary=vehicle.summary(ids),windows=ids),sources=sources,
                notes='Draft probe only. Compare five fixed right turns at +0.1 to +0.8 s. '
                      'The adaptive reference uses final images, not draft images.')


def evaluate(name,detector,use_draft=False):
    trial_name(name)
    for f,h in {**PIN,**previous.FROZEN,**vehicle.PINNED}.items():
        require(sha(f)==h,'pinned stage dependency drift '+str(f))
    if use_draft:
        out = draft(name,detector)
    else:
        with patch.object(previous,'RUN',RUN):
            out = previous.evaluate(name,detector)
    out['sources'].update({str(f.relative_to(ROOT)):sha(f) for f in (SCRIPT,*PIN,*vehicle.PINNED)})
    out['input_kind'] = 'draft' if use_draft else 'rgb'
    delta = vehicle_delta(out['windows'],out['identity']['windows'])
    out['vehicle_delta'] = delta
    out['recovery_checks'] = checks(out['groups']['large_right'],delta['large_right']['late_continuity']['trial'])
    return out


def show(name,right):
    print(name,'right late',right['late']['trial'],'/60 end',right['end']['trial'],
          '/14 continuous',right['late_continuity']['trial'],'/37',
          'end gained/lost',right['end']['gained'],right['end']['lost'],flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names',nargs='+')
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--draft',action='store_true')
    args = parser.parse_args()
    detector = vehicle_detector.Detector(threads=2)
    for name in args.names:
        result = evaluate(name,detector,args.draft)
        write(RUN/name/('draft-stages.json' if args.draft else 'stages.json'),result,args.check)
        show(name,result['vehicle_delta']['large_right'])
        print(result['recovery_checks'])


if __name__=='__main__':
    main()
