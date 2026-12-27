"""Post-hoc CPU diagnosis, no predictor imports this file.

python3 -B -m V4.recover.diagnose [--check]
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import platform

import numpy as np

from V4.trace.motion_audit import ROOT, SOURCES, read, array, pin, overlap, check
from . import motion,half

RUNS=ROOT/'runs'
OLD=RUNS/'v4-trace-20261214'
RUN=RUNS/'v4-recover-20261214'
OUT=RUN/'diagnosis'


def bbox(layer,cy,i):
    """Visible part of the transported rectangle, before occlusion and decoding."""
    a,b,c,d=layer['box'][:4]
    s=layer['scale'][i]
    dy=layer.get('vertical_px',[0.]*8)[i]
    x=layer['centre_x'][i]
    rect=[max(0.,x-s*(c-a)/2),max(0.,cy+s*(b-cy)+dy),
          min(448.,x+s*(c-a)/2),min(256.,cy+s*(d-cy)+dy)]
    if rect[0]<rect[2] and rect[1]<rect[3]:
        return list(map(float,rect))


def transport(key):
    """No reference poses, truth labels, or generated images needed here."""
    folder=OLD/'adaptive'/key
    pred=read(folder/'result.json')
    inputs=pred['trace']['shared']['retrieval']
    history=read(half.IDS/(key+'.json'))
    lookup={p['id']:p for p in inputs['tracking']['proposals']}
    arrivals={p['candidate']:dict(box=p['box'],**p['path']) for p in inputs['arrivals']}
    with array(half.WIDE/(key+'.npz')) as packet:
        k=packet['K']
        check(packet['ids'].tolist()==history['frame_ids']==pred['history'][-4:],'wrong source '+key)
    pose=np.array(pred['target_c2w_m'])
    aux=read(half.OUT/(key+'.json'))['evidence']
    check(aux['cutoff']==pred['cutoff'] and aux['cutoff_sha']==pred['wide_sha256'],'wrong extra exposure')
    checks={}
    controls=dict(adaptive={**lookup,**arrivals})
    for arm in ('crossing','expand'):
        archived=read(RUN/arm/key/'result.json')
        check(archived['target_c2w_m']==pred['target_c2w_m'] and archived['history']==pred['history'],'pair')
        check(archived['code']['V4/recover/motion.py']==pin(Path(motion.__file__).resolve()),'motion code drift')
        proposals=archived['trace']['shared']['retrieval']['tracking']['proposals']
        expected={p['id']:p for p in proposals}
        check(set(expected)==set(lookup),'changed layer set')
        controls[arm]=arrivals.copy()
        for track in history['tracks']:
            label=track['id']
            if label not in lookup:continue
            original=lookup[label]
            candidate,depth=motion.correct(track,original,original['projected_depth_m'],
                                           inputs,k,pose,scale_near=arm=='expand')
            for name in ('centre_x','scale','vertical_px'):
                check(np.allclose(candidate.get(name,0.),expected[label].get(name,0.),rtol=0,atol=1.e-8),label+name)
            check(np.allclose(depth,expected[label]['projected_depth_m'],rtol=0,atol=1.e-8),'depth order')
            controls[arm][label]=candidate
            if 'recovered' in candidate:
                checks.setdefault(arm,{})[label]=candidate['recovered']
    controls['extra_entry']=controls['crossing'].copy()
    controls['extra_tracks']=controls['crossing'].copy()
    extra={}
    dt=aux['times'][1]-aux['times'][0]
    for t in history['tracks']:
        label=t['id']
        m=aux['matches'].get(label)
        if not m or label in arrivals:continue
        original=controls['crossing'].get(label)
        if t['trusted'] and original is None:continue
        path=half.path(t,m,inputs,k,pose,dt,original)
        if not path:continue
        new=dict(box=t['box'],**path)
        if not t['trusted']:controls['extra_entry'][label]=new
        controls['extra_tracks'][label]=new
        extra[label]=dict(match=m,path=path,frames=aux['ids'],times=aux['times'])
    rectangles={arm:[{tag:rect for tag,v in layers.items() if (rect:=bbox(v,k[1,2],i))}
                     for i in range(8)] for arm,layers in controls.items()}
    return dict(route=pred['route'],cutoff=pred['cutoff'],checks=checks,history=history['tracks'],
                extra=extra,rectangles=rectangles)


def assign(reference,options):
    edges=sorted(((overlap(obj['reference'],rect),obj['idx'],tag)
                  for obj in reference for tag,rect in options.items()),reverse=True)
    matched={}
    used=set()
    for iou,i,tag in edges:
        if iou<=0 or i in matched or tag in used:continue
        used.add(tag)
        box=options[tag]
        real=next(obj['reference'] for obj in reference if obj['idx']==i)
        delta=(np.array(box)-np.array(real)).reshape(2,2)
        matched[i]=dict(tag=tag,iou=float(iou),xyxy=box,delta_center_px=delta.mean(0).tolist(),
                        delta_size_px=(delta[1]-delta[0]).tolist())
    return matched


def evaluate(cases):
    """All observations after the cutoff first enter here. Greedy assignment is diagnostic."""
    rows=read(OLD/'adaptive/score47.json')
    scores={w['key']:w for w in rows['windows']}
    truth=read(RUNS/'v3-memory-20261213/vehicles/truth-boxes.json')['windows']
    old=read(OLD/'motion_audit/summary.json')['windows']
    reviews=read(RUNS/'v3-occlusion-20261214/evidence/daylight.json')['cases']
    output=[]
    for key in rows['groups']['large_right']['keys']:
        sample=cases[key]
        check(truth[key]['digest']==scores[key]['truth_sha256'],'labels')
        check(sample['cutoff']==scores[key]['cutoff'] and sample['route']==scores[key]['route'],'wrong scoring window')
        for i in range(4,8):
            labels=[b for b in old[key]['labels'] if b['t']==i+1]
            check([v['reference'] for v in labels]==[d['xyxy'] for d in truth[key]['frames'][i]],'annotation')
            options={arm:assign(labels,layers[i]) for arm,layers in sample['rectangles'].items()}
            hit={p['real_index'] for p in scores[key]['vehicle'][i]['pairs']}
            manual={}
            if key in reviews:
                boxes=reviews[key]['late'][i-4]['boxes']
                estimates=assign(labels,{b['track']:b['box'] for b in boxes})
                for idx,m in estimates.items():
                    if m['iou']>=.5:
                        manual[idx]=dict(**m,review=next(b for b in boxes if b['track']==m['tag']))
            for label in labels:
                idx=label['idx']
                output.append(dict(key=key,t=i+1,idx=idx,reference=label['reference'],
                                   matched_adaptive=idx in hit,review=manual.get(idx),
                                   static_void=label['static_void'],
                                   projections={a:opt.get(idx) for a,opt in options.items()}))
    check(len(output)==60 and sum(r['matched_adaptive'] for r in output)==30,'cohort')
    return output


def summary(rows):
    lost=[r for r in rows if not r['matched_adaptive']]
    def state(row):
        if row['review']:return row['review']['review']['state']
        return 'unpaired'
    def aligned(r,a):
        rec=r['projections'][a]
        return bool(rec and rec['iou']>=.5)
    estimates={}
    for a in rows[0]['projections']:
        matched=[r for r in rows if aligned(r,a)]
        estimates[a]=dict(count=len(matched),end=sum(r['t']==8 for r in matched),
                          gains=[[v['key'],v['t'],v['idx']] for v in matched if not aligned(v,'adaptive')],
                          losses=[[v['key'],v['t'],v['idx']] for v in rows if aligned(v,'adaptive') and not aligned(v,a)])
    return dict(boxes=len(rows),misses=len(lost),misses_by_window=dict(Counter(r['key'] for r in lost)),
                misses_by_review=dict(Counter(state(r) for r in lost)),
                full_background_void_misses=sum(r['static_void']==1 for r in lost),
                projected_boxes_only=estimates)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    pin(Path(__file__).resolve())
    pin(Path(half.__file__).resolve())
    pin(ROOT/'V4/trace/motion_audit.py')
    index=read(half.OUT/'index.json')
    check(index['code_sha']==pin(Path(half.__file__).resolve()),'extra input code drift')
    inputs={k:transport(k) for k in index['files']}
    rows=evaluate(inputs)
    focus=[r for r in rows if r['key'] in ('curve-05','curve-07')]
    result=dict(protocol='CPU post-hoc rectangle projection diagnostics. No generated pixels are evaluated here. '
                'Old adaptive matches use YOLOv5s, IoU 0.50. Geometry uses clipped, not occlusion-trimmed '
                'projected rectangles matched once per frame in descending IoU, all positive overlaps listed. '
                'The nearest historical object is not an identity label. Counts require IoU >=0.50. RGB camera '
                'coordinates in pixels, 448x256. dx positive to right, dy positive down. Late = +0.5 to +0.8 s. '
                'Exposure numbers are local to the video. Static void excludes transported foreground. '
                'Manual proxy labels from earlier review: V visible, C clipped, P partial, U uncertain. '
                'Extra entry and extra tracks denote path-only estimates using crossing + one extra prior frame '
                'from the same 20 Hz recording. No source association, scale or vertical shift is ground truth.',
                numpy=np.__version__,python=platform.python_version(),all=summary(rows),focus=summary(focus),
                rows=rows,cases=inputs,sources=SOURCES)
    text=json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    out=OUT/'summary.json'
    if args.check or out.exists():check(out.read_text()==text,'changed report')
    else:
        OUT.mkdir(exist_ok=True,parents=True)
        with out.open('x') as f:f.write(text)
    print(result['focus'])


if __name__=='__main__':main()
