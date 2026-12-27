"""Check counts, RGB error, timing and angle on a common support with independent arithmetic.
python3 -B -m V3.official.score_audit [--check]
"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from collections import defaultdict

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'runs/v3-official-20261214'
REF=ROOT/'runs/v3-reentry-20261214/anchor'
REAL=ROOT/'runs/v3-memory-20261213/vehicles/truth-boxes.json'
TARGET=ROOT/'runs/v2-joint-20261213/truth'
ARMS=('anchor','still','draft','real','retake','high','native','adapted','camera','clean','fidelity')


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(condition,label):
    if not condition:raise ValueError(label)


def overlap(a,b):
    u,v,w,h=a['xyxy']
    x,y,r,d=b['xyxy']
    intersect=max(0,min(w,r)-max(u,x))*max(0,min(h,d)-max(v,y))
    return intersect/((w-u)*(h-v)+(r-x)*(d-y)-intersect)


def assign(ref,pred):
    taken={}
    used=set()
    for iou,i,j in sorted([(-overlap(a,b),i,j) for i,a in enumerate(ref) for j,b in enumerate(pred)]):
        if iou>-.50:break
        if i not in taken and j not in used:
            taken[i]=dict(real_index=i,pred_index=j,overlap=-iou)
            used.add(j)
    return list(taken.values())


def per_route(rows,keys,fn):
    d=defaultdict(list)
    for k in keys:
        value=fn(rows[k])
        if value is not None:d[rows[k]['route']].append(value)
    return mean(mean(v) for v in d.values()) if d else None


def period(rows,keys):
    def mse(row):
        values=[q['metrics']['trial']['mae'] for q in row['outside']['frames'][4:] if q['pixels']]
        return mean(values) if values else None
    return dict(late_outside=per_route(rows,keys,mse),
                **{m:per_route(rows,keys,lambda w:mean(frame[m] for frame in w['images']['frames']))
                   for m in ['lpips','ssim','mae','psnr_db']})


def angle(rows,keys):
    def error(r):
        return mean(abs(a-b) for a,b in zip(r['flow']['angles_deg'],r['request_deg'],strict=True))
    return per_route(rows,keys,error)


def verify(arm,report,base,real):
    path=REF if arm=='anchor' else RUN/arm
    check(report['arm']==arm and report['keys']==base['keys'] and len(report['windows'])==7,'scope')
    check(report['noncausal']==(arm in ('real','retake','high','adapted')),'input provenance')
    rows={r['key']:r for r in report['windows']}
    stats=period(rows,report['keys'])
    info=report['groups']['all']
    check(abs(info['late_outside']['mae']-stats['late_outside'])<1.e-9,'outside')
    check(all(abs(info['images'][k]-stats[k])<1.e-9 for k in ('lpips','ssim','psnr_db','mae')),'images')
    check(all(sha(ROOT/src)==h for src,h in report['sources'].items()),'source identity')
    for b in base['windows']:
        k=b['key']
        r=rows[k]
        check(all(r[name]==b[name] for name in ['input_sha256','request_deg','truth_sha256','cutoff','route']),'pairing')
        check(sha(path/k/'result.json')==r['result_sha256'],'record hash')
        x=np.load(path/k/'rgb.npy')
        y=np.load(TARGET/(k+'.npy'))
        check(x.shape==y.shape==(9,256,448,3) and x.dtype==y.dtype==np.uint8,'RGB shape')
        check(hashlib.sha256(x.tobytes()).hexdigest()==r['rgb_sha256'],'RGB hash')
        check(hashlib.sha256(y.tobytes()).hexdigest()==r['truth_sha256']==real[k]['digest'],'truth hash')
        check(sha(REF/k/'masks.npz')==r['mask_sha256']==base['files_sha256'][k]['masks.npz'],'mask')
        with np.load(REF/k/'masks.npz') as f: mask=f['outside']
        for i in range(8):
            err=np.abs(x[i+1].astype(float)-y[i+1])
            check(err.mean()==r['images']['frames'][i]['mae'],'raw MAE')
            m=r['outside']['frames'][i]
            check(mask[i].sum()==m['pixels'] and (not m['pixels'] or err[mask[i]].mean()==m['metrics']['trial']['mae']),'mask error')
            q=r['vehicle'][i]
            targets=real[k]['frames'][i]
            predicted=r['predictions'][i]
            hits=assign(targets,predicted)
            check((len(targets),len(predicted),len(hits),hits)==(q['real'],q['predicted'],q['matched'],q['pairs']),'IoU assignment')
        if r['stats'] is not None:
            check(abs(angle(rows,[k])-r['stats']['tracking_mae_deg'])<1.e-9,'angle error')
    check(np.median([r['seconds']['total'] for r in rows.values()])==info['latency_s']['median'],'latency')
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    arg=p.parse_args()
    src=REF/'partial.json'
    base=read(src)
    real=read(REAL)['windows']
    paths={a:RUN/a/'score7.json' for a in ARMS}
    rows={a:verify(a,read(path),base,real) for a,path in paths.items()}
    def matched(names):
        keys=[k for k in base['keys'] if all(rows[a][k]['stats'] is not None for a in names)]
        return dict(keys=keys,routes=len({rows['anchor'][k]['route'] for k in keys}),
                    tracking_mae_deg={a:angle(rows[a],keys) for a in names})
    comparisons={'all':ARMS,'official':ARMS[:7],'camera_condition':('real','retake','adapted','high'),
                 'same_draft':('draft','native','camera','anchor'),'readout':('anchor','clean','fidelity')}
    result=dict(protocol='Recomputed all 7 x 8 frame metrics for raw RGB MAE and fixed outside-mask MAE. '
                'Recomputed vehicle pairings from stored detections. Route aggregates use original SSIM and LPIPS per frame. '
                'Angle comparisons use common valid tracks only. Do not generalize to lost windows or mix access to future clips.',
                audit_sha=sha(Path(__file__)),truth_sha=sha(REAL),base_sha=sha(src),scores={a:sha(f) for a,f in paths.items()},
                angles={name:matched(arms) for name,arms in comparisons.items()})
    target=RUN/'paired7.json'
    body=json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    if arg.check or target.exists():check(target.read_text()==body,'changed audit')
    else: target.write_text(body)
    print(json.dumps(result['angles']))
if __name__=='__main__':main()
