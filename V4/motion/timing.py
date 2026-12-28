"""Alternating A↔B real forwards with frozen per-window evidence. No scorer or diagnostic decoder."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from importlib import import_module
import torch
import numpy as np
from V3.common import sha, save, read
from V4.stream.engine import forecast
from V4.diagnose.capture import compare
from .worker import RUN

replay=import_module('V4.motion.replay')


def predict(model,arm,key):
    details={}
    policy=SimpleNamespace(probe=lambda *_:False) if arm=='soft' else replay.policy_for(arm)
    with patch.object(replay,'policy_for',lambda _:policy),replay.intervention(arm,details):
        m,driver,*_=forecast(model,key)
    compare(m,driver,arm)
    # Check the sealed forecast only after the forward call.
    src=(replay.PRIOR if arm=='soft' else RUN)/arm/key/'result.json'
    frozen=read(src)
    assert all(m[k]==frozen[k] for k in ('history','draft_sha256','rgb_sha256','seed','steps'))
    assert m['trace']['latent_sha256']==frozen['trace']['latent_sha256']
    assert details['cpu_seconds']==frozen['intervention']['cpu_seconds']
    cost=details['cpu_seconds']
    s=m['seconds']
    return dict(key=key,arm=arm,motion=details.get('motion',False),sealed_sha256=sha(src),
                rgb_sha256=m['rgb_sha256'], first4=s['first4']+cost,total=s['total']+cost,
                extra_cpu=cost,measurement=s)


@torch.no_grad()
def run(model,arm):
    folder=RUN/arm
    dest=folder/'timing.json'
    if dest.exists():raise FileExistsError(dest)
    assert replay.code_for(replay.policy_for(arm))==read(folder/'index.json')['code41']
    order=('soft',arm)
    warm=[predict(model,name,'curve-14') for name in order]
    rows=[]
    for i,r in enumerate(replay.cases('all')):
        names=order if i%2==0 else order[::-1]
        row={name:predict(model,name,r['key']) for name in names}
        rows.append(row)
        print('pair',r['key'],names,*[round(row[n]['total'],4) for n in order],flush=True)
    dist=lambda vals:np.percentile(vals,[50,95]).tolist()
    keys=('first4','total','extra_cpu')
    totals={name:{k:dist([r[name][k] for r in rows]) for k in keys} for name in order}
    modules=('observation_uve_drive','source','camera_clip_noise','flashrender','wan_decode')
    stages={name:{k:dist([r[name]['measurement'][k] for r in rows]) for k in modules} for name in order}
    delta={k:dist([r[arm][k]-r['soft'][k] for r in rows]) for k in keys}
    limits=[b<=1.05*a for b,a in zip(totals[arm]['total'],totals['soft']['total'],strict=True)]
    report=dict(candidate=arm,code_sha256=sha(Path(__file__)),warmup=warm,rows=rows,
          median_p95_s=totals,module_median_p95_s=stages,paired_delta_s=delta,budget=limits,
          method='Alternating order. Synchronous CPU RGB receipt + separate CPU and recorded detector costs. Excludes scoring, extra decoder and UI.')
    save(dest,report)
    print('timing',totals,delta,limits,flush=True)
