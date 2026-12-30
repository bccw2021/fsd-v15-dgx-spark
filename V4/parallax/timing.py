"""Fresh steady-state B/C pairs. All reference receipts are read after prediction."""
from importlib import import_module
from pathlib import Path
import torch
import numpy as np
from V3.common import read,save,sha
from V4.diagnose.capture import compare
from V4.stream.engine import forecast
from .worker import RUN

def once(model,r,arm,key):
    d={}
    with r.apply(model,arm,d):
        m,driver,*_=forecast(model,key)
    compare(m,driver,arm)
    root=r.BASE if arm=='base' else RUN/arm
    src=root/key/'result.json'
    old=read(src)
    for field in ('input_sha256','wide_sha256','draft_sha256','rgb_sha256','target_c2w_m','steps','seed','history'):
        assert m[field]==old[field],(arm,key,field)
    for field in ('latent_sha256','source_sha256','noise_sha256','clip_sha256','camera_hashes'):
        assert m['trace'][field]==old['trace'][field],(arm,key,field)
    cost=d['cpu_seconds']
    assert cost==old['intervention']['cpu_seconds']
    s=m['seconds']
    return dict(key=key,arm=arm,sealed_sha256=sha(src),rgb_sha256=m['rgb_sha256'],
                first4=s['first4']+cost,total=s['total']+cost,extra_cpu=cost,
                measurement=s,acceleration=d.get('acceleration'))

@torch.no_grad()
def run(model,arm):
    r=import_module('V4.parallax.replay')
    folder=RUN/arm
    path=folder/'timing.json'
    assert r.sources(arm)==read(folder/'index.json')['code41']
    if path.exists():raise FileExistsError(path)
    order=('base',arm)
    warm=[once(model,r,n,key) for key in ('curve-14','curve-07') for n in order]
    rows=[]
    for i,case in enumerate(r.b.cases('all')):
        key=case['key']
        names=order[::-1] if i%2 else order
        row={n:once(model,r,n,key) for n in names}
        rows.append(row)
        print('pair',key,names,*[round(row[n]['total'],4) for n in order],flush=True)
    dist=lambda vals:np.percentile(vals,[50,95]).tolist()
    keys=('first4','total','extra_cpu')
    stages=('observation_uve_drive','source','camera_clip_noise','flashrender','wan_decode')
    totals={n:{k:dist([v[n][k] for v in rows]) for k in keys} for n in order}
    modules={n:{k:dist([v[n]['measurement'][k] for v in rows]) for k in stages} for n in order}
    delta={k:dist([v[arm][k]-v['base'][k] for v in rows]) for k in keys}
    stats=dict(candidate=arm,code_sha256=sha(Path(__file__)),warmup=warm,rows=rows,median_p95_s=totals,
               module_median_p95_s=modules,paired_delta_s=delta,
               method='Alternating 47 pairs. CPU RGB plus auxiliary processing. Excludes diagnostics, scoring and UI.')
    save(path,stats)
    print('timing',totals,modules,delta,flush=True)
