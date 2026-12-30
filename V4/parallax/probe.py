"""Warm alternating kernel microbenchmark. Always verify the complete outputs."""
from importlib import import_module
import torch
from V3.common import read,save
from V4.stream.engine import forecast
from V4.diagnose.capture import compare
from .worker import RUN


@torch.no_grad()
def run(model,label,modes='both',keys='curve-14,curve-07'):
    r=import_module('V4.parallax.replay')
    path=RUN/(label+'.json')
    if path.exists():raise FileExistsError(path)
    logs=[]
    order=['base',*modes.split(',')]
    codes={arm:r.sources(arm) for arm in order}
    for i in range(3):
        for key in keys.split(','):
            for name in order if i%2==0 else reversed(order):
                d={}
                with r.apply(model,name,d):
                    m,drv,*_=forecast(model,key)
                compare(m,drv,name)
                ref=read(r.BASE/key/'result.json')
                ok={k:m['trace'][k]==ref['trace'][k] for k in ['source_sha256','latent_sha256','noise_sha256']}
                ok.update({k:m[k]==ref[k] for k in ('draft_sha256','rgb_sha256')})
                s=m['seconds']
                print(label,key,i,name, {k:round(s[k],4) for k in ['flashrender','wan_decode','total']},
                      [k for k in ok if not ok[k]],d.get('acceleration'),flush=True)
                logs.append(dict(key=key,arm=name,iteration=i,identical=ok,times=s,
                                 acceleration=d.get('acceleration')))
    save(path,dict(codes=codes,rows=logs))
