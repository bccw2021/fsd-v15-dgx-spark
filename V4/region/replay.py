"""Cold, read-only inference, optional paired timing. The CLI never loads training labels."""
from types import SimpleNamespace
from pathlib import Path
from threading import Lock
from contextlib import nullcontext
from unittest.mock import patch
from statistics import median
import argparse,json
import torch
from V3.common import ROOT,read,digest,sha,stamp
from V3.drive import Drive,replay_cases
from V3.flash import Renderer
from V3.memory.paths import RUN as MEMORY
from V3.turn.adapter import bind,install
from V3.visibility import track_head
from V3.continuity import rotary
from . import predict as impl
from .worker import RUN

_LOCK=Lock()
def bypass(engine,net,noise,z,clip,camera,steps,masks,spatial):
    bind(engine.dit,masks)
    try:
        result,method=rotary.sample(engine,noise,z,clip,camera,steps)
    finally:
        engine.dit.control_adapter.regions=None
    # Empty diagnostic maps only for the disabled arm, after sampling.
    delta=torch.zeros_like(z[0,:,1:].transpose(0,1),dtype=torch.float32)
    gate=torch.zeros_like(delta[:,:1])
    return result,method,[(delta,gate,gate.bool())]*2

class Model:
    def __init__(self):
        torch.manual_seed(17)
        e=Renderer()
        driver=Drive()
        file=MEMORY/'fit/adapter.pt'
        if sha(file)!=read(file.parent/'summary.json')['sha256']:raise ValueError('camera rank mismatch')
        module=install(e.dit)
        module.load_state_dict(torch.load(file,map_location='cpu',weights_only=True)['model'])
        module.eval().requires_grad_(False)
        self.ctx=SimpleNamespace(engine=e,driver=driver,tracks=track_head.restore())
        self.net=impl.load()
        self.cases={r['key']:r['source'] for r in replay_cases()}

    def predict(self,key,enabled=True):
        # V3's request-scoped caches and geometry use temporary bindings.
        with _LOCK, (nullcontext() if enabled else patch.object(impl,'sample',bypass)):
            meta,driver,files,_=impl.predict(self.ctx,self.net,self.cases[key])
        meta['arm']='region' if enabled else 'zero'
        if not enabled:meta['trace'].pop('control')
        return dict(current_rgb=files['rgb'][0],future_rgb=files['rgb'][1:],driver=driver,meta=meta)

def verify(key,r):
    m=r['meta']
    arm=m['arm']
    root=RUN if arm=='region' else RUN.parent/'v4-control-20261214'
    saved=read(root/arm/key/'result.json')
    for f in ('input_sha256','draft_sha256','rgb_sha256','history','target_c2w_m'):
        if saved[f]!=m[f]:raise ValueError('changed '+f+' '+key)
    for f in ('method','noise_sha256','camera_hashes','latent_sha256','source_sha256'):
        if m['trace'][f]!=saved['trace'][f]:raise ValueError('trace '+f)
    if arm=='region' and m['trace']['control']['hashes']!=saved['trace']['control']['hashes']:
        raise ValueError('changed velocity control')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+')
    p.add_argument('--verify',action='store_true')
    p.add_argument('--paired',action='store_true')
    opts=p.parse_args()
    t=stamp()
    model=Model()
    init=stamp()-t
    rows=[]
    for key in opts.keys:
        # One warm-up pass, then ABBA. Timing excludes comparisons and hashes after decode.
        order=[True,False,True,True,False] if opts.paired else [True]
        for i,enabled in enumerate(order):
            r=model.predict(key,enabled)
            if opts.verify:verify(key,r)
            m=r['meta']
            row=dict(key=key,arm=m['arm'],checked=opts.verify,steps=m['steps'],warmup=opts.paired and i==0,
                     output=m['rgb_sha256'],seconds=m['seconds'])
            print(json.dumps(row),flush=True)
            rows.append(row)
    paired={}
    if opts.paired:
        for k in opts.keys:
            valid=[r for r in rows if r['key']==k and not r['warmup']]
            paired[k]={metric:{arm:median(r['seconds'][metric] for r in valid if r['arm']==arm)
                                for arm in ('zero','region')} for metric in ('total','flashrender','observed_pipeline')}
    print('REPORT '+json.dumps(dict(initialization_s=init,code=sha(Path(__file__)),weight=sha(impl.WEIGHT),
             order='warm up, disabled, enabled, enabled, disabled' if opts.paired else 'single',
             rows=rows,medians=paired)),flush=True)
if __name__=='__main__':main()
