"""Tap a frozen V4 replay before and after the sampler. Never load future labels."""
import torch
import numpy as np
from unittest.mock import patch
from pathlib import Path
from V3.common import ROOT,read,sha,digest,save,stamp
from V3 import codec
from V3.occlusion import layers
from V4 import draft
from V4.region import predict as impl
from V4.region.worker import RUN as PREV
from V4.predict import OLD
from .worker import RUN

RIGHT=('curve-01','curve-03','curve-05','curve-07','curve-09')
LARGE=(*RIGHT,'curve-04','curve-06')

@torch.no_grad()
def observe(model,key):
    buf={}
    sample=impl.sample
    mix=layers.order_mix
    def watch(raw,items):
        result=mix(raw,items)
        buf['area']=result[1]
        return result
    def collect(e,net,noise,z,clip,camera,steps,masks,spatial):
        result=sample(e,net,noise,z,clip,camera,steps,masks,spatial)
        buf.update(z=z,pred=result[0],void=masks['void'],gates=result[2][-1][1])
        return result
    with patch.object(layers,'order_mix',watch),patch.object(impl,'sample',collect):
        m,d,f,_=impl.predict(model.ctx,model.net,model.cases[key])
    ref=read(PREV/'region'/key/'result.json')
    for k in ('draft_sha256','history','input_sha256','rgb_sha256'):assert m[k]==ref[k],(key,k)
    for k in ('source_sha256','latent_sha256','camera_hashes','noise_sha256'):assert m['trace'][k]==ref['trace'][k]
    area=buf.setdefault('area',torch.zeros_like(buf['gates']))
    source=OLD/key/'object_weight.npy'
    if source.exists():assert np.array_equal(np.load(source),area.cpu().numpy()),key
    buf['pose']=torch.as_tensor(m['target_c2w_m'],dtype=torch.float64)
    return buf,m

@torch.no_grad()
def run(model,task='large'):
    rows=LARGE if task=='large' else tuple(k for k in model.cases if k not in LARGE)
    for k in rows:
        dst=RUN/'wan'/k
        if (dst/'probe.json').exists():
            assert sha(dst/'state.pt')==read(dst/'probe.json')['state_sha']
            continue
        dst.mkdir(parents=True,exist_ok=True)
        a=stamp()
        buf,m=observe(model,k)
        b=stamp()
        rgb=codec.decode(model.ctx.engine.vae,buf['z'])
        c=stamp()
        np.save(dst/'rgb.npy',rgb)
        torch.save({name:x.cpu() for name,x in buf.items()},dst/'state.pt')
        save(dst/'probe.json',dict(key=k,script=sha(Path(__file__)),sha=digest(rgb),
            source=m['trace']['source_sha256'],draft=m['draft_sha256'],region=m['rgb_sha256'],
            state_sha=sha(dst/'state.pt'),driver=m['history'],replay_s=b-a,wan_s=c-b,
            area=digest(buf['area']),areas=float(buf['area'].sum())))
        print(k,'wan',round(c-a,2),'area',float(buf['area'].sum()),flush=True)
