"""Deliberately noncausal reshooting. NO artifact from here is a forecasting input."""
import numpy as np
import torch
from V3.common import ROOT, read, save, digest, stamp, sha
from V3.flash import SHAPE, camera_inputs, denoise
from V3.codec import encode,decode
from .paths import RUN,OLD,KEYS

def turn(yaw_deg):
    a=np.deg2rad(yaw_deg)
    c,s=np.cos(a),np.sin(a)
    r=np.tile(np.eye(4),(len(a),1,1))
    r[:,0,0]=r[:,2,2]=c
    r[:,0,2]=s
    r[:,2,0]=-s
    return r

@torch.no_grad()
def run(engine,args):
    d=RUN/'reshoot'
    rows={v['key']:v for v in read(OLD/'scores.json')['windows']}
    for key in KEYS:
        w=rows[key]
        raw=np.load(ROOT/'runs/v2-joint-20261213/truth'/(key+'.npy'))
        assert digest(raw)==w['truth_sha256']
        K=np.load(OLD/key/'K.npy')
        observed=w['recorded']
        source=turn([0.]+observed['yaw_right_deg'])
        source[1:,2,3],source[1:,0,3]=np.asarray(observed['xy_m']).T*[ [1.],[-1.] ]
        inp=torch.tensor(raw,device='cuda').permute(0,3,1,2).float()/127.5-1
        z=encode(engine.vae,inp)
        clip=engine.image.encode_image([inp[:1]])
        noise=torch.randn(SHAPE,generator=torch.Generator('cpu').manual_seed(17)).to('cuda',torch.bfloat16)
        assert digest(noise)==read(OLD/key/'result.json')['trace']['noise_sha256']
        for delta in (0,-10,10):
            folder=d/key/str(delta)
            if (folder/'diagnostic.json').exists():
                assert digest(np.load(folder/'render.npy'))==read(folder/'diagnostic.json')['rgb']
                continue
            target=source@turn(np.linspace(0,delta,9))
            controls=camera_inputs(K,source,target)
            t=stamp()
            zt=denoise(engine.dit,noise,engine.context,clip,z,controls)
            rgb=decode(engine.vae,zt)
            duration=stamp()-t
            folder.mkdir(parents=True,exist_ok=True)
            np.save(folder/'render.npy',rgb)
            save(folder/'diagnostic.json',dict(key=key,noncausal=True,delta_deg=delta,seed=17,noise=digest(noise),
                video=digest(raw),rgb=digest(rgb),source_z=digest(z),source=source.tolist(),target=target.tolist(),
                denoise_decode_s=duration,code=sha(__file__)))
            print(key,delta,round(duration,3),digest(rgb)[:10],flush=True)
