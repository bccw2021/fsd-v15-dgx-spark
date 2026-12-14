"""Compare the cached and uncached implementation on matching real, causal inputs."""
import torch
from V3.common import ROOT,read,save,digest,stamp
from V3.flash import SHAPE,camera_inputs
from V3.turn.adapter import bind
from V3.revision.fast import sample as original
from V3.visibility.source import build
from .rotary import sample,matrices,rotate,rope_apply

RUN=ROOT/'runs/v3-continuity-20261214'
def run(arm,engine,driver,net,extra,ckpt,rows):
    data={}
    for key in ['curve-01','tr2']:
        shot=driver.predict(rows[key]['source'],seed=17)
        z,info,draft,masks,*_=build(engine,driver,shot,'object',extra)
        bind(engine.dit,masks)
        pose=shot.poses_m
        controls=camera_inputs(shot.K,pose,pose)
        first=torch.as_tensor(shot.rgb,device='cuda').permute(2,0,1)[None].float()/127.5-1
        clip=engine.image.encode_image([first])
        noise=torch.randn(SHAPE,generator=torch.Generator('cpu').manual_seed(17)).to('cuda',torch.bfloat16)
        old=read(ROOT/'runs/v3-visibility-20261214/object'/key/'result.json')['trace']
        assert old['source_sha256']==digest(z) and old['noise_sha256']==digest(noise)
        t=stamp()
        ref,_=original(engine,noise,z,clip,controls,4)
        duration=stamp()-t
        rec=data[key]=dict(legacy_s=duration,identical_replay=digest(ref)==old['prior_latent_sha'],results=[])
        print('reference',key,duration,rec['identical_replay'])
        for mode in ['cached','fused','fused']:
            t=stamp()
            out,method=sample(engine,noise,z,clip,controls,4,mode)
            elapsed=stamp()-t
            rec['results'].append(dict(s=elapsed,method=method,changed=int((ref!=out).sum()),
                    max=float((ref-out).abs().max()),digest=digest(out)))
            print(mode,key,elapsed,rec['results'][-1]['changed'],rec['results'][-1]['max'])
        save(RUN/'probe.json',data)
