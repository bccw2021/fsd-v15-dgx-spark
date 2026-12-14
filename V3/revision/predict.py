"""Causal-only forecasts. No diagnostic video, location labels, or future images."""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from V3.common import V,ROOT,read,save,sha,digest,stamp
from V3 import bridge,flash
from V3.drive import Drive,replay_cases
from V3.codec import decode
from V3.fetch import valid,path
from .paths import RUN,OLD,KEYS
from .fast import sample
from .second import spec

ARMS=('aligned','memory','fast','basefast','meanflow','cached')
HISTORY=('memory','fast')


def stage2(engine):
    # Replacing the third stage is safe only when both trained subsets match exactly.
    item=spec()
    assert valid(item,path(item)) and item==read(RUN/'stage2.json')
    from safetensors import safe_open
    with safe_open(str(flash.asset(flash.WEIGHTS)),framework='pt',device='cpu') as f:
        original={k for k in f.keys() if not k.startswith('alignment_loss.')}
    weights=load_file(str(path(item)))
    adapted={k:v for k,v in weights.items() if not k.startswith('alignment_loss.')}
    assert set(adapted)==original
    missing,unexpected=engine.dit.load_state_dict(adapted,strict=False)
    assert not unexpected and len(missing)==engine.identity['kept_base_tensors']
    save(RUN/'second-loaded.json',dict(**item,replaced=len(original),kept=len(missing),
                  alignment_only=sorted(set(weights)-original)))


def source(engine,shot,arm):
    if arm in ('basefast','meanflow','cached'):
        return bridge.condition(engine.vae,shot,engine.weight)
    f,depth,image,extra=shot.feature,shot.depth_m,shot.wide_rgb,{}
    shared=shot.driver['shared']
    assert digest(f)==shared['sha256'] and f.data_ptr()==shot.history_feature[-1:].data_ptr()
    if arm in HISTORY:
        from .memory import retrieve
        f,depth,image,extra=retrieve(shot)
    # Apply the full requested transform on the source side too. Never alter the requested target.
    req=shot.poses_m.copy()
    z,g,c,v=bridge.source(engine.vae,image,depth,shot.K,req)
    x=bridge.design(f,z,g,c,v)
    blind=x.clone()
    blind[...,:384]=0
    out=bridge.refine(z,x,engine.weight)
    other=bridge.refine(z,blind,engine.weight)
    assert not torch.equal(out,other) and torch.equal(z[:,:,:1],out[:,:,:1])
    info=dict(call=shared['call'],same_storage=True,shared_sha256=shared['sha256'],feature_used=digest(f),
              depth_sha256=digest(depth),depth_confidence=float(c.mean()),usable_fraction=float(v.float().mean()),
              source_initial_sha=digest(z),source_uve_sha=digest(out),source_masked_sha=digest(other),
              delta_uve_rms=float((out.float()-other.float()).square().mean().sqrt()),memory=extra)
    return out,req,info


def render(engine,shot,arm):
    t0=stamp()
    z,src,info=source(engine,shot,arm)
    t1=stamp()
    target=shot.poses_m
    control=flash.camera_inputs(shot.K,src,target)
    first=torch.as_tensor(shot.rgb,device='cuda').permute(2,0,1)[None].float()/127.5-1
    clip=engine.image.encode_image([first])
    noise=torch.randn(flash.SHAPE,generator=torch.Generator('cpu').manual_seed(17)).to('cuda',torch.bfloat16)
    t2=stamp()
    steps=2 if arm in ('basefast','fast') else 4
    out,method=sample(engine,noise,z,clip,control,steps)
    t3=stamp()
    rgb=decode(engine.vae,out)
    t4=stamp()
    trace=dict(variant=arm,shared=info,source_sha256=digest(z),noise_sha256=digest(noise),
        clip_sha256=digest(clip),latent_sha256=digest(out),camera_hashes={k:digest(v) for k,v in control.items()},
        source_c2w_m=src.tolist(),target_c2w_m=target.tolist(),method=method)
    times=dict(source=t1-t0,camera_clip_noise=t2-t1,flashrender=t3-t2,wan_decode=t4-t3)
    return rgb,trace,times


def predict(engine,driver,row,arm,code,dest):
    key=row['key']
    if dest.exists():
        saved=read(dest/'result.json')
        assert code==saved['code'] and saved['trace']['variant']==arm and saved['key']==key
        assert digest(np.load(dest/'rgb.npy'))==saved['rgb_sha256']
        return saved
    start=stamp()
    shot=driver.predict(row['source'],seed=17)
    mid=stamp()
    assert shot.driver['key']==key and shot.driver['cutoff_frame']==row['anchor']
    rgb,trace,times=render(engine,shot,arm)
    end=stamp()
    times.update(total=end-start,observation_uve_drive=mid-start,renderer=end-mid)
    assert not {'miniworld','V2.model','V2.atlas_views.runtime'} & sys.modules.keys()
    assert rgb.shape==(9,256,448,3) and rgb.dtype==np.uint8
    dest.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix='.part-') as tmp:
        p=Path(tmp)/key
        p.mkdir()
        for name,value in [('rgb',rgb),('K',shot.K),('input',shot.rgb)]:np.save(p/(name+'.npy'),value)
        save(p/'driver.json',shot.driver)
        meta=dict(key=key,source=row['source'],route=row['route'],seed=17,history=shot.driver['history_ids'],
            input_sha256=digest(shot.rgb),wide_sha256=digest(shot.wide_rgb),rgb_sha256=digest(rgb),
            driver_sha256=sha(p/'driver.json'),seconds=times,trace=trace,code=code,miniworld_loaded=False,
            checkpoint=spec()['name'] if arm=='meanflow' else flash.WEIGHTS,projection=engine.identity['projection_sha256'])
        save(p/'result.json',meta)
        os.rename(p,dest)
    print(arm,key,'%.4f s / %.4f DiT'%(times['total'],times['flashrender']),meta['rgb_sha256'][:10],flush=True)
    return meta


def seal(arm):
    files=['predict.py','fast.py','paths.py','bootstrap.py','run.sh','PLAN.md','second.py']
    if arm in HISTORY:files+=['memory.py']
    return {f:sha(Path(__file__).parent/f) for f in files}


@torch.no_grad()
def run(engine,args):
    driver=Drive()
    rows={r['key']:r for r in replay_cases()}
    assert len(rows)==47
    keys=list(dict.fromkeys((*KEYS,*rows)))
    assert set(args)<=set(ARMS) and ('meanflow' not in args or args[-1]=='meanflow')
    # Reproduce the original under the same runtime. Hold out checks until predictions exist.
    for key in ('tr2','curve-04'):
        predict(engine,driver,rows[key],'cached',seal('cached'),RUN/'warmup'/key)
    for arm in args:
        if arm=='meanflow':stage2(engine)
        code=seal(arm)
        subset=KEYS if arm in ('basefast','cached') else keys
        for key in subset:
            predict(engine,driver,rows[key],arm,code,RUN/arm/key)
        assert code==seal(arm)
        save(RUN/(arm+'-complete.json'),dict(arm=arm,keys=list(subset),code=code,
              peak_bytes=torch.cuda.max_memory_allocated()))
