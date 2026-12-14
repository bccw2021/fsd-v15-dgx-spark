"""Exact paired 47-window replay without future frames."""
import sys,os,tempfile
from pathlib import Path
import numpy as np
import torch
from V3.common import read,save,digest,sha,stamp,ROOT
from V3 import flash
from V3.drive import replay_cases
from V3.codec import decode
from V3.revision.fast import sample
from V3.revision.paths import KEYS
from .paths import RUN,PRIOR
from .source import build

def seal(arm):
    names=['source.py','predict.py','launch.py','paths.py','run.sh','PLAN.md']
    if arm!='mask': names+=['retrieve.py']
    if arm=='tuned': names+=['adapter.py','train.py']
    return {p:sha(Path(__file__).parent/p) for p in names}

def predict(engine,driver,row,arm,code,ckpt):
    key=row['key']
    folder=RUN/arm/key
    if folder.exists():
        prev=read(folder/'result.json')
        assert prev['code']==code and prev['tuning']==ckpt and prev['rgb_sha256']==digest(np.load(folder/'rgb.npy'))
        return
    t0=stamp()
    shot=driver.predict(row['source'],seed=17)
    t1=stamp()
    assert shot.driver['key']==key and shot.driver['cutoff_frame']==row['anchor']
    z,info,draft,masks,search_s=build(engine,driver,shot,arm)
    t2=stamp()
    pose=shot.poses_m
    controls=flash.camera_inputs(shot.K,pose,pose)
    if arm=='tuned':
        from .adapter import bind
        bind(engine.dit,masks)
    first=torch.as_tensor(shot.rgb,device='cuda').permute(2,0,1)[None].float()/127.5-1
    clip=engine.image.encode_image([first])
    noise=torch.randn(flash.SHAPE,generator=torch.Generator('cpu').manual_seed(17)).to('cuda',torch.bfloat16)
    t3=stamp()
    out,method=sample(engine,noise,z,clip,controls,4)
    t4=stamp()
    rgb=decode(engine.vae,out)
    end=stamp()
    assert rgb.shape==(9,256,448,3) and rgb.dtype==np.uint8 and not {'miniworld','V2.model','V2.atlas_views.runtime'}&sys.modules.keys()
    times=dict(total=end-t0,observation_uve_drive=t1-t0,source=t2-t1,renderer=end-t1,camera_clip_noise=t3-t2,
               flashrender=t4-t3,wan_decode=end-t4)
    trace=dict(variant=arm,shared=info,source_sha256=digest(z),noise_sha256=digest(noise),clip_sha256=digest(clip),
        latent_sha256=digest(out),camera_hashes={k:digest(v) for k,v in controls.items()},
        source_c2w_m=pose.tolist(),target_c2w_m=pose.tolist(),method=method)
    draft=((draft.permute(0,2,3,1)+1)*127.5).round().byte().cpu().numpy()
    assert np.array_equal(draft[0],shot.rgb)
    folder.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=folder.parent,prefix='.pending-') as tmp:
        p=Path(tmp)/key
        p.mkdir()
        for name,val in [('input',shot.rgb),('K',shot.K),('rgb',rgb),('draft',draft)]:np.save(p/(name+'.npy'),val)
        np.savez_compressed(p/'masks.npz',**{k:v.cpu().numpy() for k,v in masks.items()})
        save(p/'driver.json',shot.driver)
        meta=dict(key=key,source=row['source'],route=row['route'],seed=17,history=shot.driver['history_ids'],
            input_sha256=digest(shot.rgb),wide_sha256=digest(shot.wide_rgb),rgb_sha256=digest(rgb),draft_sha256=digest(draft),
            driver_sha256=sha(p/'driver.json'),masks_sha256=sha(p/'masks.npz'),seconds=times,lookup_s=search_s,
            trace=trace,code=code,miniworld_loaded=False,tuning=ckpt,checkpoint=flash.WEIGHTS,projection=engine.identity['projection_sha256'])
        save(p/'result.json',meta)
        os.rename(p,folder)
    print(arm,key,round(times['total'],3),'s',round(search_s,4),'lookup',*[info['mask_counts'][a][-1] for a in ('outside','retrieved','current','void')],flush=True)

@torch.no_grad()
def run(engine,driver,arm):
    ckpt=None
    if arm=='tuned':
        from .adapter import restore
        ckpt=restore(engine.dit)
    rows={r['key']:r for r in replay_cases()}
    assert len(rows)==47 and not any(p.requires_grad for p in engine.dit.parameters())
    order=list(dict.fromkeys((*KEYS,*rows)))
    code=seal(arm)
    for k in order:predict(engine,driver,rows[k],arm,code,ckpt)
    assert code==seal(arm)
    save(RUN/(arm+'-complete.json'),dict(arm=arm,keys=order,code=code,peak_bytes=torch.cuda.max_memory_allocated(),tuning=ckpt))
