"""One extra frozen experiment. Fill only positions that still had no support."""
from pathlib import Path
import os, tempfile, time
import numpy as np
import torch
from torch.nn import functional as F

from V3.common import read,save,stamp,sha,digest
from V3 import bridge,flash
from V3.codec import encode,decode
from V3.drive import Drive,replay_cases
from V3.revision.fast import sample
from V3.revision.paths import KEYS
from .paths import RUN,PRIOR
from .source import proposal
from .retrieve import lookup
from .adapter import bind,restore
from .predict import seal


def diffuse(missing,raw):
    # Normalized convolution. Pull progressively coarser neighbours only at unsupported locations.
    # Exclude the blank prior at all scales. No mirrored vehicles or copied strips.
    if not missing.any():return raw
    support=(~missing)[:,None].float()
    fields=torch.cat((raw*support,support),1)
    y=raw
    estimates=[]
    for step in (2,4,8,16,32,64):
        reduced=F.avg_pool2d(fields,step)
        pooled=F.avg_pool2d(reduced,(3,5),stride=1,padding=(1,2),count_include_pad=False)
        up=F.interpolate(pooled,size=(256,448),mode='bilinear',align_corners=False)
        alpha=(up[:,3:]/.32).clamp(0.,1.)
        estimates.append((up[:,:3]/up[:,3:].clamp_min(1.e-6),alpha))
    for mu,alpha in estimates[::-1]:
        y=torch.lerp(y,mu,alpha)
    return torch.where(missing[:,None],y.clamp(-1,1),raw)


def fill(raw,void,grid,expanded):
    assert expanded.shape==(608,832,3) and expanded.dtype==np.uint8
    frame=torch.as_tensor(expanded,device=raw.device).permute(2,0,1).float()/127.5-1
    coords=grid*grid.new_tensor([448/832,256/608])
    uv=(coords+1)*grid.new_tensor([416.,304.])-.5
    ok=void&((uv>=0)&(uv<=grid.new_tensor([830.,607.]))).all(-1)
    texture=F.grid_sample(frame[None].expand(8,-1,-1,-1),coords,align_corners=False)
    base=torch.where(ok[:,None],texture,raw)
    return diffuse(void&~ok,base),ok


def source(engine,driver,shot,row):
    k=shot.driver['key']
    path=RUN/'vertical'/(k+'.npy')
    assert sha(path)==row['sha256'] and row['anchor']==shot.driver['cutoff_frame']
    expanded=np.load(path,allow_pickle=False)
    assert row['time_s']==shot.history_times_s[-1] and np.array_equal(expanded[176:432],shot.wide_rgb)
    anchor=shot.feature
    shared=shot.driver['shared']
    assert anchor.data_ptr()==shot.history_feature[-1:].data_ptr() and digest(anchor)==shared['sha256']
    grid,c,v=bridge.observation_grid(shot.depth_m,shot.K,shot.poses_m)
    wide=torch.as_tensor(shot.history_wide_rgb,device=grid.device).permute(0,3,1,2).float()/127.5-1
    raw,outside=proposal(wide,grid)
    start=stamp()
    raw,current,retrieved,meta=lookup(driver.encoder,shot,wide,grid,raw,outside)
    t=stamp()-start
    raw,added=fill(raw,outside&~(current|retrieved),grid,expanded)
    current=current|added
    masks=dict(outside=outside,current=current,retrieved=retrieved,void=outside&~(retrieved|current))
    draft=torch.cat((wide[-1:,:,:,192:-192],raw),0)
    z=encode(engine.vae,draft)
    x=bridge.design(anchor,z,grid,c,v)
    out=bridge.refine(z,x,engine.weight)
    x[...,:384]=0
    blind=bridge.refine(z,x,engine.weight)
    assert not torch.equal(blind,out) and torch.equal(z[:,:,:1],out[:,:,:1])
    info=dict(call=shared['call'],same_storage=True,shared_sha256=shared['sha256'],feature_used=digest(anchor),
        depth_sha256=digest(shot.depth_m),usable_fraction=float(v.float().mean()),depth_confidence=float(c.mean()),
        source_initial_sha=digest(z),source_uve_sha=digest(out),source_masked_sha=digest(blind),
        delta_uve_rms=float((out.float()-blind.float()).square().mean().sqrt()),retrieval=meta,
        mask_counts={n:m.sum((1,2)).tolist() for n,m in masks.items()})
    return out,info,draft,masks,t,grid,dict(added=added.sum((1,2)).tolist(),sha256=row['sha256'])


@torch.no_grad()
def run(engine=None,driver=None):
    t=stamp()
    torch.manual_seed(17)
    if engine is None:engine=flash.Renderer()
    assert engine.identity==read(PRIOR/'predict-init.json')['model']
    if driver is None:driver=Drive()
    ckpt=restore(engine.dit)
    assert not any(p.requires_grad for p in engine.dit.parameters())
    print('supplement ready',stamp()-t)
    files=seal('tuned')
    for name in ('extra.py','SUPPLEMENT.md','vertical.py'):
        files[name]=sha(Path(__file__).parent/name)
    manifest=read(RUN/'vertical/index.json')
    packet={r['key']:r for r in manifest['rows']}
    rows={r['key']:r for r in replay_cases()}
    assert len(packet)==len(rows)==47 and rows.keys()==packet.keys()
    assert manifest['script_sha256']==files['vertical.py']
    keys=list(dict.fromkeys((*KEYS,*rows)))
    for key in keys:
        root=RUN/'sensor'/key
        row=rows[key]
        assert packet[key]['video_sha256']==row['video_sha256']
        if root.exists():
            result=read(root/'result.json')
            assert result['code']==files and result['rgb_sha256']==digest(np.load(root/'rgb.npy')) and result['tuning']==ckpt
            continue
        t0=stamp()
        shot=driver.predict(row['source'],seed=17)
        t1=stamp()
        z,info,draft,masks,lookup_s,grid,extent=source(engine,driver,shot,packet[key])
        t2=stamp()
        pose=shot.poses_m
        controls=flash.camera_inputs(shot.K,pose,pose)
        bind(engine.dit,masks)
        clip=engine.image.encode_image([torch.as_tensor(shot.rgb,device='cuda').permute(2,0,1)[None].float()/127.5-1])
        noise=torch.randn(flash.SHAPE,generator=torch.Generator('cpu').manual_seed(17)).to('cuda',torch.bfloat16)
        t3=stamp()
        out,method=sample(engine,noise,z,clip,controls,4)
        t4=stamp()
        rgb=decode(engine.vae,out)
        end=stamp()
        times=dict(total=end-t0,observation_uve_drive=t1-t0,source=t2-t1,renderer=end-t1,camera_clip_noise=t3-t2,
                   flashrender=t4-t3,wan_decode=end-t4)
        trace=dict(variant='sensor',shared=info,source_sha256=digest(z),noise_sha256=digest(noise),clip_sha256=digest(clip),
            latent_sha256=digest(out),camera_hashes={k:digest(v) for k,v in controls.items()},
            source_c2w_m=pose.tolist(),target_c2w_m=pose.tolist(),method=method)
        draft=((draft.permute(0,2,3,1)+1)*127.5).round().byte().cpu().numpy()
        assert np.array_equal(draft[0],shot.rgb) and shot.driver['key']==key
        root.parent.mkdir(exist_ok=True,parents=True)
        with tempfile.TemporaryDirectory(dir=root.parent,prefix='.pending-') as tmp:
            p=Path(tmp)/key
            p.mkdir()
            for n,q in [('input',shot.rgb),('K',shot.K),('rgb',rgb),('draft',draft)]:np.save(p/(n+'.npy'),q)
            np.savez_compressed(p/'masks.npz',**{k:v.cpu().numpy() for k,v in masks.items()})
            # Retain the exact out-of-bounds sample locations for a separate numerical audit.
            uv=(grid*grid.new_tensor([448/832,1])+1)*grid.new_tensor([416.,128.])-.5
            np.save(p/'coords.npy',uv[masks['outside']].cpu().numpy())
            extent['coords_sha256']=sha(p/'coords.npy')
            save(p/'driver.json',shot.driver)
            save(p/'result.json',dict(key=key,source=row['source'],route=row['route'],seed=17,history=shot.driver['history_ids'],
                input_sha256=digest(shot.rgb),wide_sha256=digest(shot.wide_rgb),rgb_sha256=digest(rgb),draft_sha256=digest(draft),
                driver_sha256=sha(p/'driver.json'),masks_sha256=sha(p/'masks.npz'),seconds=times,lookup_s=lookup_s,vertical=extent,
                trace=trace,code=files,miniworld_loaded=False,tuning=ckpt,checkpoint=flash.WEIGHTS,projection=engine.identity['projection_sha256']))
            os.rename(p,root)
        print('sensor',key,round(times['total'],3),'seconds',sum(extent['added']),'added')
    save(RUN/'sensor-complete.json',dict(arm='sensor',keys=keys,code=files,tuning=ckpt,
            peak_bytes=torch.cuda.max_memory_allocated(),vertical_manifest=sha(RUN/'vertical/index.json')))

if __name__=='__main__':run()
