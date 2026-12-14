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
from .paths import RUN,ARMS
from .source import build

from .gate import apply,restore,CKPT
from .predict import seal as base_seal

def seal():
    return {**base_seal('focus'),**{n:sha(Path(__file__).parent/n) for n in ('guard.py','gate.py','READOUT.md')}}

def predict(engine,driver,row,net,code,ckpt):
    arm='guard'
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
    z,info,draft,masks,search_s,source_ids=build(engine,driver,shot,"focus")
    t2=stamp()
    pose=shot.poses_m
    controls=flash.camera_inputs(shot.K,pose,pose)
    from V3.turn.adapter import bind
    bind(engine.dit,masks)
    first=torch.as_tensor(shot.rgb,device='cuda').permute(2,0,1)[None].float()/127.5-1
    clip=engine.image.encode_image([first])
    noise=torch.randn(flash.SHAPE,generator=torch.Generator('cpu').manual_seed(17)).to('cuda',torch.bfloat16)
    t3=stamp()
    out,method=sample(engine,noise,z,clip,controls,4)
    t4=stamp()
    original=out
    out,alpha=apply(net,z,out,masks['void'],pose)
    t5=stamp()
    rgb=decode(engine.vae,out)
    end=stamp()
    assert rgb.shape==(9,256,448,3) and rgb.dtype==np.uint8 and not {'miniworld','V2.model','V2.atlas_views.runtime'}&sys.modules.keys()
    det=info['retrieval']['tracking']['seconds']
    times=dict(total=end-t0+det,detector_cpu=det,observed_pipeline=end-t0,observation_uve_drive=t1-t0,source=t2-t1,renderer=end-t1,camera_clip_noise=t3-t2,
               flashrender=t4-t3,feature_gate=t5-t4,wan_decode=end-t5)
    trace=dict(variant=arm,shared=info,source_sha256=digest(z),noise_sha256=digest(noise),clip_sha256=digest(clip),
        latent_sha256=digest(out),camera_hashes={k:digest(v) for k,v in controls.items()},
        source_c2w_m=pose.tolist(),target_c2w_m=pose.tolist(),method=method)
    trace['prior_latent_sha']=digest(original)
    trace['gate_applied']=alpha is not None
    trace['mean_gate']=None if alpha is None else float(alpha.mean())
    # Offline reconstruction diagnostic. Exclude this extra pass from forecast time.
    if alpha is not None:
        diagnostic=decode(engine.vae,z)
        trace['condition_rgb_sha']=digest(diagnostic)
    draft=((draft.permute(0,2,3,1)+1)*127.5).round().byte().cpu().numpy()
    assert np.array_equal(draft[0],shot.rgb)
    folder.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=folder.parent,prefix='.pending-') as tmp:
        p=Path(tmp)/key
        p.mkdir()
        for name,val in [('input',shot.rgb),('K',shot.K),('rgb',rgb),('draft',draft)]:np.save(p/(name+'.npy'),val)
        np.savez_compressed(p/'masks.npz',**{k:v.cpu().numpy() for k,v in masks.items()})
        np.save(p/'source_ids.npy',source_ids.cpu().numpy())
        if alpha is not None:
            np.save(p/'condition.npy',diagnostic)
            np.save(p/'alpha.npy',alpha.cpu().numpy())
        save(p/'driver.json',shot.driver)
        meta=dict(key=key,source=row['source'],route=row['route'],seed=17,history=shot.driver['history_ids'],
            input_sha256=digest(shot.rgb),wide_sha256=digest(shot.wide_rgb),rgb_sha256=digest(rgb),draft_sha256=digest(draft),
            driver_sha256=sha(p/'driver.json'),masks_sha256=sha(p/'masks.npz'),seconds=times,lookup_s=search_s,
            trace=trace,code=code,miniworld_loaded=False,tuning=ckpt,checkpoint=flash.WEIGHTS,projection=engine.identity['projection_sha256'])
        save(p/'result.json',meta)
        os.rename(p,folder)
    print(arm,key,round(times['total'],3),'s',round(search_s,4),'lookup',*[info['mask_counts'][a][-1] for a in ('outside','retrieved','current','void')],flush=True)


@torch.no_grad()
def main():
    import platform
    from V3.turn.adapter import install
    from V3.drive import Drive
    from V3.turn.paths import PRIOR
    t=stamp()
    torch.manual_seed(17)
    engine=flash.Renderer()
    assert engine.identity==read(PRIOR/'predict-init.json')['model']
    driver=Drive()
    manifest=read(RUN/'fit/summary.json')
    path=RUN/'fit/adapter.pt'
    assert sha(path)==manifest['sha256']
    state=torch.load(path,map_location='cpu',weights_only=True)
    assert state['step']==manifest['steps'] and state['epoch']==1
    rank=install(engine.dit)
    rank.load_state_dict(state['model'])
    rank.requires_grad_(False).eval()
    net=restore('cuda')
    assert not any(p.requires_grad for p in engine.dit.parameters())
    ckpt=dict(sha256=sha(path),step=state['step'],gate_sha=sha(CKPT))
    info=dict(model=engine.identity,init_s=stamp()-t,torch=str(torch.__version__),cuda=torch.version.cuda,
              python=platform.python_version(),device=torch.cuda.get_device_name(),args=sys.argv[1:])
    save(RUN/'guard-init.json',info)
    print('guard ready',info['init_s'])
    rows={r['key']:r for r in replay_cases()}
    order=list(dict.fromkeys((*KEYS,*rows)))
    assert len(order)==47
    code=seal()
    for k in order:predict(engine,driver,rows[k],net,code,ckpt)
    assert code==seal()
    save(RUN/'guard-complete.json',dict(arm='guard',keys=order,code=code,peak_bytes=torch.cuda.max_memory_allocated(),tuning=ckpt))

if __name__=='__main__':main()
