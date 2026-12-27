"""GPU comparison. A real-source retake is never a prediction."""
from pathlib import Path
import os, tempfile, importlib
import numpy as np
import torch
import torch.nn.functional as F
from unittest.mock import patch
from V3.common import ROOT,read,save,digest,sha,stamp
from V3.flash import pack_camera,PROMPT
from V3.drive import replay_cases
from .upstream import pipe_for,RUN
A=ROOT/'runs/v3-reentry-20261214/anchor'
SEVEN=['curve-05','curve-07','curve-01','curve-03','curve-04','curve-06','curve-09']
OBSERVED=('real','retake','high')
OFFICIAL=(*OBSERVED,'draft','native','still')
def rotate(src,yaw):
    p=src.copy()
    a=np.deg2rad(yaw)
    c,s=np.cos(a),np.sin(a)
    r=np.tile(np.eye(4),(len(p),1,1))
    r[:,0,0]=r[:,2,2]=c
    r[:,0,2]=s
    r[:,2,0]=-s
    return p@r

def inputs(arm,key):
    path=A/key
    ref=read(path/'result.json')
    k=np.load(path/'K.npy')
    shot=np.load(path/'input.npy')
    assert digest(shot)==ref['input_sha256']
    target=np.array(ref['trace']['target_c2w_m'])
    src=target.copy()
    if arm in OBSERVED:
        root=RUN/'observed'/key
        item=read(root/'record.json')
        assert item['noncausal'] and item['cutoff']==ref['history'][-1]
        clip=np.load(root/(arm+'.npy'))
        assert digest(clip)==item['rgb_sha256'][arm]
        if arm!='real':
            yaw=np.load(root/'yaw.npy')
            assert digest(yaw)==item['rgb_sha256']['yaw'] and yaw[0]==0 and abs(yaw[-1])==8
            src=rotate(src,yaw)
    elif arm=='still':
        clip=np.repeat(shot[None],9,axis=0)
        src=np.tile(np.eye(4),(9,1,1))
    elif arm in ('draft','native'):
        clip=np.load(path/'draft.npy')
        assert digest(clip)==ref['draft_sha256']
    else:raise ValueError(arm)
    if arm!='high':assert np.array_equal(shot,clip[0])
    return ref,k,src,target,clip

def official(ctx,arm,key):
    pipe=pipe_for(ctx)
    ref,k,src,tgt,clip=inputs(arm,key)
    high=arm in ('native','high')
    mark=[]
    captured={}
    original=pipe.model_fn
    def capture(**kw):
        if not mark:
            for name in ['latents','y','cond_plucker_embedding','control_camera_latents_input','rel_pose_embedding','clip_feature']:
                captured[name]=kw[name]
        mark.append(stamp())
        return original(**kw)
    convert=pipe.vae_output_to_video
    decode=pipe.vae.decode
    def early(*args,**kw):
        mark.append(stamp())
        captured['out']=args[0]
        return decode(*args,**kw)
    def view(decoded):
        captured['decoded']=decoded
        return convert(decoded)
    start=stamp()
    video=torch.as_tensor(clip,device='cuda').permute(0,3,1,2).float()/127.5-1
    if arm=='native':
        video=F.interpolate(video,size=(480,832),mode='bicubic',align_corners=False).clamp(-1,1)
    video=video.permute(1,0,2,3)[None].contiguous()
    st,tt=[torch.as_tensor(q,dtype=torch.float32) for q in (src,tgt)]
    rel=(torch.linalg.inv(st.double())@tt.double())[:,:3,:].reshape(1,9,12).to('cuda',torch.float32)
    def cached(text,positive,device):
        # The pipeline may forward positive=None. Dispatch by validated prompt.
        assert text in (PROMPT,'')
        return ctx.e.context if text==PROMPT else torch.zeros_like(ctx.e.context)
    with patch.object(pipe.prompter,'encode_prompt',cached),patch.object(pipe,'model_fn',capture),patch.object(pipe.vae,'decode',early),patch.object(pipe,'vae_output_to_video',view):
        frames=pipe(prompt=PROMPT,cond_video=video,first_frame=video[:,:,0],
            traj=pack_camera(k,tt,'cuda'),traj_cond=pack_camera(k,st,'cuda'),
            rel_poses=rel,height=video.shape[-2],width=video.shape[-1],num_frames=9,seed=17,
            inference_mode='any',num_inference_steps=4,progress_bar_cmd=lambda x:x)
    end=stamp()
    assert len(mark)==5
    raw=captured.pop('decoded')[0].transpose(0,1).float().clamp(-1,1)
    native=((raw+1)*127.5).round().byte().permute(0,2,3,1).contiguous().cpu().numpy()
    if high:raw=F.interpolate(raw,size=(256,448),mode='area')
    rgb=((raw+1)*127.5).round().byte().permute(0,2,3,1).contiguous().cpu().numpy()
    elapsed=stamp()-start
    hashes={n:digest(t) for n,t in captured.items()}
    if not high:
        assert hashes['latents']==ref['trace']['noise_sha256']
        assert hashes['clip_feature']==ref['trace']['clip_sha256']
        assert hashes['control_camera_latents_input']==ref['trace']['camera_hashes']['control_camera_latents_input']
    files={'official_pil':np.stack([np.asarray(f) for f in frames])}
    if high:files.update(native=native)
    report=dict(stage='official pipeline, controlled metadata',noncausal=arm in OBSERVED,source_rgb_sha256=digest(clip),
        input_sha256=ref['input_sha256'],seed=17,steps=4,checkpoint=read(RUN/'loaded.json')['sha256'],
        source_c2w_m=src.tolist(),target_c2w_m=tgt.tolist(),hashes=hashes,source_shape=list(video.shape),
        seconds=dict(total=end-start,pre=mark[0]-start,flashrender=mark[-1]-mark[0],decode_pil=end-mark[-1],incl_standard_rgb=elapsed))
    return rgb,files,report

def run(ctx,name):
    if name=='load':pipe_for(ctx);return
    arm,_,scope=name.partition('_')
    assert scope in ('','full')
    rows={r['key']:r for r in replay_cases()}
    order=list(dict.fromkeys(SEVEN+list(rows))) if scope else SEVEN
    files=['experiment.py','upstream.py','worker.py','run.sh','PLAN.md']
    op=official
    if arm not in OFFICIAL:
        spec=importlib.import_module('.'+arm,package='V3.official')
        files+=[arm+'.py',*spec.dependencies]
        op=spec.infer
    code={n:sha(Path(__file__).parent/n) for n in files}
    records={}
    for key in order:
        folder=RUN/arm/key
        if folder.exists():
            m=read(folder/'result.json')
            assert m['code']==code and digest(np.load(folder/'rgb.npy'))==m['rgb_sha256']
        else:
            rgb,other,m=op(ctx,arm,key)
            assert rgb.shape==(9,256,448,3) and rgb.dtype==np.uint8
            m.update(rgb_sha256=digest(rgb),key=key,arm=arm,code=code,cutoff=rows[key]['anchor'],route=rows[key]['route'])
            folder.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
                p=Path(tmp)/key
                p.mkdir()
                for k,v in dict(rgb=rgb,**other).items():np.save(p/(k+'.npy'),v)
                save(p/'result.json',m)
                os.rename(p,folder)
            print(arm,key,round(m['seconds']['total'],4),flush=True)
        records[key]=sha(folder/'result.json')
    save(RUN/f'{arm}-{len(order)}.json',dict(arm=arm,keys=order,records=records,code=code))
