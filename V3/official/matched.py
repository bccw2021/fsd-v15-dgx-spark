"""Official 2-step ablation. Reuse the seven 4-step outputs unchanged."""
from unittest.mock import patch
import torch
import numpy as np
from V3.common import digest,sha,read,stamp
from V3.flash import PROMPT,pack_camera
from .experiment import RUN,inputs,pipe_for
dependencies=[]

def infer(ctx,arm,key):
    pipe=pipe_for(ctx)
    ref,k,src,tgt,clip=inputs('draft',key)
    prior=RUN/'draft'/key
    old=read(prior/'result.json')
    assert sha(prior/'result.json')==read(RUN/'draft-47.json')['records'][key]
    assert digest(clip)==old['source_rgb_sha256'] and np.array_equal(src,tgt)
    steps=ref['trace']['method']['steps']
    if steps==4:
        files={name:np.load(prior/(name+'.npy')) for name in ('rgb','official_pil')}
        assert old['steps']==steps and digest(files['rgb'])==old['rgb_sha256']
        old['reused']=sha(prior/'result.json')
        return files.pop('rgb'),files,old
    assert steps==2
    marks=[]
    features={}
    original=pipe.model_fn
    convert=pipe.vae_output_to_video
    decode=pipe.vae.decode
    def model(**kw):
        if not marks:features.update({n:kw[n] for n in old['hashes'] if n!='out'})
        marks.append(stamp())
        return original(**kw)
    def early(*args,**kw):
        marks.append(stamp())
        features['out']=args[0]
        return decode(*args,**kw)
    def view(decoded):
        features['decoded']=decoded
        return convert(decoded)
    def cached(text,positive,device):
        assert text in (PROMPT,'')
        return ctx.e.context if text==PROMPT else torch.zeros_like(ctx.e.context)
    start=stamp()
    video=torch.as_tensor(clip,device='cuda').permute(0,3,1,2).float()/127.5-1
    video=video.permute(1,0,2,3)[None].contiguous()
    st,tt=[torch.as_tensor(q,dtype=torch.float32) for q in (src,tgt)]
    rel=(torch.linalg.inv(st.double())@tt.double())[:,:3,:].reshape(1,9,12).to('cuda',torch.float32)
    with patch.object(pipe.prompter,'encode_prompt',cached),patch.object(pipe,'model_fn',model),patch.object(pipe.vae,'decode',early),patch.object(pipe,'vae_output_to_video',view):
        frames=pipe(prompt=PROMPT,cond_video=video,first_frame=video[:,:,0],
            traj=pack_camera(k,tt,'cuda'),traj_cond=pack_camera(k,st,'cuda'),
            rel_poses=rel,height=256,width=448,num_frames=9,seed=17,
            inference_mode='any',num_inference_steps=steps,progress_bar_cmd=lambda x:x)
    end=stamp()
    assert len(marks)==steps+1
    raw=features.pop('decoded')[0].transpose(0,1).float().clamp(-1,1)
    rgb=((raw+1)*127.5).round().byte().permute(0,2,3,1).contiguous().cpu().numpy()
    elapsed=stamp()-start
    times=pipe.scheduler.timesteps.tolist()
    assert np.allclose(times,ref['trace']['method']['times'],rtol=0,atol=.001)
    hashes={n:digest(t) for n,t in features.items()}
    assert all(v==old['hashes'][n] for n,v in hashes.items() if n!='out')
    report=dict(stage=old['stage'],noncausal=False,source_rgb_sha256=digest(clip),input_sha256=ref['input_sha256'],
        seed=17,steps=steps,times=times,checkpoint=read(RUN/'loaded.json')['sha256'],source_c2w_m=src.tolist(),
        target_c2w_m=tgt.tolist(),hashes=hashes,source_shape=list(video.shape),
        seconds=dict(total=end-start,pre=marks[0]-start,flashrender=marks[-1]-marks[0],decode_pil=end-marks[-1],incl_standard_rgb=elapsed))
    return rgb,{'official_pil':np.stack([np.asarray(f) for f in frames])},report
