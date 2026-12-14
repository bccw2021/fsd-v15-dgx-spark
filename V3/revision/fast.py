"""Reuse fixed conditioning within ONE forecast. No other request can reuse this cache."""
from contextlib import ExitStack,contextmanager
from unittest.mock import patch
import torch
from V3.kernel import model_fn_wan_video
from V3.flash import scheduler


@contextmanager
def fixed_conditions(dit):
    # The source/target cameras, text and image are constant during the four steps.
    # Never cache hidden states, queries or the self-attention keys/values.
    memo={}
    def cached(layer):
        original=layer.forward
        def first(*args,**kwargs):
            if layer not in memo:
                memo[layer]=original(*args,**kwargs)
            return memo[layer]
        return first
    with ExitStack() as patches:
        layers=[dit.control_adapter,dit.text_embedding,dit.img_emb,dit.rel_pose_embedding]
        for block in dit.blocks:
            attn=block.cross_attn
            layers.extend([attn.k,attn.v,attn.k_img,attn.v_img,block.self_attn.rope_phase_qk,block.self_attn.rope_phase_vo])
        for layer in layers:
            patches.enter_context(patch.object(layer,'forward',cached(layer)))
        try:
            yield memo
        finally:
            memo.clear()


def sample(engine,noise,z,clip,controls,steps):
    if steps not in (2,4):
        raise ValueError(steps)
    sched=scheduler()
    sched.set_timesteps(steps,shift=5)
    x=noise
    times=sched.timesteps.to(noise.device)
    with fixed_conditions(engine.dit) as outputs:
        for index,t in enumerate(sched.timesteps):
            a=times[index:index+1]
            b=times[index+1:index+2] if index+1<steps else torch.zeros_like(a)
            with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
                v,_=model_fn_wan_video(dit=engine.dit,latents=x,timestep=a,timestep_r=b,
                    context=engine.context,clip_feature=clip,y=z,**controls)
            x=sched.step(v,t,x)
        count=len(outputs)
        assert count==4+len(engine.dit.blocks)*6
    return x,dict(steps=steps,times=sched.timesteps.tolist(),static_modules=count,cache_scope='one forecast')
