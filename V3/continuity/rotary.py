"""Single-request rotation cache, independent of dynamic Q,K,V. Original complex phases."""
from contextlib import contextmanager,ExitStack
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from V3.vendor.wan_video_dit import rope_apply
from V3.revision.fast import fixed_conditions
from V3.kernel import model_fn_wan_video
from V3.flash import scheduler


@triton.jit
def _rotate(X,R,Y,N:tl.constexpr,CONJ:tl.constexpr,BLOCK:tl.constexpr):
    idx=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    x=tl.load(X+idx,idx<N,0.).to(tl.float64)
    r=tl.load(R+idx,idx<N,0.).to(tl.float64)
    a,b=tl.split(tl.reshape(x,(BLOCK//2,2)))
    c,d=tl.split(tl.reshape(r,(BLOCK//2,2)))
    if CONJ:
        d=-d
    real=a*c-b*d
    imag=a*d+b*c
    y=tl.reshape(tl.join(real,imag),(BLOCK,))
    tl.store(Y+idx,y.to(tl.float32),idx<N)


def matrices(phase,freqs,heads):
    ph=phase.reshape(*phase.shape[:2],heads,-1)
    # Match V3.vendor.wan_video_dit.rope_apply including the type promotion.
    ph=torch.nn.functional.pad(ph,(64-ph.shape[-1],0))
    z=torch.exp(1j*ph)
    if freqs is not None:z=freqs.unsqueeze(0)*z
    return torch.view_as_real(z).contiguous()


def rotate(x,r,conj=False,mode='fused'):
    assert r.numel()==x.numel() and x.ndim==3 and r.is_contiguous()
    if mode=='fused':
        y=torch.empty_like(x,memory_format=torch.contiguous_format)
        _rotate[(triton.cdiv(x.numel(),512),)](x.contiguous(),r,y,x.numel(),conj,512)
        return y
    v=torch.view_as_complex(x.double().reshape(r.shape))
    f=torch.view_as_complex(r)
    return torch.view_as_real(v*(f.conj() if conj else f)).flatten(2).to(x)


@contextmanager
def reusable(dit,mode,stats):
    # The caches live only inside this call. One absolute camera embedding per forward group.
    cache={}
    def wrapped(attn):
        def forward(x,freqs,abs_cam_emb=None):
            assert abs_cam_emb is not None and attn.head_dim==128
            if attn not in cache:
                cache[attn]=(matrices(attn.rope_phase_qk(abs_cam_emb),freqs,attn.num_heads),
                             matrices(attn.rope_phase_vo(abs_cam_emb),None,attn.num_heads))
            qk,vo=cache[attn]
            q=rotate(attn.norm_q(attn.q(x)),qk,False,mode)
            k=rotate(attn.norm_k(attn.k(x)),qk,False,mode)
            v=rotate(attn.v(x),vo,True,mode)
            return attn.o(rotate(attn.attn(q,k,v),vo,False,mode))
        return forward
    with ExitStack() as stack:
        for b in dit.blocks:
            stack.enter_context(patch.object(b.self_attn,'forward',wrapped(b.self_attn)))
        try:yield
        finally:
            stats.update(rotation=mode,blocks=len(cache),rotation_bytes=sum(t.nbytes for vs in cache.values() for t in vs))
            cache.clear()


def sample(engine,noise,z,clip,controls,steps,mode='fused'):
    if steps not in (2,3,4):raise ValueError(steps)
    sched=scheduler()
    sched.set_timesteps(steps,shift=5)
    x=noise
    times=sched.timesteps.to(noise.device)
    record={}
    with fixed_conditions(engine.dit) as outputs, reusable(engine.dit,mode,record):
        for index,t in enumerate(sched.timesteps):
            a=times[index:index+1]
            b=times[index+1:index+2] if index+1<steps else torch.zeros_like(a)
            with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
                v,_=model_fn_wan_video(dit=engine.dit,latents=x,timestep=a,timestep_r=b,
                    context=engine.context,clip_feature=clip,y=z,**controls)
            x=sched.step(v,t,x)
        count=len(outputs)
        assert count==4+len(engine.dit.blocks)*6
    assert record['blocks']==30
    return x,dict(steps=steps,times=sched.timesteps.tolist(),static_modules=count,cache_scope='one forecast',**record)
