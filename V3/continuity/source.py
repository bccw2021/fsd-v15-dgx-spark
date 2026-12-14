"""Extend only the missing support. Vehicle motion is a separate input hypothesis."""
import numpy as np
import torch
from V3 import bridge
from V3.codec import encode
from V3.common import digest,stamp
from V3.turn.source import proposal
from V3.turn.retrieve import lookup
from V3.turn.extra import fill,diffuse
from V3.memory.bank import observations,extend
from V3.memory.gate import LIMIT

def restrict(z, x, weight, gain):
    if gain is None:
        return bridge.refine(z,x,weight)
    delta=(x@weight).permute(3,0,1,2)[None]
    return torch.cat([z[:,:,:1], (z[:,:,1:].float()+gain*(.45*torch.tanh(delta/.45))).to(z)], 2)

def visibility(x):
    # confidence already includes the fraction of valid rays, so do not square it
    return torch.minimum(x[...,400:404],x[...,404:408]).mean(-1)[None,None].clamp(0,1)

@torch.no_grad()
def build(engine,driver,shot,arm,head):
    flip=False
    im,expanded,times,speed,history=observations(shot,flip)
    anchor=shot.feature
    shared=shot.driver['shared']
    assert anchor.data_ptr()==shot.history_feature[-1:].data_ptr() and digest(anchor)==shared['sha256']
    grid,c,v=bridge.observation_grid(shot.depth_m,shot.K,shot.poses_m)
    wide=torch.as_tensor(shot.history_wide_rgb,device=grid.device).permute(0,3,1,2).float()/127.5-1
    raw,outside=proposal(wide,grid)
    start=stamp()
    raw,current,retrieved,meta=lookup(driver.encoder,shot,wide,grid,raw,outside)
    raw,added=fill(raw,outside&~(current|retrieved),grid,expanded)
    current=current|added
    unresolved=outside&~(retrieved|current)
    raw,source=extend(shot,driver.encoder,im,times,speed,wide,raw,unresolved,history)
    assert not ((source>=0)&~unresolved).any()
    if (source>=0).any():
        raw=diffuse(unresolved&(source<0),raw)
    retrieved=retrieved|(source>=0)
    tracking=dict(seconds=0.,proposals=[])
    area=None
    if arm=='bound':
        from V3.memory.motion import compensate
        raw,tracking=compensate(shot,raw,wide,grid,meta,flip)
    else:
        from .transport import project
        raw,tracking,area=project(shot,raw,wide,grid,meta,head)
    t=stamp()-start
    meta.update(bank=history,tracking=tracking)
    masks=dict(outside=outside,current=current,retrieved=retrieved,void=outside&~(retrieved|current))
    draft=torch.cat((wide[-1:,:,:,192:-192],raw),0)
    z=encode(engine.vae,draft)
    x=bridge.design(anchor,z,grid,c,v)
    pose=shot.poses_m[-1]
    large=abs(np.degrees(np.arctan2(pose[0,2],pose[2,2])))>LIMIT
    gain=visibility(x) if large else None
    if area is not None:gain=gain*(1-area[:,0][None,None])
    out=restrict(z,x,engine.weight,gain)
    if large:
        unsupported=(gain==0).expand_as(out[:,:,1:])
        assert torch.equal(out[:,:,1:][unsupported],z[:,:,1:][unsupported])
        meta['support']=dict(zero=int((gain==0).sum()),total=gain.numel(),mean=float(gain.mean()),
                             object_sum=float(area.sum()) if area is not None else 0.)

    x[...,:384]=0
    blind=restrict(z,x,engine.weight,gain)
    assert not torch.equal(blind,out) and torch.equal(z[:,:,:1],out[:,:,:1])
    info=dict(call=shared['call'],same_storage=True,shared_sha256=shared['sha256'],feature_used=digest(anchor),
        depth_sha256=digest(shot.depth_m),usable_fraction=float(v.float().mean()),depth_confidence=float(c.mean()),
        source_initial_sha=digest(z),source_uve_sha=digest(out),source_masked_sha=digest(blind),
        delta_uve_rms=float((out.float()-blind.float()).square().mean().sqrt()),retrieval=meta,
        mask_counts={n:m.sum((1,2)).tolist() for n,m in masks.items()})
    return out,info,draft,masks,t,source,area
