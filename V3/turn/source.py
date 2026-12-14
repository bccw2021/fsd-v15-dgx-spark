"""The forecast-only path. No label files or recorded future poses."""
import numpy as np
import torch
from torch.nn import functional as F
from V3 import bridge
from V3.codec import encode
from V3.common import digest


def proposal(wide, grid):
    """No clamped texture samples. Fill unsupported rays with a smooth, low-frequency colour prior."""
    uv = grid*grid.new_tensor([448/832,1.])
    pos = (uv+1)*grid.new_tensor([416.,128.])-.5
    inside = ((pos>=0)&(pos<=pos.new_tensor([831.,255.]))).all(-1)
    sampled = F.grid_sample(wide[-1:].expand(8,-1,-1,-1),uv,align_corners=False)
    # Exclude the last 8 sensor columns on either side. Six broad bins describe sky/ground.
    tone = F.adaptive_avg_pool2d(wide[-1:,:,:,8:-8],(6,2))
    # At most 12 RGB codes of broad, horizontal variation. No repeated pixel rows or vehicle outlines.
    tone = F.avg_pool2d(F.pad(tone,(0,0,1,1),mode='replicate'),(3,1),1)
    weights = (.5+uv[:,:,:,0:1]*.28).permute(0,3,1,2).clamp(.03,.97)
    gy = torch.stack((torch.zeros_like(uv[...,1]),uv[...,1]),-1)
    # Interpolate broad top/bottom colours, with no access to a clamped camera-edge pixel.
    a,b = (F.grid_sample(c.expand(8,-1,-1,-1),gy,align_corners=True,padding_mode='border')
           for c in tone.chunk(2,-1))
    fill = (a+b)*.5+(weights-.5)*(b-a).clamp(-.1,.1)
    return torch.where(inside[:,None],sampled,fill),~inside


@torch.no_grad()
def build(engine,driver,shot,arm):
    from V3.common import stamp
    anchor=shot.feature
    shared=shot.driver['shared']
    assert anchor.data_ptr()==shot.history_feature[-1:].data_ptr() and digest(anchor)==shared['sha256']
    grid,c,v=bridge.observation_grid(shot.depth_m,shot.K,shot.poses_m)
    wide=torch.as_tensor(shot.history_wide_rgb,device=grid.device).permute(0,3,1,2).float()/127.5-1
    assert wide.shape==(4,3,256,832) and torch.isfinite(grid).all()
    raw,outside=proposal(wide,grid)
    retrieved=torch.zeros_like(outside)
    current=torch.zeros_like(outside)
    extra={}
    start=stamp()
    if arm in ('search','tuned'):
        from .retrieve import lookup
        raw,current,retrieved,extra=lookup(driver.encoder,shot,wide,grid,raw,outside)
    search_s=stamp()-start
    assert not ((retrieved|current)&~outside).any() and not (current&retrieved).any()
    void=outside&~(retrieved|current)
    draft=torch.cat([wide[-1:,:,:,192:640],raw],0)
    assert torch.isfinite(draft).all()
    z=encode(engine.vae,draft)
    x=bridge.design(anchor,z,grid,c,v)
    out=bridge.refine(z,x,engine.weight)
    x[...,:384]=0
    blind=bridge.refine(z,x,engine.weight)
    assert not torch.equal(blind,out) and torch.equal(z[:,:,:1],out[:,:,:1])
    info=dict(call=shared['call'],same_storage=True,shared_sha256=shared['sha256'],feature_used=digest(anchor),
              depth_sha256=digest(shot.depth_m),usable_fraction=float(v.float().mean()),depth_confidence=float(c.mean()),
              source_initial_sha=digest(z),source_uve_sha=digest(out),source_masked_sha=digest(blind),
              delta_uve_rms=float((out.float()-blind.float()).square().mean().sqrt()),
              retrieval=extra, mask_counts={k:m.sum((1,2)).tolist() for k,m in
              [('outside',outside),('retrieved',retrieved),('current',current),('void',void)]})
    return out,info,draft,dict(outside=outside,retrieved=retrieved,current=current,void=void),search_s
