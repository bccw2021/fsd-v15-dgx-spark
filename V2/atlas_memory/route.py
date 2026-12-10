"""Past-only lookup and missing-support routing. No teacher image or future pose."""
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from V2.atlas_views.detail import _travel, _sources, _project, _read, PATCHES


def outside(poses,K,dev):
    """Target patch centres whose directions leave the original field of view."""
    p=torch.as_tensor(poses,device=dev,dtype=torch.float64)
    if p.shape!=(61,4,4) or torch.any(p[:,:3,3]!=0) or not torch.allclose(p[0],torch.eye(4,device=dev,dtype=p.dtype)):
        raise ValueError('Expected 61 same-centre poses starting at identity')
    k=torch.as_tensor(K,device=dev,dtype=p.dtype)
    y,x=torch.meshgrid(torch.arange(16,device=dev),torch.arange(28,device=dev),indexing='ij')
    xy=torch.stack((16*x+7.5,16*y+7.5,torch.ones_like(x)),-1).reshape(1,PATCHES,3).to(p)
    uv=xy@(k@p[1:,:3,:3]@torch.linalg.inv(k)).transpose(1,2)
    u,v,z=uv.unbind(-1)
    return ((z<=0)|(u<0)|(v<0)|(u>447*z)|(v>255*z)).view(60,16,28)


def routing(new, support):
    if new.shape!=support.shape or support.shape!=(60,16,28):raise ValueError('incomplete camera sequence')
    valid=(support>=.25)&new
    read=valid.view(15,4,16,28).any(1)
    unknown=(~read)*new.view(15,4,16,28).float().mean(1)
    return valid,unknown


@torch.no_grad()
def retrieve(reader, detail, phase, early, late, depths, times, poses, K, speeds=None):
    dev=early.device
    if speeds is None or len(early)!=16 or len(late)!=16 or len(times)!=16 or len(depths)!=16:
        raise ValueError('Need exactly 16 observations and causal CAN')
    times=np.asarray(times)
    if not np.isfinite(times).all() or not (np.diff(times)>0).all():raise ValueError('non-monotone history')
    age,travel=_travel(times,speeds)
    new=outside(poses,K,dev)
    cam=torch.as_tensor(poses,device=dev,dtype=torch.float32)
    intr=torch.as_tensor(K,device=dev,dtype=torch.float32)
    past=depths.clone()
    # _project treats its last entry as the current observation. Keep the slot,
    # but remove its depth, so earlier evidence requires two independent times.
    past[-1].zero_()
    xyz,valid,patch_ok=_sources(past,intr,travel)
    assert not valid[-1].any()
    e,f=[F.layer_norm(x.float().movedim(1,-1),(384,)) for x in (early,late)]
    bank=torch.cat([e,f],-1).reshape(-1,768)
    hp=e-F.avg_pool2d(e.movedim(-1,1),3,1,1,count_include_pad=False).movedim(1,-1)
    h=dict(bank=bank,hp=hp.reshape(-1,384),cutoff=bank[-PATCHES:],
           age=torch.as_tensor(age,device=dev,dtype=torch.float32))
    raw=[]; outputs=[early.new_zeros((1,64,16,28),dtype=torch.float32)]
    for j in range(0,60,8):
        part=cam[j+1:j+9]
        ids,mass,gate,edge,counts=_project(xyz,valid,patch_ok,part,intr)
        # If the observed input is absent there is no valid match, even on the border.
        if (ids>=15*PATCHES).any() or counts[:,0].sum()!=0:raise ValueError('cutoff entered past evidence')
        raw.append(gate.view(-1,16,28))
        gate=gate*new[j:j+len(part)].flatten()*(gate>=.25)
        if not torch.all((gate==0)|(ids>=0).any(1)):raise ValueError('invalid upstream candidates')
        h.update(ids=ids[None],mass=mass,gate=gate[None],edge=edge)
        progress=torch.arange(j+1,j+1+len(part),device=dev).float()/60
        outputs.append(_read(reader,detail,phase,h,progress,part[:,0,2].sign()))
    pooled=torch.cat(outputs)[None]
    raw=torch.cat(raw)
    supported,unknown=routing(new,raw)
    if not torch.isfinite(pooled).all() or pooled[0,0].any():raise ValueError('invalid history output')
    if pooled[:,1:].masked_select((unknown>0)[None,:,None].expand_as(pooled[:,1:])).any():
        raise ValueError('overlapping history and unknown routes')
    route=torch.cat((unknown.new_zeros(1,16,28),unknown))[None,:,None]
    return pooled,route,dict(new=new,supported=supported,raw=raw)


class MissingPose(nn.Module):
    """Zero-output, low-rank correction for the unsupported part of a latent cell."""
    def __init__(self,old):
        super().__init__()
        self.old=old.requires_grad_(False)
        self.delta=nn.Sequential(nn.Linear(384+4,16),nn.SiLU(),nn.Linear(16,old.base.residual[-1].out_features))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)
        self.enabled=False
    @property
    def reader(self):
        return self.old.reader
    def forward(self,y,b,t):
        if y.shape[2] not in (1172,1173):raise ValueError('unexpected condition width')
        core=self.old.base.base(y[:,:,:1105].contiguous(),b,t)
        mem=y[:,:,1108:1172].permute(0,1,3,4,2).reshape(b,-1,64)
        base=core+self.reader.output(mem).to(core.dtype)
        if not self.enabled:return base
        if y.shape[2]!=1173:raise ValueError('missing route map')
        x=y.permute(0,1,3,4,2).reshape(b,-1,1173)
        m=x[:,:,-1:]
        z=torch.cat([F.layer_norm(x[:,:,720:1104],(384,)),x[:,:,1105:1108],m],dim=-1)
        return base+self.delta(z).to(base.dtype)*m.to(base.dtype)
