"""Rank-16, mask-conditioned fine tuning inside FlashRender's absolute camera adapter."""
import torch
from torch import nn
from torch.nn import functional as F
from V3.common import read,sha,digest
from .paths import RUN

RANK=16
CONTRACT='flashrender-turn-r16-v1'
WEIGHT=RUN/'fit'/'adapter.pt'


def side_rays(controls):
    # Camera directions are channels 3..5 of six, each packed with four temporal samples.
    q=controls[0,:,1:3].float()
    dx=q[12:16].transpose(0,1).reshape(8,256,448)
    dz=q[20:24].transpose(0,1).reshape(8,256,448)
    return dx.abs()>(223.5/650.5432366)*dz


class RegionRank(nn.Module):
    def __init__(self):
        super().__init__()
        self.down=nn.Linear(1536,RANK,bias=False)
        self.flags=nn.Linear(6,RANK,bias=False)
        self.up=nn.Linear(RANK,1536,bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self,base,flags,gate):
        x=base.permute(0,2,3,4,1).float()
        delta=self.up(torch.tanh(self.down(F.layer_norm(x,(1536,)))+self.flags(flags)))
        # The feature correction is explicitly bounded. No update to the initial camera token.
        y=x+gate*(.20*torch.tanh(delta/.20))
        return y.permute(0,4,1,2,3).to(base.dtype).contiguous()


class Camera(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base=base.eval().requires_grad_(False)
        self.rank=RegionRank().to(next(base.parameters()).device)
        self.regions=None

    def forward(self,controls):
        if self.regions is None:raise RuntimeError('unbound coverage')
        y=self.base(controls)
        with torch.autocast(device_type=y.device.type,enabled=False):
            sides=side_rays(controls)
            m=torch.stack([sides,*self.regions],1).float()
            # Each latent time step covers four RGB frames; duplicate regions on source and target.
            r=F.avg_pool2d(m,16).reshape(2,4,5,16,28).mean(1)
            r=torch.cat((torch.zeros_like(r[:1]),r),0)
            r=r.permute(0,2,3,1).repeat(2,1,1,1)[None]
            branch=torch.ones_like(r[...,:1])
            branch[:,3:]=-1
            flags=torch.cat((r,branch),-1)
            gate=(r[...,:1]+r[...,1:2]*2).clamp(0,1)
            return self.rank(y,flags,gate)


def install(dit):
    if not isinstance(dit.control_adapter,Camera):
        dit.control_adapter=Camera(dit.control_adapter)
    return dit.control_adapter.rank


def bind(dit,masks):
    assert isinstance(dit.control_adapter,Camera)
    dit.control_adapter.regions=tuple(masks[n] for n in ('outside','retrieved','current','void'))


def restore(dit):
    meta=read(WEIGHT.with_name('summary.json'))
    assert sha(WEIGHT)==meta['sha256']
    state=torch.load(WEIGHT,map_location='cpu',weights_only=True)
    assert state['config']['contract']==CONTRACT and state['epoch']==1 and state['step']==64
    mod=install(dit)
    mod.load_state_dict(state['model'],strict=True)
    mod.requires_grad_(False).eval()
    return dict(contract=CONTRACT,step=64,sha256=meta['sha256'],rank=RANK,
                trainable_at_fit=sum(x.numel() for x in mod.parameters()),update=digest(mod.up.weight))
