"""Spatial conditioning for FlashRender. The controller has no appearance-latent input."""
import torch
from torch import nn
from torch.nn import functional as F
from V3.turn.adapter import Camera,bind

VISUAL=384
GEOMETRY=52
RANK=32
BOUND=.20

@torch.no_grad()
def features(visual,depth,poses,grid,confidence,visible,regions):
    """Align only observed features. Two groups of four future frames."""
    if visual.shape!=(1,VISUAL,16,28) or depth.shape!=(256,448):
        raise ValueError('single-front UVE contract')
    def pool(x):
        return F.avg_pool2d(x.float(),16)
    def pack(x):
        return x.reshape(2,-1,16,28)
    valid=pool(visible[:,None])
    conf=pool(confidence[:,None])
    uv=pool(grid.permute(0,3,1,2))
    loc=uv.permute(0,2,3,1)
    f=F.grid_sample(visual.float().expand(8,-1,-1,-1),loc,align_corners=False)
    f=F.layer_norm(f.movedim(1,-1),(VISUAL,)).movedim(-1,1)
    aligned=(f*valid).reshape(2,4,VISUAL,16,28).mean(1)
    inv=torch.where((depth>.5)&torch.isfinite(depth),depth.reciprocal(),0.)
    disparity=F.grid_sample(inv[None,None].float().expand(8,1,-1,-1),loc,align_corners=False)
    p=torch.as_tensor(poses,dtype=torch.float32,device=visual.device)[1:]
    yaw=torch.atan2(p[:,0,2],p[:,2,2])
    coords=torch.stack([yaw,p[:,0,3]/10,p[:,2,3]/20,torch.arange(1,9,device=p.device)/8],1)
    per_frame=coords[...,None,None].expand(-1,-1,16,28)
    masks=[pool(regions[k][:,None]) for k in ('outside','current','retrieved','void')]
    geo=pack(torch.cat([conf,valid,uv.clamp(-2,2),*masks,(10*disparity).clamp_max(2),per_frame],1))
    assert geo.shape==(2,GEOMETRY,16,28)
    if not torch.isfinite(geo).all() or not torch.isfinite(aligned).all():raise ValueError('nonfinite controls')
    return aligned,geo

class LocalControl(nn.Module):
    """Bounded correction to the target camera tokens, never to the video source."""
    def __init__(self):
        super().__init__()
        self.visual=nn.Conv2d(VISUAL,RANK,1,bias=False)
        self.geometry=nn.Conv2d(GEOMETRY,RANK,1)
        self.local=nn.Conv2d(RANK,RANK,3,padding=1,groups=RANK)
        self.norm=nn.GroupNorm(4,RANK)
        self.gate=nn.Conv2d(RANK,1,1)
        self.expand=nn.Conv2d(RANK,1536,1,bias=False)
        nn.init.zeros_(self.expand.weight)

    def forward(self,visual,geometry):
        x=self.visual(visual)+self.geometry(geometry)
        x=F.silu(self.norm(x+self.local(x)))
        weight=self.gate(x).sigmoid()
        return BOUND*weight*torch.tanh(self.expand(x)/BOUND),weight

class ControlledCamera(Camera):
    """Extend the existing frozen rank-16 camera path; reuse FlashRender's patchify."""
    def __init__(self,old):
        nn.Module.__init__(self)
        self.base=old.base
        self.rank=old.rank
        self.regions=None
        self.extra=LocalControl().to(next(self.base.parameters()).device)
        self.payload=None
        self.last=None

    def forward(self,controls):
        base=super().forward(controls)
        if self.payload is None:raise RuntimeError('missing condition for this window')
        assert base.shape==(1,1536,6,16,28)
        with torch.autocast(device_type=base.device.type,enabled=False):
            delta,weight=self.extra(*self.payload)
            future=base[0,:,1:3].transpose(0,1)
            updated=(future.float()+delta).to(base.dtype)
            out=torch.cat((base[:,:,:1],updated.transpose(0,1)[None],base[:,:,3:]),dim=2)
            self.last=(delta.detach(),weight.detach(),(updated!=future).sum().detach())
            return out.contiguous()

def install(engine):
    old=engine.dit.control_adapter
    if not isinstance(old,ControlledCamera):
        assert isinstance(old,Camera)
        engine.dit.control_adapter=ControlledCamera(old)
    return engine.dit.control_adapter

def prepare(engine,conditions,masks):
    cam=install(engine)
    bind(engine.dit,masks)
    cam.payload=conditions
    cam.last=None
    return cam

def release(cam):
    cam.payload=None
    cam.regions=None
    cam.last=None
