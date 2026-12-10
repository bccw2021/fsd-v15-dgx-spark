"""Rotate visual tokens only. Neither the input crop nor output RGB is reprojected."""
import torch
from torch import nn
from torch.nn import functional as F


def align_view(feature, poses, K):
    """Sample 60 target directions. Pool groups only after excluding unsupported rays."""
    if feature.shape != (1,384,16,28) or poses.shape!=(61,4,4):
        raise ValueError('need a single 448x256 observation and 61 views')
    camera=torch.as_tensor(poses,dtype=torch.float64,device=feature.device)
    if torch.any(camera[:,:3,3]!=0) or not torch.allclose(camera[0],torch.eye(4,device=feature.device,dtype=camera.dtype)):
        raise ValueError('rotation-only adapter cannot handle a moving camera centre')
    intr=torch.as_tensor(K,dtype=camera.dtype,device=feature.device)
    y,x=torch.meshgrid(torch.arange(16,device=feature.device),torch.arange(28,device=feature.device),indexing='ij')
    points=torch.stack((x*16+7.5,y*16+7.5,torch.ones_like(x)),dim=-1).to(camera).view(1,-1,3)
    homography=intr@camera[1:,:3,:3]@torch.linalg.inv(intr)
    mapped=points@homography.transpose(1,2)
    x,y,z=mapped.unbind(2)
    u=x/z.clamp_min(1e-10); v=y/z.clamp_min(1e-10)
    ok=((z>0)&(u>=0)&(u<=447)&(v>=0)&(v<=255)).view(15,4,1,16,28)
    grid=torch.stack(((u+.5)/224-1,(v+.5)/128-1),dim=-1).view(60,16,28,2).float()
    val=F.grid_sample(feature.float().expand(60,-1,-1,-1),grid,align_corners=False,padding_mode='border')
    weight=ok.float().mean(1)
    val=(val.view(15,4,384,16,28)*ok).mean(1)/weight.clamp_min(.25)
    return torch.cat((feature,val.to(feature.dtype)))[None],torch.cat((torch.ones_like(weight[:1]),weight))[None]


class LongResidual(nn.Module):
    """The original reader and the ray encoder stay frozen. Add one learned correction."""
    def __init__(self,out):
        super().__init__()
        self.proj=nn.Sequential(nn.Linear(384+3+64,16),nn.SiLU(),nn.Linear(16,out))
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self,y):
        x=y.permute(0,1,3,4,2).flatten(1,3)
        valid=x[:,:,1104:1105]
        vision=F.layer_norm(x[:,:,720:1104],(384,))*valid
        inputs=torch.cat([vision,valid,x[:,:,1106:1108],x[:,:,1108:]],dim=-1)
        return self.proj(inputs)*(x[:,:,1107:1108]>0)


class Calibrated(nn.Module):
    def __init__(self,original):
        super().__init__()
        self.original=original.requires_grad_(False)
        self.delta=LongResidual(original.base.residual[-1].out_features)
        self.enabled=True

    def forward(self,y,b,t):
        # Bypass just PanPose.residual. Preserve visual and history output arithmetic.
        original=self.original.base.base(y[:,:,:1105].contiguous(),b,t)
        history=y[:,:,1108:].permute(0,1,3,4,2).reshape(b,-1,64)
        result=original+self.original.reader.output(history).to(original.dtype)
        if not self.enabled:return result
        return result+self.delta(y).to(result.dtype)
