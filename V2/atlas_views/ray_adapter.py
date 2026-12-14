"""Input-side low rank update of MiniWorld's pose patchify. No RGB postprocessing."""
import hashlib
import json
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .inputs import ROOT,sha

RUN=ROOT/'runs/v2-joint-20261213'
CONTRACT='v2-joint/ray720/rank32/v1'

def gate(yaw):
    return ((yaw.abs()-.5)/2.5).clamp(0,1)


class CameraAdapter(nn.Module):
    """W(r + g B A [r, f, f_rot - f, coords]) with original patchify W frozen.

    Project the observed cutoff features into requested orientation as a cue
    for the update. Never resample generated pixels. Keep actual poses,
    original UVE path and attention/cache implementation unchanged.
    """
    def __init__(self):
        super().__init__()
        self.down=nn.Linear(720+2*384+4,32)
        self.up=nn.Linear(32,720,bias=False)
        nn.init.zeros_(self.up.weight)
        self.frequency=nn.Parameter(torch.zeros(1,1,1,1,180))

    def forward(self,packed,yaw,K):
        b,t,c,h,w=packed.shape
        if (t,c,h,w)!=(3,1172,16,28) or yaw.shape!=(b,t):
            raise ValueError('相机条件与短时预测不对齐。')
        rays=packed[:,:,:720].permute(0,1,3,4,2).float()
        feat=F.layer_norm(packed[:,:,720:1104].permute(0,1,3,4,2).float(),(384,))
        v,u=torch.meshgrid(torch.arange(h,device=yaw.device),torch.arange(w,device=yaw.device),indexing='ij')
        fx,fy,cx,cy=K[0,0],K[1,1],K[0,2],K[1,2]
        x,y=(u*16+7.5-cx)/fx,(v*16+7.5-cy)/fy
        ang=yaw.deg2rad()[:,:,None,None]
        den=(ang.cos()-x*ang.sin()).clamp_min(.05)
        sx=fx*(x*ang.cos()+ang.sin())/den+cx
        sy=fy*y/den+cy
        grid=torch.stack([2*(sx+.5)/448-1,2*(sy+.5)/256-1],-1)
        valid=(grid.abs()<=1).all(-1,keepdim=True).float()
        rotated=F.grid_sample(feat.permute(0,1,4,2,3).reshape(b*t,384,h,w),grid.flatten(0,1),
                              align_corners=False,padding_mode='zeros').reshape(b,t,384,h,w).permute(0,1,3,4,2)
        coords=torch.cat((grid,valid,ang.unsqueeze(-1).expand_as(valid)*4),-1)
        inp=torch.cat([rays,feat,rotated*valid-feat,coords],-1)
        # The spectral term shares each frequency weight over all four pose samples.
        raw=self.up(F.silu(self.down(inp))) + rays*self.frequency.repeat(1,1,1,1,4)
        update=gate(yaw)[:,:,None,None,None]*.8*torch.tanh(raw/.8)
        return torch.cat(((rays+update).permute(0,1,4,2,3),packed[:,:,720:]),2).contiguous()


@lru_cache(maxsize=1)
def load_adapter(device):
    path=RUN/'camera/best.pt'
    config=json.loads((path.parent/'selection.json').read_text())
    digest=sha(path)
    if digest!=config['checkpoint_sha256']:
        raise ValueError('相机适配器检查点校验失败。')
    ckpt=torch.load(path,map_location='cpu',weights_only=True)
    if ckpt['contract']!=CONTRACT or ckpt['epoch']!=config['epoch']:
        raise ValueError('相机适配器参数不匹配。')
    with torch.random.fork_rng(devices=[]):adapter=CameraAdapter()
    adapter.load_state_dict(ckpt['model'],strict=True)
    return adapter.eval().requires_grad_(False).to(device),digest


@torch.no_grad()
def adapt_camera(packed,poses,K):
    model,digest=load_adapter(packed.device)
    if poses.shape!=(9,4,4) or not np.isfinite(poses).all() or not np.array_equal(poses[0],np.eye(4)):
        raise ValueError('预测相机轨迹不符合短时条件。')
    yaw=torch.as_tensor(np.degrees(np.arctan2(poses[::4,0,2],poses[::4,2,2])),
                        device=packed.device,dtype=torch.float32)[None]
    gains=gate(yaw)[0].tolist()
    out=model(packed,yaw,torch.as_tensor(K,dtype=torch.float32,device=packed.device)) if max(gains)>0 else packed
    if not torch.isfinite(out).all() or not torch.equal(packed[:,0],out[:,0]) or not torch.equal(out[:,:,720:],packed[:,:,720:]):
        raise ValueError('适配器改变了起点条件或视觉特征。')
    def checksum(t):
        return hashlib.sha256(t.contiguous().cpu().numpy().tobytes()).hexdigest()
    raw=packed[:,:,:720]
    after=out[:,:,:720]
    meta=dict(checkpoint_sha256=digest,contract=CONTRACT,gate=gains,
              method='MiniWorld 相机输入低秩增量，原始位姿和视觉特征不变',
              delta_rms=float((after-raw).square().mean().sqrt()),
              raw_ray_sha256=checksum(raw),adapted_ray_sha256=checksum(after))
    return out,meta
