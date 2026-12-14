"""Construct a FlashRender source condition from observations alone, plus a requested pose."""
from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
from .codec import encode
from .common import digest

def poses(request):
    a=torch.as_tensor(request,dtype=torch.float32)
    if a.shape!=(9,4,4) or not torch.isfinite(a).all() or not torch.equal(a[0],torch.eye(4,device=a.device)):
        raise ValueError('invalid pose sequence')
    R=a[:,:3,:3]
    if not torch.allclose(R.transpose(-1,-2)@R,torch.eye(3,device=a.device).expand_as(R),atol=1e-5) or (torch.det(R)<0).any():
        raise ValueError('invalid rotation')
    if not torch.equal(a[:,3],a[0,3].expand_as(a[:,3])):raise ValueError('invalid homogeneous row')
    return a

def observation_grid(depth,K,trajectory):
    # For a source pixel x0 on a surface of observed axial depth Z:
    # x0 = x_rotation + (f*tx - (x_rotation-cx)*tz) / Z. Use candidate
    # depths on the epipolar line. Missing points use a bounded fallback.
    dev=depth.device
    k=torch.as_tensor(K,device=dev,dtype=torch.float32)
    if depth.shape!=(256,448) or k.shape!=(3,3) or not torch.isfinite(k).all() or (k.diagonal()<=0).any():
        raise ValueError('invalid observation')
    p=poses(trajectory).to(dev)[1:]
    yy,xx=torch.meshgrid(torch.arange(128,device=dev)*2+.5,torch.arange(224,device=dev)*2+.5,indexing='ij')
    pix=torch.stack((xx,yy,torch.ones_like(xx)),-1)
    ray=torch.einsum('nij,hwj->nhwi',p[:,:3,:3]@torch.linalg.inv(k),pix)
    focal=k.diagonal()[:2]
    principal=k[:2,2]
    rot=ray[...,:2]/ray[...,2:].clamp_min(.01)*focal+principal
    tz=p[:,2,3,None,None,None]
    b=p[:,None,None,:2,3]*focal-(rot-principal)*tz
    norm=rot.new_tensor([224.,128.])
    ok=(depth>.5)&torch.isfinite(depth)
    inv=torch.where(ok,1/depth,0.)
    bank=torch.stack([inv,ok.float()])[None]
    # Downsample only the search. Refine original rays on the full sensor.
    co=rot[:,::2,::2];off=b[:,::2,::2]
    f=torch.linspace(0,.96,25,device=dev)
    cand=f[None,None,None]/tz.clamp_min(2)
    loc=co[...,None,:]+off[...,None,:]*cand[...,None]
    g=(loc+.5)/norm-1
    values=F.grid_sample(bank,g.reshape(1,-1,25,2),align_corners=False).reshape(2,8,64,112,25)
    error=(values[0]-cand).abs()*off.norm(dim=-1,keepdim=True)
    valid=(values[1]>.9)&(values[0]*tz<.98)&(g.abs()<=1).all(-1)
    w=(-error.clamp_max(64)/2.+f).masked_fill(~valid,-1.e4).softmax(-1)
    trust=(w*valid/(1+(error/6).square())).sum(-1)
    chosen=(w*cand).sum(-1)
    # Missing depth does not invent a finite surface. Rotation remains an approximate prior.
    coef=F.interpolate(torch.stack([chosen*trust,trust],1),size=(256,448),mode='bilinear',align_corners=False)
    # Recompute the full-resolution rays instead of interpolating at the image border.
    y,x=torch.meshgrid(torch.arange(256,device=dev),torch.arange(448,device=dev),indexing='ij')
    pix=torch.stack((x,y,torch.ones_like(x)),-1).float()
    ray=torch.einsum('nij,hwj->nhwi',p[:,:3,:3]@torch.linalg.inv(k),pix)
    rot=ray[...,:2]/ray[...,2:].clamp_min(.01)*focal+principal
    b=p[:,None,None,:2,3]*focal-(rot-principal)*tz
    uv=rot+b*coef[:,0,:,:,None]
    grid=(uv+.5)/norm-1
    visible=(grid.abs()<=1).all(-1)&(ray[...,2]>0)
    return grid,coef[:,1]*visible,visible

def source(model,wide,depth,K,request):
    if wide.shape!=(256,832,3) or wide.dtype!=np.uint8:raise ValueError('wide cutoff expected')
    grid,confidence,valid=observation_grid(depth,K,request)
    obs=torch.as_tensor(wide,device=grid.device).permute(2,0,1).float()/127.5-1
    # The original optical centre lies at the midpoint of this wider crop.
    sampling=grid*grid.new_tensor([448/832,1.])
    proposal=F.grid_sample(obs[None].expand(8,-1,-1,-1),sampling,padding_mode='border',align_corners=False)
    first=obs[:,:,192:640]
    draft=torch.cat((first[None],proposal),dim=0)
    return encode(model,draft),grid,confidence,valid

def design(feature,z,grid,confidence,valid):
    # The actual 384-dimensional cutoff feature consumed by the driver enters this projection.
    if feature.shape!=(1,384,16,28) or not torch.isfinite(feature).all():raise ValueError('expected UVE cutoff')
    g=F.avg_pool2d(grid.permute(0,3,1,2),8).permute(0,2,3,1)
    aligned=F.grid_sample(feature.expand(8,-1,-1,-1),g,align_corners=False,padding_mode='border')
    seen=F.avg_pool2d(valid[:,None].float(),8)
    conf=F.avg_pool2d(confidence[:,None],8)
    aligned=(aligned*seen).reshape(2,4,384,32,56).mean(1)
    visual=F.layer_norm(aligned.permute(0,2,3,1),(384,)).permute(0,3,1,2)
    visual=visual*(seen.reshape(2,4,1,32,56).mean(1))
    latent=z[0,:,1:].transpose(0,1).float()
    x=torch.cat([visual,latent,conf.reshape(2,4,32,56),seen.reshape(2,4,32,56),
                 g.permute(0,3,1,2).reshape(2,8,32,56),torch.ones_like(latent[:,:1])],1)
    return x.permute(0,2,3,1).contiguous()

def refine(z,x,weight):
    delta=(x@weight).permute(3,0,1,2)[None]
    updated=z[:,:,1:].float()+.45*torch.tanh(delta/.45)
    return torch.cat([z[:,:,:1],updated.to(z.dtype)],2)

def condition(model,shot,weight,*,disable_visual=False):
    request=shot.poses_m.copy()
    request[:,:3,:3]=np.eye(3)
    z,g,c,v=source(model,shot.wide_rgb,shot.depth_m,shot.K,request)
    anchor=shot.feature
    expected=shot.driver['shared']['sha256']
    if digest(anchor)!=expected or anchor.data_ptr()!=shot.history_feature[-1:].data_ptr():
        raise RuntimeError('UVE mismatch')
    x=design(anchor,z,g,c,v)
    blind=x.clone();blind[...,:384]=0
    normal=refine(z,x,weight);no_features=refine(z,blind,weight)
    assert torch.equal(normal[:,:,:1],z[:,:,:1])
    if torch.equal(normal,no_features):raise RuntimeError('unused UVE')
    meta=dict(shared_sha256=expected,call=shot.driver['shared']['call'],same_storage=True,
              depth_sha256=digest(shot.depth_m),usable_fraction=float(v.float().mean()),
              depth_confidence=float(c.mean()),source_initial_sha=digest(z),source_uve_sha=digest(normal),
              source_masked_sha=digest(no_features),delta_uve_rms=float((normal.float()-no_features.float()).square().mean().sqrt()))
    return (no_features if disable_visual else normal),request,meta
