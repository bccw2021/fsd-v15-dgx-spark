"""Retrieve wide-view textures by depth reprojection and cross-frame feature agreement."""
import numpy as np
import torch
from torch.nn import functional as F
from V3.common import digest
from V3.revision.memory import _registration


def observe(encoder,shot,wide):
    t=np.asarray(shot.history_times_s)
    speed=np.asarray(shot.history_speed_mps)
    if t.shape!=(4,) or speed.shape!=(4,) or not np.isfinite([t,speed]).all() or np.any(abs(np.diff(t)-.1)>.035) or not ((speed>=0)&(speed<=70)).all():
        raise ValueError("missing, discontinuous or invalid observed wide frame")
    if not np.array_equal(shot.history_wide_rgb[:,:,192:-192],shot.history_rgb):
        raise ValueError("unaligned crops")
    k=wide.new_tensor(shot.K)
    k[0,2]+=192
    encoder.reset('turn-wide')
    rows=[encoder.step(im,float(when),'turn-wide',float(shot.K[0,0]))
          for im,when in zip(shot.history_wide_rgb,t,strict=True)]
    features=torch.stack([row['features'] for row in rows])
    depth=torch.stack([row['depth_m'] for row in rows])
    assert features.shape==(4,384,16,52) and depth.shape==(4,256,832)
    inc=(speed[1:]+speed[:-1])*.5*np.diff(t)
    dist=wide.new_tensor(inc[::-1].cumsum()[::-1].copy())
    inv=torch.where(torch.isfinite(depth)&(depth>.5),depth.reciprocal(),0.)
    shift=_registration((wide+1)*.5,k,inv[-1],dist)
    # Transform a point in the cutoff camera into each observed camera.
    yaw=torch.atan(shift[:,0]/k[0,0])
    p=torch.eye(4,device=wide.device).repeat(4,1,1)
    p[:3,0,0]=p[:3,2,2]=yaw.cos()
    p[:3,0,2]=yaw.sin()
    p[:3,2,0]=-yaw.sin()
    p[:3,0,3]=dist*(yaw*.5).sin()
    p[:3,2,3]=dist*(yaw*.5).cos()
    # Small vertical image shift compensates pitch during registration.
    p[:3,1,:]+=shift[:,1:]/k[1,1]*p[:3,2,:]
    return k,p,inv,features,dict(history_yaw_deg=torch.rad2deg(yaw).tolist(),forward_arc_m=dist.tolist(),
        feature_hash=digest(features),depth_hash=digest(depth),observed_times=t.tolist(),shape=list(features.shape))


def raymap(k,camera,step):
    y,x=torch.meshgrid(torch.arange(256//step,device=k.device),torch.arange(448//step,device=k.device),indexing='ij')
    ray=torch.stack([((x+.5)*step-.5-(k[0,2]-192))/k[0,0],
                     ((y+.5)*step-.5-k[1,2])/k[1,1],torch.ones_like(y)],-1)
    direction=torch.einsum('btij,hwj->bthwi',camera[...,:3,:3],ray)
    return direction,camera[...,:3,3][:,:,None,None]


def project(k,xyz):
    z=xyz[...,-1]
    uv=(xyz[...,:2]/z.clamp_min(.01)[...,None])*k.diagonal()[:2]+k[:2,2]
    valid=(z>.5)&((uv>=0)&(uv<=k.new_tensor([831,255]))).all(-1)
    return (uv+.5)/k.new_tensor([416,128])-1,valid


def read_plane(image,grid):
    return F.grid_sample(image,grid.reshape(4,-1,1,2),align_corners=False).reshape(4,image.shape[1],*grid.shape[1:-1])


def sweep(k,camera,inv,features):
    # One depth per target ray. Check hypotheses across all four observed views at 4 px pitch.
    direction,origin=raymap(k,camera,4)
    planes=torch.logspace(0,2.4,48,device=k.device)
    xyz=direction[...,None,:]*planes[:,None]+origin[...,None,:]
    grid,inside=project(k,xyz)
    inverse=read_plane(inv[:,None],grid)[:,0]
    residual=(inverse*xyz[...,2]-1).abs()
    support=(1-residual/.20).clamp_min(0)*inside
    score=support.sum(0)+.18*support[-1]
    # Nearer surface wins exact ties. Refine with measured source optical depth.
    idx=score.argmax(-1)[None,...,None].expand(4,-1,-1,-1,-1)
    w=support.gather(-1,idx)[...,0]
    observed=1/inverse.gather(-1,idx)[...,0].clamp_min(1/400)
    target_z=(observed-origin[...,2])/direction[...,2].clamp_min(.15)
    z=(w*target_z).sum(0)/w.sum(0).clamp_min(.01)
    z=torch.where(w.sum(0)>.5,z,planes[idx[0,...,0]]).clamp(1,300)
    refined=direction*z[None,...,None]+origin
    g,ok=project(k,refined)
    # Use patch descriptors from all 384 channels, not image colour alone.
    # Crop to the effective token centres to avoid reading padding into descriptors.
    desc=read_plane(features,g.clamp(min=-.999,max=.999))
    desc=F.normalize(desc,dim=1)
    q=w*ok
    support_max=torch.zeros_like(q)
    for offset in (1,2,3):
        similarity=(desc*desc.roll(offset,0)).sum(1)
        support_max=torch.maximum(support_max,similarity*q.roll(offset,0))
    # An isolated history observation never establishes visibility by itself.
    confidence=q*((support_max-.20)/.58).clamp(0,1)
    return z,confidence


def lookup(encoder,shot,wide,grid,raw,outside):
    current=torch.zeros_like(outside)
    retrieved=torch.zeros_like(outside)
    if not outside.any():
        return raw,current,retrieved,dict(skipped='no out-of-frame queries')
    k,p,inv,features,meta=observe(encoder,shot,wide)
    # Query only future instants containing a gap. Input frames end at time zero.
    ids=outside.flatten(1).any(1).nonzero().flatten()
    camera=p[:,None]@wide.new_tensor(shot.poses_m[1:])[ids][None]
    z,confidence=sweep(k,camera,inv,features)
    direction,origin=raymap(k,camera,1)
    z=F.interpolate(z[:,None],scale_factor=4,mode='bilinear',align_corners=False)[:,0]
    conf=F.interpolate(confidence,scale_factor=4,mode='bilinear',align_corners=False)
    xyz=direction*z[None,...,None]+origin
    coord,valid=project(k,xyz)
    observed=read_plane(inv[:,None],coord)[:,0]
    err=(observed*xyz[...,2]-1).abs()
    candidates=read_plane(wide,coord)
    # Require both geometric support and temporal colour agreement for moving objects.
    geom=conf*valid*(1-err/.22).clamp_min(0)
    agreement=torch.zeros_like(geom)
    for offset in (1,2,3):
        diff=(candidates-candidates.roll(offset,0)).abs().mean(1)
        agreement=torch.maximum(agreement,geom.roll(offset,0)*(1-diff/.35).clamp_min(0))
    quality=geom*agreement.sqrt()*wide.new_tensor([.84,.90,.96,1.])[:,None,None,None]
    best,choice=quality.max(0)
    good=(best>.095)&outside[ids]
    # Reject single-pixel speckles. The winning view contributes its measured colour.
    good &= F.avg_pool2d((best>.095).float()[:,None],3,1,1)[:,0]>.5
    values=candidates.gather(0,choice[None,None].expand(1,3,-1,-1,-1))[0].permute(1,0,2,3)
    raw[ids]=torch.where(good[:,None],values,raw[ids])
    retrieved[ids]=good&(choice!=3)
    current[ids]=good&(choice==3)
    meta.update(source_pixels=[int((good&(choice==i)).sum()) for i in range(4)],
        queries=int(outside.sum()),unresolved=int(outside.sum()-good.sum()),planes=48)
    return raw,current,retrieved,meta
