"""Ray-space vehicle tracks. Model cutoff-centred 3-D translations before the codec."""
import numpy as np
import torch


def enabled(shot,details):
    # At long travel the distinction between an oncoming and a distant vehicle matters.
    return bool(details.get('looked') and shot.poses_m[-1,2,3]>10.)


def project(K,poses,xyz,velocity,slope,vertical):
    """World velocity in cutoff camera axes. Camera-to-world poses, metres."""
    t=.1*np.arange(1,len(poses))
    points=xyz+velocity*t[:,None]
    offset=poses[1:,:3,3].copy()
    offset[:,1]+=offset[:,2]*slope
    camera=np.einsum('nji,nj->ni',poses[1:,:3,:3],points-offset)
    if not np.isfinite(camera).all() or (camera[:,2]<2.).any():
        return None
    xy=camera@K.T
    uv=xy[:,:2]/xy[:,2:3]
    uv[:,1]-=t*vertical
    return uv,xyz[-1]/camera[:,2]


def estimate(obj,depth,K,pose,obs,ego,mode):
    l,top,r,b=obj['box']
    w,h=r-l,b-top
    cx,cy=(l+r)*.5,(top+b)*.5
    if (l<0 or r>448 or w<8 or w>45 or h<5 or obj['count']<2 or obj['spread'][0]>3.
            or obs['sky_count']<12):
        return
    roi=depth[int(cy-h*.23):int(cy+h*.25)+1,int(cx-w*.25):int(cx+w*.25)+1]
    good=roi[np.isfinite(roi)&(roi>4.)&(roi<220.)]
    if not good.size or good.size<roi.size*.85:
        return
    z=float(np.median(good))
    fx,fy=K[0,0],K[1,1]
    ox,oy=K[:2,2]
    if not (.75<w*z/fx<4. and .4<h*z/fy<3.2):
        return
    dt=obs['times'][-1]-obs['times'][0]
    dx,dy=np.array(obs['background'][0])
    u,v=np.array(obj['flow'][0])-[dx,dy]
    x=cx-ox
    radial=-u/x/dt if abs(x)>60 else 0.
    incoming=(abs(x)>75. and radial>.29 and abs(u)>10. and z>30 and
              min(np.asarray(obj['flow'])[:,0]*np.sign(u))>0)
    if incoming and mode!='distant':
        # With few corners scale alone is noisy. A nearly head-on vehicle expands radially.
        close=float(np.clip(radial*z,ego*.90,ego+35.))
        if close<ego+3.:
            return
        vx=float(np.clip((-u/dt-x*close/z)*z/fx,-2.,2.))
        case='oncoming'
    elif (mode!='edge' and w<25. and z>42 and obj['count']>=3 and abs(u)<9.):
        alpha=(np.asarray(obs['times'][-1])-np.asarray(obs['times'][:-1]))/dt
        scale=np.asarray(obj['scale'])
        rate=np.dot(alpha,1./scale-1.)/np.dot(alpha,alpha)/dt
        close=float(np.clip(rate*z,-8.,9.))
        vx=float(np.clip((-u/dt-x*close/z)*z/fx,-2.5,2.5))
        case='small'
    else:
        return
    # Estimate the horizon from the base of the box with a bounded camera-height prior.
    # Avoid transporting a short pitch transient as vertical object motion.
    slope=np.clip((b-oy)/fy-1.35/z,-.092,.025)
    point=np.array([x/fx,(cy-oy)/fy,1.])*z
    velocity=np.array([vx,(ego-close)*slope,ego-close])
    future=project(K,pose,point,velocity,slope,np.clip(dy/dt,-12,12))
    if future is None:
        return
    uv,scale=future
    if scale.max()>2.6 or scale.min()<.68:
        return
    return dict(kind=case,box=list(obj['box']),centre_m=point.tolist(),velocity_mps=velocity.tolist(),
                slope=float(slope),future_px=uv.tolist(),scale=scale.tolist(),points=obj['count'])


def correct(loc,mask,shot,obs,d,mode):
    K,pose=shot.K,shot.poses_m
    z=shot.depth_m.detach().float().cpu().numpy()
    tracks=[]
    for obj in obs['objects']:
        tr=estimate(obj,z,K,pose,obs,float(np.median(shot.history_speed_mps)),mode)
        if tr is not None:
            tracks.append(tr)
    d['tracks']=tracks
    if not tracks:
        return loc,mask
    norm=loc.new_tensor([224.,128.])
    y,x=torch.meshgrid(torch.arange(256,device=loc.device),torch.arange(448,device=loc.device),indexing='ij')
    coords=torch.stack((x,y),-1)
    out=loc.clone()
    used=mask.clone()
    for t in sorted(tracks,key=lambda r:-r['centre_m'][2]):
        l,a,r,b=t['box']
        centre=loc.new_tensor([(l+r)/2,(a+b)/2])
        radii=loc.new_tensor([(r-l)/2,(b-a)/2])
        sc=loc.new_tensor(t['scale'])[:,None,None,None]
        uv=loc.new_tensor(t['future_px'])[:,None,None]
        src=centre+(coords-uv)/sc
        rel=(src-centre).abs()-radii
        if t['kind']=='oncoming':
            # Release the stale footprint in B. Use nearby background on the same scanline.
            old=(out+1.)*norm-.5
            stale=((old-centre).abs()<=radii+1.).all(-1)
            bg=old.clone()
            bg[...,0]=old[...,0]+torch.where(old[...,0]<centre[0],l-r-2.,r-l+2.)
            out=torch.where(stale[...,None],(bg+.5)/norm-1,out)
            alpha=(1.-rel.amax(-1)/2.).clamp(0,1)
        else:
            alpha=(1.-rel.amax(-1)/6.).clamp(0,1)*.40
        valid=((src>=0)&(src<=loc.new_tensor([447.,255.]))).all(-1)
        out=torch.lerp(out,(src+.5)/norm-1,(alpha*valid)[...,None])
        used |= (alpha>0)&valid
    return out,used
