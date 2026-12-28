"""Per-track motion consensus. Estimate apparent velocity after compensating camera rotation."""
import numpy as np
import torch
from importlib import import_module
base=import_module('V4.motion.split')
deps=['split.py']


def probe(arm,pose):
    angle=abs(np.rad2deg(np.arctan2(pose[-1,0,2],pose[-1,2,2])))
    return pose[-1,2,3]>7 and angle>1.


def local_model(obj,dt):
    # Fit velocity through the observed endpoint, with agreement across all three lags.
    tracks=np.asarray(obj['flow'])
    alpha=dt/dt[0]
    slope=np.sum(tracks*alpha[:,None],0)/np.sum(alpha**2)
    scatter=np.linalg.norm(tracks-alpha[:,None]*slope,axis=1).mean()
    weight=.70/(1+(scatter/2)**2)
    displacement=weight*slope+(1-weight)*tracks[0]
    ratio=np.dot(alpha,np.log(np.asarray(obj['scale'])))/np.dot(alpha,alpha)
    return displacement, float(np.clip(ratio,-.055,.085)),float(scatter)


def correct(arm,a,use,grid,K,pose,flow,car,H,obs,d):
    active,yaw,t,dx,dy=base.params(K,pose,obs)
    active=active and pose[-1,2,3]>15.
    dark=(obs['sky_count']<12 and pose[-1,2,3]>15. and obs['objects'])
    pitch=(obs['sky_count']>=12 and abs(dy)>6 and obs['scatter'][0][1]<2.)
    if arm=='refine_steer':dark=False; pitch=False
    if arm=='refine_night':pitch=False
    if not (active or dark or pitch):return a,use
    d.update(motion=True,sky_pixels=obs['sky_count'],actors=[],camera_xy=[dx,dy],
             mode='steering' if active else 'low_support' if dark else 'pitch')
    if active:
        loc,mask=base.correct('split',a,use,grid,K,pose,flow,car,H,obs,d)
    else:
        loc,mask=a,use
    y,x=torch.meshgrid(torch.arange(256,device=a.device),torch.arange(448,device=a.device),indexing='ij')
    norm=a.new_tensor([224.,128.])
    uv=(loc+1)*norm-.5
    time=a.new_tensor(t)[:,None,None]
    ego=a.new_tensor(yaw)[:,None,None]
    dt=np.array(obs['times'][-1])-np.array(obs['times'][:-1])
    weight=torch.zeros_like(uv[...,0])
    total=torch.zeros_like(uv)
    # A low-texture night scene cannot support a visual estimate of yaw.
    # Use the requested rate as a weak prior, not a measured background shift.
    camx=float(yaw[-1]/t[-1]) if dark else dx
    camy=0. if dark else dy
    for ob in obs['objects']:
        l,top,r,b=ob['box']
        if min(448,r)-max(0,l)<8 or ob['count']<3 or ob['spread'][0]>4:continue
        velocity,rate,spread=local_model(ob,dt)
        cx,cy=(l+r)/2,(top+b)/2
        # Observed pixel velocity includes both viewpoint motion and object motion.
        # Remove the camera component. Transport the residual to the requested pose.
        vx,vy=velocity-[camx,camy]
        if active:
            vx=np.clip(vx+camx,-5.,5.)-camx
            vy=np.clip(vy,-2.,2.)*.2
            vs=camy
        elif pitch:
            # A short common vertical jolt does not persist for the full rollout.
            vs=0.
            vy=np.clip(vy,-3.,3.)*.7
        else:
            vs=0.
            vy=np.clip(vy,-2.,2.)
        du=ego+float(vx)*time
        dv=float(vy+vs)*time
        # Avoid large per-box changes when a track has few corners or high scatter.
        gain=(.38 if active else .90)*min(1.,ob['count']/6.)/(1+(spread/4.)**2)
        sc=torch.exp(-time*rate*(.5 if active else .85))
        rx=x+du-cx
        ry=y+dv-cy
        # Feather an entire moving footprint, including its previously occupied pixels.
        w=base.ramp(((r-l)*.60*sc+18-rx.abs())/20)*base.ramp(((b-top)*.60*sc+15-ry.abs())/17)*gain
        delta=torch.stack((cx+rx/sc,cy+ry/sc),-1)-uv
        total+=w[...,None]*delta
        weight+=w
        d['actors'].append(dict(box=ob['box'],features=ob['count'],residual_xy=[float(vx),float(vy)],
                        past_xy=velocity.tolist(),spread=spread,log_scale=rate,weight=float(gain)))
    if not d['actors'] and not active:
        d['motion']=False
        return a,use
    uv=uv+total/weight.clamp_min(1.)[...,None]
    ok=(uv[...,0]>=-192)&(uv[...,0]<=639)&(uv[...,1]>=0)&(uv[...,1]<=255)&(weight>0)
    return torch.where(ok[...,None],(uv+.5)/norm-1,loc),mask|ok
