"""Residual motion under accelerated steering. No special cases for individual clips."""
import numpy as np
import torch

deps=[]


def probe(arm,pose):
    return pose[-1,2,3]>15. and abs(np.rad2deg(np.arctan2(pose[-1,0,2],pose[-1,2,2])))>1.


def params(K,pose,obs):
    yaw=pose[1:,0,2]/pose[1:,2,2]*K[0,0]
    dx,dy=obs['background'][0]
    dt=obs['times'][-1]-obs['times'][0]
    t=np.arange(1,9)*.1/dt
    past=dx*t[-1]
    active=(obs['sky_count']>=12 and obs['scatter'][0][0]<=6 and abs(dy)<8
            and past*yaw[-1]>0 and abs(yaw[-1])>abs(past)+5.)
    return bool(active),yaw,t,dx,dy


def ramp(x):
    q=x.clamp(0.,1.)
    return q.square()*(3-2*q)


def relative(obs,dx,dy):
    out=[]
    for car in obs['objects']:
        if car['count']<2 or car['spread'][0]>4:continue
        l,t,r,b=car['box']
        if r< -64 or l>512:continue
        ox,oy=car['flow'][0]
        out.append(dict(box=car['box'],residual=[ox-dx,oy-dy],n=car['count'],scale=car['scale'][0]))
    return out


def correct(arm,a,use,grid,K,pose,flow,car,H,obs,details):
    active,yaw,t,dx,dy=params(K,pose,obs)
    details.update(camera_xy=[dx,dy],support=obs['sky_count'],motion=active,
                   yaw_request_px=float(yaw[-1]),yaw_history_px=float(dx*t[-1]))
    if not active:return a,use
    tracks=relative(obs,dx,dy)
    details['vehicles']=tracks
    y,x=torch.meshgrid(torch.arange(256,device=a.device),torch.arange(448,device=a.device),indexing='ij')
    time=a.new_tensor(t)[:,None,None]
    ego=a.new_tensor(yaw)[:,None,None]
    # Inverse warp. Remove observed distant-camera displacement before
    # extrapolating residual image motion. Anchor the camera to the frozen pose.
    residual=a.new_tensor(flow[...,0]).clamp(-5.,5.)-dx
    u=x+ego+time*residual
    v=y+time*dy
    if arm=='split_body':
        # Estimate a local similarity for a tracked car independent of sky rotation.
        # Rescale about its predicted centre, never about the old rectangle edge.
        accum=torch.zeros_like(u)
        su=torch.zeros_like(u)
        sv=torch.zeros_like(u)
        for tr in tracks:
            l,top,r,b=tr['box']
            cx,cy=(l+r)/2,(top+b)/2
            vx,vy=tr['residual']
            rx=np.clip(vx+dx,-6.,6.)-dx
            drift=ego+time*float(rx)
            vertical=time*dy
            sx=(1+time*float(np.clip(1-tr['scale'], -.045,.045)))
            qx=x-cx+drift
            qy=y-cy+vertical
            weight=ramp((.64*(r-l)*sx+10-qx.abs())/12)*ramp((.64*(b-top)*sx+8-qy.abs())/10)
            accum+=weight
            su+=weight*(cx+qx/sx-u)
            sv+=weight*(cy+qy/sx-v)
        u=u+su/accum.clamp_min(1)
        v=v+sv/accum.clamp_min(1)
    elif arm!='split':raise ValueError(arm)
    ok=(u>=-192)&(u<=639)&(v>=0)&(v<=255)
    uv=(torch.stack((u,v),-1)+.5)/a.new_tensor([224.,128.])-1
    # Smoothly return to A on the lower road and at the upper image boundary.
    strength=ramp((222-y)/54)*ramp((y+1.)/16)*ok
    return torch.lerp(a,uv,strength[...,None]),use|(strength>0)
