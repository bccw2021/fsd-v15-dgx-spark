"""Causal perspective expansion of confirmed tracks. Does not read frames or labels."""
from __future__ import annotations

import numpy as np


def estimate(t, p, meta, k):
    """Estimate the fractional range rate (s^-1) from three earlier vehicle boxes.

    A pinhole maps apparent height by 1 / (range cos bearing) and horizontal
    angular extent by sec^2(bearing). Width is only a consistency check for a
    vehicle that can also rotate. Fit through the known cutoff value.
    """
    history = sorted(t['history'], key=lambda h:h['lag'])
    if not t['trusted'] or [h['lag'] for h in history] != [1,2,3]:
        return None
    if any(h['source']!='detector' for h in history):
        return None
    seen = p['observed_axial_m']
    if [s[0] for s in seen] != [0,1,2,3] or any(d<=0 or mad>.11*d for _,d,mad in seen):
        return None
    l,y,r,b,_ = t['box']
    box = np.asarray([h['box'] for h in history])
    if (min(l,832-r,y,256-b)<1 or np.any(box[:,:2]<=1) or
            np.any(box[:,2]>=831) or np.any(box[:,3]>=255)):
        return None
    now = meta['observed_times'][-1]
    lag = np.asarray([now-h['time_s'] for h in history])
    if np.any(abs(lag-[.1,.2,.3])>.035):
        return None
    centre = (l+r)*.5 - k[0,2] - 192
    theta = np.arctan(centre/k[0,0])
    old = np.arctan((centre+np.asarray([h['dx'] for h in history]))/k[0,0])
    angular = np.cos(theta)/np.cos(old)
    d = np.asarray([s[1] for s in seen])
    def slope(ratio):
        return float(np.dot(lag,ratio-1)/np.dot(lag,lag))
    qh = slope((b-y)/(box[:,3]-box[:,1])*angular)
    qw = slope((r-l)/(box[:,2]-box[:,0])*angular**2)
    qd = slope(d[1:]/d[0]*angular)
    if not np.isfinite([qh,qw,qd]).all() or min(qh,qw,qd)<=0:
        return None
    # Detector noise makes tiny apparent size increases inconclusive.
    if min((b-y)*qh,(r-l)*qw)*lag[-1]<1. or max(qh,qw)>2*min(qh,qw):
        return None
    return dict(height_rate_s=qh,width_rate_s=qw,depth_rate_s=qd,
                range_m=float(d[0]/np.cos(theta)),theta_rad=float(theta))


def correct(t,p,z,meta,k,pose,*,scale_near=True):
    """After the frozen policy, update either crossing motion or perspective size."""
    e=estimate(t,p,meta,k)
    if e is None or 'motion_3d' in p or 'range_gain' in p:
        return p,z
    d=e['range_m']
    theta=e['theta_rad']
    dt=np.arange(1,9)/10.
    wh=.5*(e['height_rate_s']+e['width_rate_s'])
    ts=meta['observed_times']
    speed=meta['forward_arc_m'][-1]/(ts[-1]-ts[-2])
    l,y,r,b,_=t['box']
    x0=np.asarray(p['centre_x'])
    scale0=np.asarray(p['scale'])
    dy=np.asarray(p.get('vertical_px',[0.]*8))
    # A crossing vehicle can leave the view before the horizon. Its whole
    # trajectory must not switch to a deceleration model just for that reason.
    if abs(p['deg_s'])>=5 and theta*p['deg_s']<0:
        omega=np.deg2rad(np.asarray(p['rates_deg_s']))
        if len(omega)!=3 or not np.all(np.sign(omega)==np.sign(omega[0])):
            return p,z
        # Weight the constant-size cues together once, and the range cue once.
        # A learned monocular distance can have a common scale bias.
        q=min(.5*(wh+e['depth_rate_s']),.65,25/d)
        elapsed=np.asarray([ts[-1]-h['time_s'] for h in t['history']])
        rate=float(np.median(np.tan(omega*elapsed)*(1+q*elapsed)/elapsed))
        closing=q*d
        vx=rate*d*np.cos(theta)-closing*np.sin(theta)
        vz=-rate*d*np.sin(theta)-closing*np.cos(theta)+speed
        point_x=d*np.sin(theta)+dt*vx-pose[1:,0,3]
        point_z=d*np.cos(theta)+dt*vz-pose[1:,2,3]
        u=pose[1:,0,0]*point_x+pose[1:,2,0]*point_z
        v=pose[1:,0,2]*point_x+pose[1:,2,2]*point_z
        if np.min(v)<.4*d:
            return p,z
        x=k[0,2]+k[0,0]*u/v
        scale=d*np.cos(theta)/v
        e.update(mode='crossing',closing_mps=float(closing),angular_rad_s=rate)
    elif scale_near and abs(p['deg_s'])<5 and d<25 and min(wh,e['depth_rate_s'])*d>=.5*speed:
        # Two independent trends support expansion but do not establish the
        # direction of this vehicle. Preserve the prior horizontal hypothesis.
        q=min(wh,e['depth_rate_s'],.5)
        yaw=np.arctan2(pose[1:,0,2],pose[1:,2,2])
        bearing=np.arctan((x0-k[0,2])/k[0,0])
        scale=np.cos(theta)*np.cos(bearing+yaw-theta)/(np.cos(bearing)*(1-dt*q))
        x=x0
        if scale[-1]<=scale0[-1]:
            return p,z
        e.update(mode='perspective_size',closing_mps=float(q*d))
    else:
        return p,z
    # Keep change bounded; anchor scale about an approximate driving horizon
    # one vehicle height above the bottom of the observed box.
    scale=np.clip(scale,scale0*.75,scale0*1.35)
    dy=dy+(scale-scale0)*(k[1,2]-y)
    e.update(original_x=x0.tolist(),original_scale=scale0.tolist())
    out=dict(p,centre_x=x.tolist(),scale=scale.tolist(),vertical_px=dy.tolist(),recovered=e)
    return out,np.asarray(z)*scale0/scale


def _run(t,p,z,meta,k,pose,scale_near):
    # Same branch as stationary.policy. Avoid recursively calling the policy
    # symbol that the experiment temporarily replaces during a single request.
    from V3.occlusion.stationary import kinetic,conservative
    base=kinetic if len(t['history'])==3 and abs(p['deg_s'])<1.0 and z[0]>25 else conservative
    path,depth=base(t,p,z,meta,k,pose)
    return correct(t,path,depth,meta,k,pose,scale_near=scale_near)


def policy(t,p,z,meta,k,pose):
    return _run(t,p,z,meta,k,pose,True)


def crossing_policy(t,p,z,meta,k,pose):
    return _run(t,p,z,meta,k,pose,False)
