"""Project a moving point from the last observed bearing and an estimated range."""
import numpy as np
from .layers import render,count,sample,readout
dependencies=['layers.py']

def project(k,pose,theta,depth,omega,closing,speed):
    dt=np.arange(1,9,dtype=np.float64)*.1
    s,c=np.sin(theta),np.cos(theta)
    distance=depth/c
    # v_relative already contains the instantaneous forward ego motion.
    vx=omega*distance*c-closing*s
    vz=-omega*distance*s-closing*c+speed
    a=depth*np.tan(theta)+dt*vx-pose[1:,0,3]
    b=depth+dt*vz-pose[1:,2,3]
    x=pose[1:,0,0]*a+pose[1:,2,0]*b
    z=pose[1:,0,2]*a+pose[1:,2,2]*b
    z=z.clip(.57*depth,1.33*depth)
    return k[0,2]+k[0,0]*x/z,depth/z, (vx,vz)

def kinetic(t,p,z,meta,k,pose):
    l,top,r,b,_=t['box']
    if l<1 or r>=831 or 'range_gain' in p or not p['observed_axial_m']:return p,z
    lag,d,mad=p['observed_axial_m'][0]
    if lag or mad/d>.11:return p,z
    dt=np.arange(1,9)/10.
    ts=meta['observed_times']
    speed=meta['forward_arc_m'][-1]/(ts[-1]-ts[-2])
    theta=np.arctan(((l+r)*.5-192-k[0,2])/k[0,0])
    # Radial motion from de-rotated range change. Shrink to fixed-world for poor depth.
    rates=[]
    for lag,dist,_ in p['observed_axial_m'][1:]:
        h=next(a for a in t['history'] if a['lag']==lag)
        angle=np.arctan(((l+r)*.5+h['dx']-192-k[0,2])/k[0,0])
        rates.append((dist/np.cos(angle)-d/np.cos(theta))/(ts[-1]-ts[-1-lag]))
    prior=speed*np.cos(theta)
    estimate=prior
    if len(rates)>1:
        estimate+=float(np.clip(np.median(rates)-prior,-5,10)*.6)
    omega=np.deg2rad(p['deg_s'])
    x,sc,(vx,vz)=project(k,pose,theta,d,omega,estimate,speed)
    x0=np.asarray(p['centre_x']);s0=np.asarray(p['scale'])
    reliability=min(1.,len(rates)/2.)/(1+(np.std(p['rates_deg_s'])/3)**2)
    x1=x0+reliability*np.clip(x-x0,-.55*(r-l),.55*(r-l))
    scale=s0+reliability*(sc-s0)
    # Avoid induced drift of the object's centre when its height changes.
    dy=np.array(p.get('vertical_px',[0.]*8))+(s0-scale)*((top+b)/2-k[1,2])
    p.update(centre_x=x1.tolist(),scale=scale.tolist(),vertical_px=dy.tolist(),
             motion_3d=dict(depth_m=d,closing_mps=float(estimate),velocity_xz_mps=[float(vx),float(vz)],trust=float(reliability)))
    return p,d/scale

def condition(engine,driver,shot,extra):
    return render(engine,driver,shot,extra,kinetic)
