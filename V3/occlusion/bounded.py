"""Only promote geometry when past tracks support the assumed motion regime."""
import numpy as np
from .ranging import project,render,readout,count,sample
dependencies=['layers.py','ranging.py']

def bounded(t,p,z,meta,k,pose,closing=16.):
    l,top,r,b,_=t['box']
    if l<1 or r>=831 or 'range_gain' in p or not p['observed_axial_m']:return p,z
    lag,d,mad=p['observed_axial_m'][0]
    if lag or mad/d>.11:return p,z
    dt=np.arange(1,9)/10.
    ts=np.asarray(meta['observed_times'])
    speed=meta['forward_arc_m'][-1]/(ts[-1]-ts[-2])
    theta=np.arctan(((l+r)*.5-192-k[0,2])/k[0,0])
    omega=np.deg2rad(p['deg_s'])
    xy=np.asarray(p['centre_x']);sc=np.asarray(p['scale'])
    vertical=np.asarray(p.get('vertical_px',[0.]*8))
    # A distant silhouette moving across the oncoming lane. Closing speed is a prior,
    # not an observation. Do not let it dominate a side-on or exiting vehicle.
    oncoming=(d>22 and (r-l)<2.45*(b-top) and 2<abs(p['deg_s'])<9 and theta*omega<0)
    if oncoming:
        x,ratio,(vx,vz)=project(k,pose,theta,d,omega,closing,speed)
        xy=xy+np.clip(x-xy,-1.15*(r-l),1.15*(r-l))
        scale=np.clip(ratio,.85,1.45)
        p.update(motion_3d=dict(depth_m=d,velocity_xz_mps=[float(vx),float(vz)],closing_prior_mps=closing))
    elif np.all((xy>=0)&(xy<=447)):
        # Use range for perspective size, since lateral translation is more uncertain.
        x,ratio,_=project(k,pose,theta,d,omega,speed*np.cos(theta),speed)
        xy=xy+np.clip(x-xy,-.22*(r-l),.22*(r-l))
        scale=np.clip(ratio,.87,1.22)
    else:return p,z
    pitch=-np.array(meta['vertical_shift_px'])/(ts[-1]-ts[:3])
    if len(t['history'])==1 and np.all(pitch*pitch[0]>0):
        vertical=np.clip(np.median(pitch)*dt,-.45*(b-top),.45*(b-top))
    dy=vertical+(sc-scale)*((top+b)/2-k[1,2])
    p.update(centre_x=xy.tolist(),scale=scale.tolist(),vertical_px=dy.tolist())
    return p,d/scale

def condition(engine,driver,shot,extra):
    return render(engine,driver,shot,extra,bounded)
