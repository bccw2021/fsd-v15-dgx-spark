"""An incoming lane has high bearing change and a short track near the wide margin."""
import numpy as np
from .bounded import bounded,render,sample,count,readout,dependencies as base
dependencies=['bounded.py',*base]
def conservative(t,p,z,meta,k,pose,closing=13.):
    l,top,r,b,_=t['box']
    if l<1 or r>=831:return p,z
    # Use the radial prior only when an untruncated car is approaching from the side.
    if len(t['history'])==1 and abs(p['deg_s'])>2.:
        q,v=bounded(t,p.copy(),z,meta,k,pose,closing)
        if 'motion_3d' in q:return q,v
    # For isolated broadside tracks avoid inferring a large transverse acceleration.
    if len(t['history'])==1 and abs(p['deg_s'])<=2.:
        ts=np.asarray(meta['observed_times'])
        pitch=-np.asarray(meta['vertical_shift_px'])/(ts[-1]-ts[:3])
        if np.all(pitch*pitch[0]>0):
            dt=np.arange(1,9)/10.
            y=np.clip(np.median(pitch)*dt,-.45*(b-top),.45*(b-top))
            p.update(vertical_px=y.tolist())
    return p,z
def condition(engine,driver,shot,extra):
    return render(engine,driver,shot,extra,conservative)
