"""Fast lateral traffic: choose between image-space and angular paths using observed consistency."""
import numpy as np
from .support import run,count,sample,readout,motion,dependencies as base
dependencies=['support.py',*base]

def crossing(tr,ts,k,pose,p):
    p=motion(tr,ts,k,pose,p)
    l,_,r,_,_=tr['box']
    if l<1 or r>=831 or abs(p['deg_s'])<5:return p
    rates=[-a['dx']/(ts[-1]-a['time_s']) for a in tr['history'] if a['source']=='detector']
    if len(rates)<2 or np.ptp(rates)>.15*abs(np.median(rates)):return p
    dt=np.arange(1,9)/10.
    line=(l+r)*.5-192+np.median(rates)*dt
    old=np.asarray(p['centre_x'])
    if min(line[-1],old[-1])<0 or max(line[-1],old[-1])>447:return p
    # Pixel speed has a short validity span, so constrain the alternative hypothesis.
    if abs(line[-1]-old[-1])>2*(r-l):return p
    q=.5-.5*np.cos(np.pi*((dt-.3)/.5).clip(0,1))
    shift=(line-old)*q
    p.update(centre_x=(old+shift).tolist(),transverse_px=shift.tolist(),
             measured_px_s=np.asarray(rates).tolist())
    return p

def condition(engine,driver,shot,extra):
    return run(engine,driver,shot,extra,crossing,.7)
