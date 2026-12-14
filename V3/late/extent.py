"""Bounded scale correction. Measure apparent height, not width on a crossing track."""
import numpy as np
from .movement import build,vertical,count,sample,readout
dependencies=['movement.py']

def expand(tr,ts,k,pose,p):
    p=vertical(tr,ts,k,pose,p)
    if 'vertical_px' not in p:return p
    l,t,r,b,_=tr['box']
    h=b-t
    rates=[]
    for a in tr['history']:
        x1,y1,x2,y2,_=a['box']
        if x1<=1 or x2>=831 or a['source']!='detector':continue
        rates.append(np.log(h/max(1.,y2-y1))/(ts[-1]-a['time_s']))
    vy=np.array(p['vy_samples'])
    # Follow recent pitch, damp noisy estimates. Do not extrapolate unbounded size.
    v=.5*(vy[0]+np.median(vy))
    dt=np.arange(1,9)/10
    p['vertical_px']=np.clip(v*dt,-.42*h,.42*h).tolist()
    if len(rates)>=2:
        s=np.clip(np.median(rates),-.12,.2)
        p.update(scale=(np.array(p['scale'])*np.exp(s*dt)).tolist(),size_rate=float(s))
    return p

def condition(engine,driver,shot,extra):
    return build(engine,driver,shot,extra,expand)
