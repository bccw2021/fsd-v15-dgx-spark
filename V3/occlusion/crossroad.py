"""Fast crossing traffic can genuinely exit the crop. Keep the 3D path until invisible."""
import numpy as np
from .tangent import conservative,count,sample,readout,render,dependencies as main
from .ranging import project
dependencies=['tangent.py',*main]
def approaching(t,p,z,meta,k,pose,maxspeed=18.):
    xy=np.asarray(p['centre_x'])
    l,y,r,b,_=t['box']
    phi=np.arctan(((l+r)*.5-192-k[0,2])/k[0,0])
    w=np.deg2rad(p['deg_s'])
    if len(t['history'])<3 or phi*w>=0 or abs(w)<np.deg2rad(6.) or 'range_gain' in p or not p['observed_axial_m']:
        return conservative(t,p,z,meta,k,pose)
    idx,d,s=p['observed_axial_m'][0]
    if idx or l<1 or r>=831 or s>.10*d:return conservative(t,p,z,meta,k,pose)
    ts=meta['observed_times']
    rates=[]
    for h in t['history']:
        a,c,g,e,_=h['box']
        if a<=1 or g>=831 or h['source']!='detector':continue
        old=np.arctan(((a+g)*.5-192-k[0,2])/k[0,0])
        rates.append(((b-y)*np.cos(phi)/((e-c)*np.cos(old))-1)/(ts[-1]-h['time_s']))
    if len(rates)<2 or min(rates)<=0 or np.ptp(rates)>.5:return conservative(t,p,z,meta,k,pose)
    speed=meta['forward_arc_m'][-1]/(ts[-1]-ts[-2])
    closing=min(maxspeed,float(np.median(rates))*d/np.cos(phi))
    x,scale,(vx,vz)=project(k,pose,phi,d,w,closing,speed)
    ts=np.arange(1,9)/10.
    # Preserve measured centre at the cut, do not magnify a box around the optical axis.
    shift=np.asarray(p.get('vertical_px',[0.]*8))+(np.asarray(p['scale'])-scale)*((b+y)*.5-k[1,2])
    p.update(centre_x=x.tolist(),scale=scale.tolist(),vertical_px=shift.tolist(),crossing_3d=dict(
          radial_rates=np.array(rates).tolist(),closing_mps=closing,velocity_xz=[float(vx),float(vz)]))
    return p,d/scale

def condition(engine,driver,shot,extra):
    return render(engine,driver,shot,extra,approaching)
