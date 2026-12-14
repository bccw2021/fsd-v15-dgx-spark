"""Account for changing distance on a well-tracked crossing object."""
import numpy as np
from .crossing import crossing,run,sample,readout,count,dependencies as originals
dependencies=['crossing.py',*originals]

def radial(tr,ts,k,pose,p):
    p=crossing(tr,ts,k,pose,p)
    if 'transverse_px' not in p:return p
    # Approximate vertical angular size from the detected height and bearing.
    def corrected(box):
        l,t,r,b,_=box
        bearing=np.arctan(((l+r)*.5-192-k[0,2])/k[0,0])
        return (b-t)*np.cos(bearing)
    h0=corrected(tr['box'])
    rates=[(h0/corrected(a['box'])-1)/(ts[-1]-a['time_s'])
           for a in tr['history'] if a['source']=='detector' and a['box'][0]>1 and a['box'][2]<831]
    if len(rates)<2 or min(rates)<=0 or np.ptp(rates)>.6:return p
    # For constant closing speed the inverse range grows hyperbolically.
    dt=np.arange(1,9)/10
    factor=1/np.maximum(1-np.median(rates)*dt,1/1.8)
    before=np.asarray(p['scale'])
    after=before*factor
    # Decouple observed centroid and size; the principal point isn't the horizon.
    centre=.5*(tr['box'][1]+tr['box'][3])
    shift=np.array(p.get('vertical_px',[0.]*8))+(before-after)*(centre-k[1,2])
    p.update(vertical_px=shift.tolist(),scale=after.tolist(),radial_rate_s=np.asarray(rates).tolist(),
             range_gain=factor.tolist())
    return p

def condition(engine,driver,shot,extra):
    return run(engine,driver,shot,extra,radial,.7)
