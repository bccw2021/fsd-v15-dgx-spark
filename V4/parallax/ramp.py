"""Allow a distance-based transition between the B optical flow and 3D small cars."""
from importlib import import_module
import torch
kind='actor'
enabled=import_module('V4.parallax.vehicle').enabled


def correct(loc,mask,shot,obs,d,mode):
    from V4.motion.split import params
    accelerating,*_=params(shot.K,shot.poses_m,obs)
    if not accelerating and obs['sky_count']>=12:
        op=import_module('V4.parallax.convoy')
        new,ok=op.correct(loc,mask,shot,obs,d.setdefault('convoy',{}),'convoy')
        if new is not loc:
            # At small displacement dense optical flow is better conditioned.
            a=((loc.new_tensor(shot.poses_m[1:,2,3])-3.)/4.).clamp(0,1)
            a=a.square()*(3.-2.*a)
            loc=torch.lerp(loc,new,a[:,None,None,None])
            mask=mask|(ok&(a[:,None,None]>0))
            d['travel_weights']=a.tolist()
    return import_module('V4.parallax.outline').correct(loc,mask,shot,obs,d.setdefault('outline',{}),'outline')
