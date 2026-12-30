"""Dispatch relative motion from historical camera support, independent of the road path."""
from importlib import import_module

kind='actor'
vehicle=import_module('V4.parallax.vehicle')
enabled=vehicle.enabled


def correct(loc,mask,shot,obs,d,mode):
    from V4.motion.split import params
    accelerating,*_=params(shot.K,shot.poses_m,obs)
    if not accelerating and obs['sky_count']>=12:
        op=import_module('V4.parallax.convoy')
        loc,mask=op.correct(loc,mask,shot,obs,d.setdefault('convoy',{}),'convoy')
    op=import_module('V4.parallax.outline')
    return op.correct(loc,mask,shot,obs,d.setdefault('outline',{}),'outline')
