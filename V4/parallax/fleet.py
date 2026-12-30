"""Separate near oncoming motion from distant, grouped traffic."""
from importlib import import_module
kind='actor'
vehicle=import_module('V4.parallax.vehicle')
enabled=vehicle.enabled

def correct(loc,mask,shot,obs,d,mode):
    for name in ('convoy','outline'):
        op=import_module('V4.parallax.'+name)
        if name=='convoy' and not op.enabled(shot,{'motion':False}):
            continue
        if name=='convoy':
            # Avoid group motion when snapshots disagree about steering rate.
            from V4.motion.split import params
            active,*_=params(shot.K,shot.poses_m,obs)
            if active or obs['sky_count']<12:
                continue
        loc,mask=op.correct(loc,mask,shot,obs,d.setdefault(name,{}),name)
    return loc,mask
