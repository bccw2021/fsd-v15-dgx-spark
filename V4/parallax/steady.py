"""Only use short-travel planar motion away from rapid yaw and pitch jolts."""
from importlib import import_module
kind='plane'

def enabled(shot,details):
    return bool(details.get('applied') and details.get('mode')!='pitch' and
                .75<shot.poses_m[-1,2,3]<=12.)

def correct(loc,mask,shot,obs,d,mode):
    a,b=import_module('V4.parallax.road').correct(loc,mask,shot.K,shot.poses_m,shot.depth_m,obs,d,'full')
    info=d['road_plane']
    if not info['enabled']:
        return loc,mask
    nx,ny,_=info['normal_per_m']
    if not (1.2<=1./ny<=2.0 and abs(nx/ny)<.02 and info['inliers']>=.9*info['samples']):
        info.update(enabled=False,reason='height, cross slope or plane support')
        return loc,mask
    return a,b
