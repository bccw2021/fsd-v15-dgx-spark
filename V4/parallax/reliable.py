"""Reduce plane weight with distance to the sensor and measured plane scatter."""
from importlib import import_module
kind='plane'
steady=import_module('V4.parallax.steady')
enabled=steady.enabled


def correct(loc,mask,shot,obs,d,mode):
    proposed,ok=steady.correct(loc,mask,shot,obs,d,mode)
    if loc is proposed:
        return loc,mask
    info=d['road_plane']
    support=info['inliers']/info['samples']
    # Optical-flow baseline is more reliable close to the camera; plane
    # predictions are more sensitive to errors farther above the horizon.
    import torch
    y=torch.arange(256,device=loc.device)
    w=((y-118.)/76.).clamp(0,1)*support
    return torch.lerp(loc,proposed,w[None,:,None,None]),ok
