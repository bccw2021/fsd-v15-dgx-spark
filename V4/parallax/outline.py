"""Avoid lerping source coordinates across a large foreground discontinuity."""
from importlib import import_module
import torch
kind='actor'
vehicle=import_module('V4.parallax.vehicle')
enabled=vehicle.enabled


def correct(loc,mask,shot,obs,d,mode):
    _,_=vehicle.correct(loc,mask,shot,obs,d,'edge')
    if not d['tracks']:
        return loc,mask
    norm=loc.new_tensor([224.,128.])
    y,x=torch.meshgrid(torch.arange(256,device=loc.device),torch.arange(448,device=loc.device),indexing='ij')
    xy=torch.stack((x,y),-1)
    out=loc.clone()
    used=mask.clone()
    for tr in sorted(d['tracks'],key=lambda k:-k['centre_m'][2]):
        l,t,r,b=tr['box']
        centre=loc.new_tensor([(l+r)/2,(t+b)/2])
        radius=loc.new_tensor([(r-l)/2,(b-t)/2])
        scale=loc.new_tensor(tr['scale'])[:,None,None,None]
        uv=loc.new_tensor(tr['future_px'])[:,None,None]
        old=(out+1.)*norm-.5
        # Smooth approach near the anchor. Depth ordering decides the foreground,
        # never sample at the average of a foreground ray and distant background.
        src=centre+(xy-uv)/scale
        delta=(src-centre)/(radius+1.)
        front=(delta.square().square().sum(-1)<1.)
        front &= ((src>=0)&(src<=loc.new_tensor([447.,255.]))).all(-1)
        stale=((old-centre).abs()<=radius+1.).all(-1)&~front
        adjacent=old.clone()
        adjacent[...,0]+=torch.where(old[...,0]<centre[0],l-r-2.,r-l+2.)
        bg=torch.where(stale[...,None],(adjacent+.5)/norm-1,out)
        out=torch.where(front[...,None],(src+.5)/norm-1,bg)
        used |= front
    return out,used
