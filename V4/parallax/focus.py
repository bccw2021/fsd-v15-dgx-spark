"""Model the 3-D traffic band when turning rate is stable. Protect near occlusions."""
import torch
from importlib import import_module
kind='actor'
vehicle=import_module('V4.parallax.vehicle')

def enabled(shot,details):
    return vehicle.enabled(shot,details) and not details.get('motion')

def correct(loc,mask,shot,obs,d,mode):
    z=shot.depth_m.float().cpu().numpy()
    ego=float(shot.history_speed_mps[-1])
    tracks=[vehicle.estimate(obj,z,shot.K,shot.poses_m,obs,ego,'distant') for obj in obs['objects']]
    tracks=[v for v in tracks if v]
    d['tracks']=tracks
    if not tracks:
        return loc,mask
    norm=loc.new_tensor([224.,128.])
    y,x=torch.meshgrid(torch.arange(256,device=loc.device),torch.arange(448,device=loc.device),indexing='ij')
    xy=torch.stack((x,y),-1)
    out=loc.clone()
    used=mask.clone()
    for tr in sorted(tracks,key=lambda k:-k['centre_m'][2]):
        l,t,r,b=tr['box']
        centre=loc.new_tensor([(l+r)/2,(t+b)/2])
        radius=loc.new_tensor([(r-l)/2,(b-t)/2])
        scale=loc.new_tensor(tr['scale'])[:,None,None,None]
        uv=loc.new_tensor(tr['future_px'])[:,None,None]
        src=centre+(xy-uv)/scale
        delta=((src-centre).abs()-radius).amax(-1)
        valid=((src>=0)&(src<=loc.new_tensor([447.,255.]))).all(-1)
        alpha=(1.-delta/7.).clamp(0,1)*valid
        out=torch.lerp(out,(src+.5)/norm-1,alpha[...,None])
        used |= alpha>0
    return out,used
