"""Last target update in latent space. Static rays and tracked foreground are distinct."""
import torch
from torch.nn import functional as F
from V3.memory import gate

def footprint(area):
    # The vehicle moves during one latent slot. Cover the swept area, plus
    # the adjacent latent cells needed by the decoder to reconstruct an edge.
    near=F.max_pool2d(area,3,1,1)
    halo=F.avg_pool2d(near,3,1,1,count_include_pad=False)
    return (torch.maximum(near,halo)*1.5).clamp(0,1)

def guide(net,z,pred,area,pose,void,mode):
    if mode not in ('object','guided','preserve'):raise ValueError(mode)
    if area.shape!=(2,1,32,56) or void.shape!=(8,256,448):raise ValueError('invalid supports')
    source,forecast=gate.flatten(z),gate.flatten(pred)
    theta=torch.rad2deg(torch.atan2(pose[4::4,0,2],pose[4::4,2,2])).to(source)
    miss=gate.masks(void)
    fg=footprint(area)
    local=net(gate.features(source,forecast,miss,theta))
    if mode=='object':
        alpha=.97*fg
    elif mode=='guided':
        alpha=torch.lerp(local,torch.full_like(local,.97),fg)
    elif mode=='preserve':
        alpha=torch.lerp(local,torch.full_like(local,.98),.75+.25*fg)
    # Last-step flow correction in closed form. Neither the static evaluation
    # mask, the FlashRender source, nor the predicted current slot is rewritten.
    future=torch.lerp(forecast,source,alpha)
    return torch.cat([pred[:,:,:1],future.transpose(0,1)[None].to(pred)],2),alpha,fg
