"""Preserve supported surroundings during an edge arrival, without overriding the pose."""
import torch
from V3.memory.gate import flatten,masks
from V3.occlusion.daylight import readout as previous
from .joint import sample,condition,count
dependencies=['joint.py']

def blend(net,z,original,regions,pose,area,info,strength=.35):
    out,alpha=previous(net,z,original,regions,pose,area,info)
    if alpha is None or area is None or not info['retrieval'].get('arrivals'):
        return out,alpha
    # Foreground pixels can obscure stationary texture between latent blocks.
    # Downweight patches missing support in one or more frames.
    support=(1.-masks(regions['void'])).square()
    reliability=(1.-area.clamp(0.,1.)).square()*support
    alpha=torch.lerp(alpha,torch.maximum(alpha,torch.full_like(alpha,.97)),strength*reliability)
    merged=torch.lerp(flatten(original),flatten(z),alpha).transpose(0,1)[None]
    info['ground']=dict(strength=strength,reliability=float(reliability.mean()))
    return torch.cat((original[:,:,:1],merged.to(original)),2),alpha

readout=blend
