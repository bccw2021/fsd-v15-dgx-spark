"""Increase support for the source during the short-horizon block only."""
import torch
from .transfer import replay,flatten,masks
dependencies=['transfer.py']
def weighted(a,z,orig,regions,area,info,block):
    supported=(1-masks(regions['void'])).square()
    if area is not None:supported=supported*(1-area.clamp(0,1)).square()
    if 'ground' not in info:
        weight=torch.zeros_like(supported)
        weight[block]=.35*supported[block]
        a=torch.lerp(a,a.clamp_min(.97),weight)
    return torch.lerp(flatten(orig),flatten(z),a),a
def rule(a,clean,z,orig,regions,pose,area,info):
    return weighted(a,z,orig,regions,area,info,0)
def infer(ctx,arm,key):return replay(ctx,arm,key,rule)
