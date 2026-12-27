"""Strengthen only uncertain blends in measured areas of the second temporal block."""
import torch
from .transfer import replay,flatten,masks
dependencies=['transfer.py']
def rule(a,clean,z,orig,regions,pose,area,info):
    supported=(1-masks(regions['void'])).square()
    if area is not None:supported=supported*(1-area.clamp(0,1)).square()
    # A confident rejection by the trained network should remain a rejection.
    # Blend corrections are strongest halfway between its two endpoints.
    change=.5*supported*a*(.97-a).clamp_min(0)
    change[0]=0
    if 'ground' not in info:a=a+change
    return torch.lerp(flatten(orig),flatten(z),a),a
def infer(ctx,arm,key):return replay(ctx,arm,key,rule)
